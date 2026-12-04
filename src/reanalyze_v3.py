#!/usr/bin/env python3
"""
GreenVLM v3 re-analysis (no GPU needed).

Reads results/v3/{capped,uncapped}/<model>/checkpoint.jsonl and writes corrected,
paper-ready tables:

  corrected_metrics.csv   per phase x model x task x resolution:
                          n, accuracy (+95% bootstrap CI), seeing share (+CI),
                          mean/median energy, idle-subtracted (marginal) energy,
                          output tokens, empty-answer rate, runaway rate
  chartqa_lenient_vs_strict.csv   how much the old substring rule inflated ChartQA
  runaway_tail.csv        uncapped runs: share of queries that loop to the context
                          limit and the share of total energy they consume
  policy_simulation.csv   offline energy-aware policies (static + cascade) vs 896px

Scoring changes vs analyze_results.py:
  * ChartQA: official "relaxed accuracy" (exact match, or <=5% relative error when
    both sides are numeric). The old rule also accepted substring matches in either
    direction, e.g. pred "1" vs gt "10", or a long answer that merely contains the gt.
  * POPE: an answer that is neither yes nor no (incl. empty) is counted as WRONG.
    The old code fell through to "tn", silently counting it as correct when gt = no
    and dropping it from the positive count when gt = yes.

Usage:
  python3 reanalyze_v3.py --results-dir results/v3 --out results/v3/reanalysis \
      --idle-w 11.3
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
DISPLAY = {
    "qwen3-vl_2b": "Qwen3-VL-2B", "qwen3-vl_4b": "Qwen3-VL-4B", "qwen3-vl_8b": "Qwen3-VL-8B",
    "gemma4_12b": "Gemma4-12B", "minicpm-v_8b": "MiniCPM-V-8B", "ministral-3_8b": "Ministral-3-8B",
    "llava_7b": "LLaVA-7B", "OpenGVLab_InternVL3-8B-hf": "InternVL3-8B",
}
RES_ORDER = ["224x224", "448x448", "896x896"]


# ---------------------------------------------------------------- scoring
def _lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, gts, tau=0.5):
    p = (pred or "").strip().lower()
    if not p or not gts:
        return 0.0
    best = 0.0
    for g in gts:
        g = str(g).strip().lower()
        m = max(len(p), len(g))
        nl = _lev(p, g) / m if m else 0.0
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


def _norm(s):
    s = str(s or "").strip().lower()
    s = re.sub(r"^(the answer is|answer:)\s*", "", s)
    s = s.strip(" .*\"'`")
    return s


def _num(s):
    t = s.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def _first_num(s):
    m = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", s.replace(",", ""))
    return float(m[0]) if m else None


def chartqa_strict(pred, gts):
    """Relaxed accuracy with answer extraction (what most ChartQA evals do):
    numeric GT  -> first number in the prediction within 5% relative error;
    text GT     -> exact match, or the prediction's leading clause equals the GT
                   ("Italy (approx 88%)" -> "italy", "Yes, 52%" -> "yes").
    Rejects the old rule's false positives: short predictions contained in the GT
    ("1" vs "10") and GT appearing anywhere inside a long answer."""
    p = _norm(re.sub(r"\*\*", "", pred or ""))
    if not p or not gts:
        return 0.0
    lead = re.split(r"\s*[,(;:]|\s+-\s+|\.\s", p)[0].strip(" .")
    for g in gts:
        g = _norm(g)
        gv = _num(g)
        if gv is not None:
            pv = _num(p)
            if pv is None:
                pv = _first_num(p)
            if pv is not None and (pv == gv or (gv != 0 and abs(pv - gv) / abs(gv) <= 0.05)):
                return 1.0
        elif g.startswith("[") and g.endswith("]"):  # list answer, e.g. "[2013, 2016]"
            items = [i.strip(" '\"") for i in g[1:-1].split(",") if i.strip()]
            pn = p.replace("%", "")
            if items and all(re.search(r"(?<![\w.])" + re.escape(i) + r"(?![\w.])", pn) for i in items):
                return 1.0
        elif p == g or lead == g or re.match(re.escape(g) + r"(?![\w])", p):
            return 1.0
        elif len(p.split()) <= 12 and re.search(r"(?<!\w)" + re.escape(g) + r"(?!\w)", p):
            return 1.0  # short sentence that states the answer ("... is orange.")
    return 0.0


def chartqa_lenient(pred, gts):  # the old rule, kept only to measure inflation
    if not pred or not gts:
        return 0.0
    p = pred.strip().lower()
    for g in gts:
        g = str(g).strip().lower()
        if p == g or g in p or p in g:
            return 1.0
        pn = re.findall(r"[-+]?\d*\.\d+|\d+", p)
        gn = re.findall(r"[-+]?\d*\.\d+|\d+", g)
        if pn and gn:
            pv, gv = float(pn[0]), float(gn[0])
            if (gv != 0 and abs(pv - gv) / abs(gv) <= 0.05) or pv == gv:
                return 1.0
    return 0.0


def pope_label(text):
    p = (text or "").strip().lower()
    y, n = bool(re.search(r"\byes\b", p)), bool(re.search(r"\bno\b", p))
    if y and not n:
        return "yes"
    if n and not y:
        return "no"
    return "invalid"


# ---------------------------------------------------------------- helpers
def boot_ci(x, stat=np.mean, B=2000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), (B, len(x)))
    vals = stat(x[idx], axis=1)
    return tuple(np.percentile(vals, [2.5, 97.5]))


def boot_ratio_ci(num, den, B=2000):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = RNG.integers(0, len(num), (B, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return tuple(np.percentile(r, [2.5, 97.5]))


def load(results_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*", "*", "checkpoint.jsonl"))):
        phase = os.path.basename(os.path.dirname(os.path.dirname(f)))
        model = DISPLAY.get(os.path.basename(os.path.dirname(f)), os.path.basename(os.path.dirname(f)))
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            r["phase"], r["model"] = phase, model
            rows.append(r)
    return pd.DataFrame(rows)


def score_row(r):
    t, pred, gts = r["task"], r.get("prediction", ""), r.get("ground_truth") or []
    if t == "DocVQA":
        return anls(pred, gts)
    if t == "ChartQA":
        return chartqa_strict(pred, gts)
    if t == "POPE":
        return float(pope_label(pred) == str(gts[0]).strip().lower()) if gts else 0.0
    return np.nan  # COCO: no accuracy; keep BLEU from analyze_results.py


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/v3")
    ap.add_argument("--out", default="results/v3/reanalysis")
    ap.add_argument("--idle-w", type=float, default=11.3,
                    help="Idle GPU power in W (mean of idle_power_before/after.csv)")
    ap.add_argument("--eps", type=float, default=1.0, help="accuracy tolerance (points) for the policy")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load(a.results_dir)
    df["t_act"] = df.t_see + df.t_speak
    df["acc2"] = df.apply(score_row, axis=1)
    df["is_empty"] = df.prediction.fillna("").str.strip() == ""
    df["runaway"] = df.out_tok > 512
    df["marg_j"] = (df.tot_j - a.idle_w * df.t_act).clip(lower=0)

    # paired set: a sample counts only if it exists at all 3 resolutions in BOTH phases
    key = ["model", "task", "sample_id"]
    cnt = df.groupby(key).size()
    full = cnt[cnt == 2 * len(RES_ORDER)].index
    df["paired"] = df.set_index(key).index.isin(full)
    df.to_pickle(os.path.join(a.out, "all_rows.pkl"))

    # ---------------- corrected metrics
    out = []
    for (ph, m, t, r), g in df[df.paired].groupby(["phase", "model", "task", "resolution"]):
        row = dict(phase=ph, model=m, task=t, resolution=r, n=len(g))
        if t != "COCO":
            lo, hi = boot_ci(g.acc2)
            row.update(acc=100 * g.acc2.mean(), acc_lo=100 * lo, acc_hi=100 * hi)
        if t == "POPE":
            gt = g.ground_truth.map(lambda x: str(x[0]).lower())
            pr = g.prediction.map(pope_label)
            tp = ((pr == "yes") & (gt == "yes")).sum(); fp = ((pr == "yes") & (gt == "no")).sum()
            fn = ((pr != "yes") & (gt == "yes")).sum()
            P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
            row.update(pope_precision=100 * P, pope_recall=100 * R,
                       pope_f1=100 * (2 * P * R / (P + R) if P + R else 0),
                       pope_invalid=int((pr == "invalid").sum()))
        slo, shi = boot_ratio_ci(g.see_j, g.tot_j)
        row.update(seeing_pct=100 * g.see_j.sum() / g.tot_j.sum(), seeing_lo=100 * slo, seeing_hi=100 * shi,
                   E_mean=g.tot_j.mean(), E_median=g.tot_j.median(), E_marg_mean=g.marg_j.mean(),
                   t_see_med=g.t_see.median(), t_speak_med=g.t_speak.median(),
                   tok_mean=g.out_tok.mean(), tok_median=g.out_tok.median(),
                   empty_pct=100 * g.is_empty.mean(), runaway_pct=100 * g.runaway.mean())
        out.append(row)
    met = pd.DataFrame(out)
    met.round(3).to_csv(os.path.join(a.out, "corrected_metrics.csv"), index=False)

    # ---------------- ChartQA inflation
    c = df[(df.task == "ChartQA") & df.paired].copy()
    c["lenient"] = c.apply(lambda r: chartqa_lenient(r.prediction, r.ground_truth), axis=1)
    infl = c.groupby(["phase", "model", "resolution"]).agg(
        lenient=("lenient", "mean"), strict=("acc2", "mean")).mul(100)
    infl["inflation_pts"] = infl.lenient - infl.strict
    infl.round(2).to_csv(os.path.join(a.out, "chartqa_lenient_vs_strict.csv"))

    # ---------------- runaway tail (uncapped)
    u = df[(df.phase == "uncapped") & df.paired]
    tail = u.groupby(["model", "task"]).apply(lambda g: pd.Series({
        "n": len(g), "runaway_n": int(g.runaway.sum()), "runaway_pct": 100 * g.runaway.mean(),
        "energy_share_of_runaways_pct": 100 * g.loc[g.runaway, "tot_j"].sum() / g.tot_j.sum(),
        "acc_on_runaways": 100 * g.loc[g.runaway, "acc2"].mean() if g.runaway.any() else np.nan,
        "E_mean": g.tot_j.mean(), "E_median": g.tot_j.median(),
    }), include_groups=False)
    tail.round(2).to_csv(os.path.join(a.out, "runaway_tail.csv"))

    # ---------------- policy simulation (capped phase, accuracy tasks)
    pol = []
    cap = df[(df.phase == "capped") & df.paired & (df.task != "COCO")]
    for (m, t), g in cap.groupby(["model", "task"]):
        piv_a = g.pivot(index="sample_id", columns="resolution", values="acc2")
        piv_e = g.pivot(index="sample_id", columns="resolution", values="tot_j")
        piv_p = g.pivot(index="sample_id", columns="resolution", values="prediction")
        piv_k = g.pivot(index="sample_id", columns="resolution", values="out_tok")
        acc = piv_a.mean() * 100; en = piv_e.mean()
        best = acc.max()
        ok = [r for r in RES_ORDER if acc[r] >= best - a.eps]
        static = min(ok, key=lambda r: en[r])
        # cascade: answer at 448; escalate to 896 when the 448 answer looks unreliable
        #   - empty / refusal / invalid POPE label, or
        #   - unusually long output (>= 75th pct of this model-task at 448): for reasoning
        #     models long thinking = the model is struggling
        p448, k448 = piv_p["448x448"].fillna(""), piv_k["448x448"]
        refusal = p448.str.contains(r"cannot|can't|unable|not (?:visible|clear|legible|possible)|unclear",
                                    case=False, regex=True)
        bad = p448.str.strip().eq("") | refusal
        if t == "POPE":
            bad |= p448.map(pope_label).eq("invalid")
        # length signal only where length varies (reasoning models / free-form answers)
        long_ = k448 > k448.quantile(0.75)
        esc = bad | long_
        cas_acc = 100 * np.where(esc, piv_a["896x896"], piv_a["448x448"]).mean()
        cas_en = (piv_e["448x448"] + esc * piv_e["896x896"]).mean()
        # oracle headroom: per sample, the cheapest resolution that answers correctly
        # (falls back to 896 when none is correct). Upper bound for ANY router.
        ora_e, ora_a = [], []
        for sid in piv_a.index:
            okr = [r for r in RES_ORDER if piv_a.loc[sid, r] >= 0.5]
            r = min(okr, key=lambda x: piv_e.loc[sid, x]) if okr else "896x896"
            ora_e.append(piv_e.loc[sid, r]); ora_a.append(piv_a.loc[sid, r])
        pol.append(dict(model=m, task=t, n=len(piv_a),
                        acc_224=acc["224x224"], acc_448=acc["448x448"], acc_896=acc["896x896"],
                        E_224=en["224x224"], E_448=en["448x448"], E_896=en["896x896"],
                        static_choice=static, static_acc=acc[static], static_E=en[static],
                        static_saving_vs_896_pct=100 * (1 - en[static] / en["896x896"]),
                        static_acc_loss_vs_best=best - acc[static],
                        cascade_escalate_pct=100 * esc.mean(), cascade_acc=cas_acc, cascade_E=cas_en,
                        cascade_saving_vs_896_pct=100 * (1 - cas_en / en["896x896"]),
                        cascade_acc_delta_vs_896=cas_acc - acc["896x896"],
                        oracle_acc=100 * np.mean(ora_a),
                        oracle_saving_vs_896_pct=100 * (1 - np.mean(ora_e) / en["896x896"])))
    pd.DataFrame(pol).round(2).to_csv(os.path.join(a.out, "policy_simulation.csv"), index=False)
    print(f"[✓] wrote corrected_metrics.csv, chartqa_lenient_vs_strict.csv, runaway_tail.csv, "
          f"policy_simulation.csv to {a.out}")


if __name__ == "__main__":
    main()
