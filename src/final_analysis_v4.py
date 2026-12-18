#!/usr/bin/env python3
"""
GreenVLM v4 final analysis (CPU only, no inference).

Inputs
  --export    results/v4/export_v4.jsonl.gz   (one record per answer)
  --official  results/v4/official_scores.csv  (COCO BLEU/METEOR/ROUGE-L/CIDEr from pycocoevalcap)
  --out       results/v4/final/

Final metric choices
  DocVQA   ANLS as implemented in lmms-eval / VLMEvalKit: similarity = 1 - min NL over answers,
           set to 0 when similarity < 0.5 (an exact 0.5 is kept).
  ChartQA  (a) official relaxed accuracy (Pix2Struct implementation, strict format);
           (b) format-robust relaxed accuracy: first number in the answer for numeric targets,
               leading clause for text targets. Both reported; (b) used in energy-accuracy analyses.
  POPE     official POPE parser; accuracy, precision, recall, F1, yes-ratio per split and averaged.
  COCO     METEOR, ROUGE-L, BLEU-4 (official toolkit, from --official). CIDEr-D reported only in the
           appendix: its length penalty is built for one-sentence captions.
  Energy   NVML hardware energy counter (E_counter_j). Seeing/speaking split by phase time.
           Marginal energy = E - idle_W * wall_s (idle_W from run_meta idle baselines).

Outputs: CSV + LaTeX tables in --out/tables, figures in --out/figures (see make_figures()).
"""
import argparse, json, os, re
import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
RES = ["224x224", "448x448", "896x896"]
MODELS = ["OpenGVLab_InternVL3-8B-hf", "gemma4_12b", "minicpm-v_8b", "ministral-3_8b", "llava_7b",
          "qwen3-vl_2b", "qwen3-vl_4b", "qwen3-vl_8b"]
NAME = {"OpenGVLab_InternVL3-8B-hf": "InternVL3-8B", "gemma4_12b": "Gemma4-12B",
        "minicpm-v_8b": "MiniCPM-V-8B", "ministral-3_8b": "Ministral-3-8B", "llava_7b": "LLaVA-7B",
        "qwen3-vl_2b": "Qwen3-VL-2B", "qwen3-vl_4b": "Qwen3-VL-4B", "qwen3-vl_8b": "Qwen3-VL-8B"}
REASONING = {"qwen3-vl_2b", "qwen3-vl_4b", "qwen3-vl_8b"}
# visual tokens measured by the validation probe (prompt tokens with image minus without);
# v4's own prompt-token logs reproduce the same differences between resolutions.
VIS_TOK = {"OpenGVLab_InternVL3-8B-hf": (259, 259, 1283), "gemma4_12b": (83, 83, 363),
           "minicpm-v_8b": (66, 66, 331), "ministral-3_8b": (72, 272, 1056), "llava_7b": (577, 577, 577),
           "qwen3-vl_2b": (1026, 1026, 1026), "qwen3-vl_4b": (1026, 1026, 1026),
           "qwen3-vl_8b": (1026, 1026, 1026)}
BACKEND = {m: ("HF Transformers, 4-bit NF4" if m.startswith("OpenGVLab") else "Ollama, GGUF") for m in MODELS}
QUANT = {"OpenGVLab_InternVL3-8B-hf": "NF4", "gemma4_12b": "Q4_K_M", "minicpm-v_8b": "Q4_0",
         "ministral-3_8b": "Q4_K_M", "llava_7b": "Q4_0", "qwen3-vl_2b": "Q4_K_M",
         "qwen3-vl_4b": "Q4_K_M", "qwen3-vl_8b": "Q4_K_M"}
PROBE_RATIO = {"OpenGVLab_InternVL3-8B-hf": 1.023, "gemma4_12b": 0.941, "llava_7b": 0.996,
               "minicpm-v_8b": 1.081, "ministral-3_8b": 1.027, "qwen3-vl_2b": 0.966,
               "qwen3-vl_4b": 0.961, "qwen3-vl_8b": 0.962}  # v3 probe: direct / time-split


# ------------------------------------------------------------------ metrics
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


def anls_lmms(pred, gts, th=0.5):
    p = " ".join(str(pred or "").strip().lower().split())
    vals = []
    for g in gts:
        g = " ".join(str(g).strip().lower().split())
        L = max(len(g), len(p))
        vals.append(0.0 if L == 0 else _lev(g, p) / L)
    if not vals:
        return 0.0
    s = 1 - min(vals)
    return 0.0 if s < th else s


def _to_float(t):
    try:
        return float(t.rstrip("%")) / 100.0 if t.endswith("%") else float(t)
    except ValueError:
        return None


def relaxed(target, pred, mx=0.05):
    p, t = _to_float(pred), _to_float(target)
    if p is not None and t:
        return abs(p - t) / abs(t) <= mx
    return pred.lower() == target.lower()


def chartqa_official(pred, gts):
    p = str(pred or "").strip()
    if p.endswith("."):
        p = p[:-1]
    return float(any(relaxed(str(g), p) for g in gts))


def chartqa_robust(pred, gts):
    p = str(pred or "").replace("**", "").strip().rstrip(".")
    for g in gts:
        g = str(g).strip()
        try:
            float(g)
            numeric = True
        except ValueError:
            numeric = False
        if numeric:
            nums = re.findall(r"[-+]?\d*\.?\d+", p.replace(",", ""))
            if nums and relaxed(g, nums[0]):
                return 1.0
        else:
            lead = re.split(r"\s*[,(;:]|\s+-\s+", p)[0].strip(" .").lower()
            if p.lower() == g.lower() or lead == g.lower():
                return 1.0
    return 0.0


def pope_label(ans):
    t = str(ans or "")
    if "." in t:
        t = t.split(".")[0]
    w = t.replace(",", "").split(" ")
    return "no" if ("No" in w or "not" in w or "no" in w) else "yes"


# ------------------------------------------------------------------ helpers
def boot_mean(x, B=2000):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), (B, len(x)))
    v = x[idx].mean(1)
    return np.percentile(v, [2.5, 97.5])


def boot_ratio(num, den, B=2000):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = RNG.integers(0, len(num), (B, len(num)))
    v = num[idx].sum(1) / den[idx].sum(1)
    return np.percentile(v, [2.5, 97.5])


def boot_diff(a, b, B=2000):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = RNG.integers(0, len(d), (B, len(d)))
    v = d[idx].mean(1)
    return d.mean(), np.percentile(v, [2.5, 97.5])


def to_latex(df, path, caption, label, fmt=None):
    cols = list(df.columns)
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             "\\begin{tabular}{" + "l" * 1 + "r" * (len(cols) - 1) + "}", "\\toprule",
             " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("--" if np.isnan(v) else (fmt or "{:.1f}").format(v))
            else:
                cells.append(str(v).replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$"))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
              "\\end{table}"]
    open(path, "w").write("\n".join(lines) + "\n")


def save(df, name, out, caption, label, fmt=None):
    df.to_csv(os.path.join(out, "tables", name + ".csv"), index=False)
    to_latex(df, os.path.join(out, "tables", name + ".tex"), caption, label, fmt)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="results/v4/export_v4.jsonl.gz")
    ap.add_argument("--official", default="results/v4/official_scores.csv")
    ap.add_argument("--idle-before", default="run_meta/v4_idle_before.csv")
    ap.add_argument("--idle-after", default="run_meta/v4_idle_after.csv")
    ap.add_argument("--out", default="results/v4/final")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)

    df = pd.read_json(a.export, lines=True, compression="infer")
    off = pd.read_csv(a.official)
    idle = []
    for p in (a.idle_before, a.idle_after):
        if os.path.exists(p):
            d = pd.read_csv(p, skipinitialspace=True)
            idle.append(d.iloc[:, 1].astype(str).str.replace(" W", "").astype(float).mean())
    idle_w = float(np.mean(idle)) if idle else 8.0

    # ---------- scoring
    df["T"] = np.where(df.task.str.startswith("POPE"), "POPE", df.task)
    sc = np.full(len(df), np.nan)
    rob = np.full(len(df), np.nan)
    for i, r in enumerate(df.itertuples()):
        if r.task == "DocVQA":
            sc[i] = rob[i] = anls_lmms(r.prediction, r.ground_truth)
        elif r.task == "ChartQA":
            sc[i] = chartqa_official(r.prediction, r.ground_truth)
            rob[i] = chartqa_robust(r.prediction, r.ground_truth)
        elif r.task.startswith("POPE"):
            sc[i] = rob[i] = float(pope_label(r.prediction) == str(r.ground_truth[0]).strip().lower())
    df["acc_off"], df["acc"] = sc, rob          # acc = analysis score (robust for ChartQA)
    df["is_empty"] = df.prediction.fillna("").str.strip() == ""
    df["E"] = df.E_counter_j
    df["share"] = df.t_see / (df.t_see + df.t_speak).clip(lower=1e-9)
    df["E_see"] = df.E * df.share
    df["E_marg"] = (df.E - idle_w * df.wall_s).clip(lower=0)
    df["runaway"] = (df.phase == "uncapped") & (df.eval_count > 512)

    # paired set: sample present at all 3 resolutions in both phases
    key = ["model", "task", "sample_id"]
    cnt = df.groupby(key).size()
    full = set(cnt[cnt == 6].index)
    df["paired"] = [k in full for k in zip(df.model, df.task, df.sample_id)]
    P = df[df.paired].copy()
    P.to_pickle(os.path.join(a.out, "scored_records.pkl"))

    # ---------- per-cell results (all phases)
    rows = []
    for (ph, m, t, r), g in P.groupby(["phase", "model", "task", "resolution"]):
        row = dict(phase=ph, model=NAME[m], model_id=m, task=t, resolution=r, n=len(g),
                   visual_tokens=VIS_TOK[m][RES.index(r)])
        if t != "COCO":
            lo, hi = boot_mean(g.acc)
            row.update(acc=100 * g.acc.mean(), acc_lo=100 * lo, acc_hi=100 * hi)
            row["acc_official"] = 100 * g.acc_off.mean()
        if t == "ChartQA":
            for typ in ("human", "augmented"):
                gg = g[g.chartqa_type == typ]
                row[f"official_{typ}"] = 100 * gg.acc_off.mean()
                row[f"robust_{typ}"] = 100 * gg.acc.mean()
        if t.startswith("POPE"):
            gt = g.ground_truth.map(lambda x: str(x[0]).lower())
            pr = g.prediction.map(pope_label)
            tp = ((pr == "yes") & (gt == "yes")).sum(); fp = ((pr == "yes") & (gt == "no")).sum()
            fn = ((pr == "no") & (gt == "yes")).sum()
            Pp = tp / (tp + fp) if tp + fp else 0; Rr = tp / (tp + fn) if tp + fn else 0
            row.update(precision=100 * Pp, recall=100 * Rr, f1=100 * (2 * Pp * Rr / (Pp + Rr) if Pp + Rr else 0),
                       yes_ratio=100 * (pr == "yes").mean())
        slo, shi = boot_ratio(g.E_see, g.E)
        elo, ehi = boot_mean(g.E)
        row.update(seeing_pct=100 * g.E_see.sum() / g.E.sum(), seeing_lo=100 * slo, seeing_hi=100 * shi,
                   E_mean=g.E.mean(), E_lo=elo, E_hi=ehi, E_median=g.E.median(), E_marg_mean=g.E_marg.mean(),
                   E_sampled_mean=g.E_sampled_j.mean(), t_see_med=g.t_see.median(), t_speak_med=g.t_speak.median(),
                   prompt_tokens_med=g.prompt_eval_count.median(), out_tok_mean=g.eval_count.mean(),
                   out_tok_med=g.eval_count.median(), empty_pct=100 * g.is_empty.mean(),
                   cap_hit_pct=100 * (g.done_reason == "length").mean(), runaway_pct=100 * g.runaway.mean())
        if t == "COCO":
            o = off[(off.phase == ph) & (off.model == m) & (off.task == t) & (off.resolution == r)]
            if len(o):
                for k in ("METEOR", "ROUGE_L", "Bleu_4", "CIDEr"):
                    row[k] = float(o[k].values[0])
        rows.append(row)
    cell = pd.DataFrame(rows)
    cell.round(3).to_csv(os.path.join(a.out, "tables", "all_cells.csv"), index=False)

    # POPE averaged over the 3 splits (pooled 750 answers)
    pr_rows = []
    for (ph, m, r), g in P[P["T"] == "POPE"].groupby(["phase", "model", "resolution"]):
        lo, hi = boot_mean(g.acc)
        slo, shi = boot_ratio(g.E_see, g.E)
        pr_rows.append(dict(phase=ph, model=NAME[m], model_id=m, task="POPE (3 splits)", resolution=r, n=len(g),
                            visual_tokens=VIS_TOK[m][RES.index(r)], acc=100 * g.acc.mean(), acc_lo=100 * lo,
                            acc_hi=100 * hi, seeing_pct=100 * g.E_see.sum() / g.E.sum(), seeing_lo=100 * slo,
                            seeing_hi=100 * shi, E_mean=g.E.mean(), E_median=g.E.median()))
    pope = pd.DataFrame(pr_rows)
    main_cells = pd.concat([cell[cell.task.isin(["DocVQA", "ChartQA", "COCO"])], pope], ignore_index=True)
    main_cells.round(3).to_csv(os.path.join(a.out, "tables", "main_cells.csv"), index=False)

    # ---------- Table 1: models
    t1 = []
    for m in MODELS:
        g = P[(P.model == m) & (P.task == "COCO") & (P.phase == "capped")]
        pre = [g[g.resolution == r].t_see.median() * 1000 for r in RES]
        t1.append({"Model": NAME[m], "Type": "reasoning" if m in REASONING else "standard",
                   "Backend": BACKEND[m], "Weights": QUANT[m],
                   "Visual tokens 224/448/896": "/".join(str(v) for v in VIS_TOK[m]),
                   "Prefill ms 224/448/896": "/".join(f"{v:.0f}" for v in pre)})
    t1 = pd.DataFrame(t1)
    save(t1, "table1_models", a.out, "Models, serving setup, measured visual tokens and median prefill time "
         "(COCO prompt, capped run).", "tab:models")

    # ---------- Table 2: measurement validation
    t2 = []
    for m in MODELS:
        g = df[df.model == m]
        rr = g.E_counter_j / g.E_sampled_j
        t2.append({"Model": NAME[m], "Answers": len(g),
                   "Counter/sampler (sum)": g.E_counter_j.sum() / g.E_sampled_j.sum(),
                   "Counter/sampler (median)": rr.median(),
                   "Direct/time-split seeing (probe)": PROBE_RATIO[m]})
    t2.append({"Model": "All", "Answers": len(df), "Counter/sampler (sum)": df.E_counter_j.sum() / df.E_sampled_j.sum(),
               "Counter/sampler (median)": (df.E_counter_j / df.E_sampled_j).median(),
               "Direct/time-split seeing (probe)": 0.983})
    t2 = pd.DataFrame(t2)
    save(t2, "table2_validation", a.out, f"Measurement validation. Hardware energy counter vs 20 ms sampling "
         f"(v4, all answers) and directly measured vs time-split seeing energy (validation probe, 2,400 runs). "
         f"Idle power {idle_w:.1f} W.", "tab:validation", fmt="{:.3f}")

    # ---------- Table 3: main results (capped; Qwen quality also uncapped)
    t3 = []
    for m in MODELS:
        for t in ["DocVQA", "ChartQA", "POPE (3 splits)", "COCO"]:
            src = pope if t.startswith("POPE") else cell
            for r in RES:
                c = src[(src.phase == "capped") & (src.model_id == m) & (src.task == t) & (src.resolution == r)]
                if not len(c):
                    continue
                c = c.iloc[0]
                q = c.get("METEOR", np.nan) if t == "COCO" else c.acc
                ci = "" if t == "COCO" else f"±{(c.acc_hi - c.acc_lo) / 2:.1f}"
                t3.append({"Model": NAME[m], "Task": t, "Res": r.split("x")[0], "Vis. tok": c.visual_tokens,
                           "Quality": q, "CI": ci, "Energy J": c.E_mean, "Seeing %": c.seeing_pct})
    t3 = pd.DataFrame(t3)
    save(t3, "table3_main", a.out, "Main results (capped run). Quality: ANLS (DocVQA), format-robust relaxed "
         "accuracy (ChartQA), accuracy (POPE, 3 splits pooled), METEOR (COCO); ± = half-width of the 95% "
         "bootstrap CI. Energy: mean per answer from the hardware counter.", "tab:main")

    # ---------- Appendix tables
    ap1 = cell[cell.task.str.startswith("POPE") & (cell.phase == "capped")][
        ["model", "task", "resolution", "acc", "precision", "recall", "f1", "yes_ratio"]].copy()
    ap1["task"] = ap1.task.str.replace("POPE_", "")
    ap1.columns = ["Model", "Split", "Res", "Acc", "Prec", "Rec", "F1", "Yes %"]
    save(ap1, "tableA1_pope_splits", a.out, "POPE per split (capped run, official parser).", "tab:pope")
    ap2 = cell[(cell.task == "ChartQA") & (cell.phase == "capped")][
        ["model", "resolution", "official_human", "official_augmented", "acc_official", "robust_human",
         "robust_augmented", "acc"]].copy()
    ap2.columns = ["Model", "Res", "Off. human", "Off. aug", "Off. avg*", "Rob. human", "Rob. aug", "Rob. avg*"]
    save(ap2, "tableA2_chartqa", a.out, "ChartQA: official relaxed accuracy vs format-robust relaxed accuracy, "
         "human and augmented splits (capped run). *Mean over all 250 questions (125 human + 125 augmented).",
         "tab:chartqa")
    ap3 = cell[(cell.task == "COCO")][["phase", "model", "resolution", "METEOR", "ROUGE_L", "Bleu_4", "CIDEr",
                                       "out_tok_med"]].copy()
    ap3.columns = ["Budget", "Model", "Res", "METEOR", "ROUGE-L", "BLEU-4", "CIDEr-D", "Median tokens"]
    save(ap3, "tableA3_coco", a.out, "COCO two-sentence descriptions: caption metrics (official toolkit). "
         "CIDEr-D is near zero because its length penalty targets one-sentence captions.", "tab:coco")

    # Qwen quality capped vs uncapped
    qq = cell[cell.model_id.isin(REASONING) & (cell.task != "COCO")]
    qtab = qq.pivot_table(index=["model", "task", "resolution"], columns="phase", values="acc").reset_index()
    qtab["Δ (uncapped − capped)"] = qtab.uncapped - qtab.capped
    qtab = qtab.rename(columns={"model": "Model", "task": "Task", "resolution": "Res", "capped": "Capped",
                                "uncapped": "Uncapped"})
    save(qtab, "tableA4_qwen_budget", a.out, "Qwen3-VL quality with the 512-token cap vs uncapped.", "tab:qwen")

    # ---------- runaway tail
    U = P[P.phase == "uncapped"]
    run = []
    for (m, t), g in U.groupby(["model", "task"]):
        if not g.runaway.any():
            continue
        run.append({"Model": NAME[m], "Task": t, "Answers": len(g), "Looping %": 100 * g.runaway.mean(),
                    "Energy share %": 100 * g.loc[g.runaway, "E"].sum() / g.E.sum(),
                    "Max tokens": int(g.eval_count.max()),
                    "Acc. of looping %": (100 * g.loc[g.runaway, "acc"].mean()) if t != "COCO" else np.nan})
    run = pd.DataFrame(run).sort_values("Energy share %", ascending=False)
    save(run, "table4_runaway", a.out, "Uncapped runs: answers longer than 512 tokens (repetition loops) and "
         "their share of the cell's energy.", "tab:runaway")
    k = ["model", "task", "resolution", "sample_id"]
    j = P[P.phase == "capped"].set_index(k).join(P[P.phase == "uncapped"].set_index(k), lsuffix="_c",
                                                 rsuffix="_u", how="inner")
    bud = []
    for m, g in j.groupby(level=0):
        bud.append({"Model": NAME[m], "Mean energy ratio (uncapped/capped)": g.E_u.sum() / g.E_c.sum(),
                    "Median energy ratio": g.E_u.median() / g.E_c.median()})
    save(pd.DataFrame(bud), "table5_budget", a.out, "Energy of uncapped vs capped decoding, paired per answer.",
         "tab:budget", fmt="{:.2f}")

    # ---------- policy simulation (capped)
    C = P[(P.phase == "capped") & (P.task != "COCO")]
    pol = []
    for (m, T), g in C.groupby(["model", "T"]):
        g = g.assign(k=g.task + "_" + g.sample_id.astype(str))
        pa = g.pivot(index="k", columns="resolution", values="acc")
        pe = g.pivot(index="k", columns="resolution", values="E")
        acc = pa.mean() * 100; en = pe.mean(); best = acc.max()
        ok = [r for r in RES if acc[r] >= best - 1.0]
        st = min(ok, key=lambda r: en[r])
        d, (dlo, dhi) = boot_diff(pa[st] * 100, pa["896x896"] * 100)
        oe, oa = [], []
        for kk in pa.index:
            good = [r for r in RES if pa.loc[kk, r] >= 0.5]
            r = min(good, key=lambda x: pe.loc[kk, x]) if good else "896x896"
            oe.append(pe.loc[kk, r]); oa.append(pa.loc[kk, r])
        pol.append({"Model": NAME[m], "Task": T, "Static choice": st.split("x")[0],
                    "Saving vs 896 %": 100 * (1 - en[st] / en["896x896"]),
                    "Δ acc vs 896": d, "Δ CI": f"[{dlo:.1f}, {dhi:.1f}]",
                    "448: saving %": 100 * (1 - en["448x448"] / en["896x896"]),
                    "448: Δ acc": acc["448x448"] - acc["896x896"],
                    "Oracle saving %": 100 * (1 - np.mean(oe) / en["896x896"]),
                    "Oracle acc": 100 * np.mean(oa), "Acc 896": acc["896x896"]})
    pol = pd.DataFrame(pol)
    save(pol, "table6_policy", a.out, "Energy-aware resolution policies simulated from the logs (capped run). "
         "Static: cheapest resolution within 1 point of the best. Oracle: cheapest correct resolution per "
         "question (upper bound).", "tab:policy")

    # ---------- paired tests: 896 vs 448 per model x task (accuracy) and energy ratio
    tests = []
    for (m, T), g in C.groupby(["model", "T"]):
        g = g.assign(k=g.task + "_" + g.sample_id.astype(str))
        pa = g.pivot(index="k", columns="resolution", values="acc") * 100
        pe = g.pivot(index="k", columns="resolution", values="E")
        for lo_r in ("224x224", "448x448"):
            d, (l, h) = boot_diff(pa["896x896"], pa[lo_r])
            tests.append({"Model": NAME[m], "Task": T, "Comparison": f"896 vs {lo_r.split('x')[0]}",
                          "Δ acc (pts)": d, "95% CI": f"[{l:.1f}, {h:.1f}]",
                          "Significant": "yes" if (l > 0 or h < 0) else "no",
                          "Energy ratio": pe["896x896"].sum() / pe[lo_r].sum()})
    tests = pd.DataFrame(tests)
    save(tests, "tableA5_paired_tests", a.out, "Paired bootstrap of accuracy differences between resolutions "
         "(capped run).", "tab:tests", fmt="{:.2f}")

    summary = {"idle_w": idle_w, "n_records": int(len(df)), "n_paired": int(len(P)),
               "counter_over_sampler": float(df.E_counter_j.sum() / df.E_sampled_j.sum())}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print("[✓] tables written to", os.path.join(a.out, "tables"), summary)


if __name__ == "__main__":
    main()
