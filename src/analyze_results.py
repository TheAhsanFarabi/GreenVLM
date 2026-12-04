#!/usr/bin/env python3
"""
GreenVLM: proper-accuracy metrics + manual-review export.

Reads each <results-dir>/<model>/checkpoint.jsonl (per-sample predictions) and:
  1. recomputes the *canonical* metric for every task x resolution:
       DocVQA  -> ANLS                       (lenient OCR string match)
       ChartQA -> relaxed accuracy           (5% numeric tolerance / substring)
       POPE    -> accuracy + precision/recall/F1  (balanced yes/no is why F1 matters)
       COCO    -> caption tokens + BLEU-4     (vs reference captions, if present)
  2. writes per-model review CSVs (question, ground truth, prediction, score, energy)
     so every output can be checked by hand.

Older runs whose checkpoints lack question/ground_truth are back-filled from the
dataset metadata via --data-dir.

Usage:
    python3 src/analyze_results.py --results-dir results/v3/capped --data-dir data/full_samples_v3
"""
import os, re, csv, json, glob, argparse
from collections import defaultdict

from main_benchmark import compute_anls, eval_chartqa, eval_pope  # reuse canonical evaluators

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    _SMOOTH = SmoothingFunction().method1
    _HAS_NLTK = True
except Exception:
    _HAS_NLTK = False

DISPLAY = {
    "qwen3-vl_2b": "Qwen3-VL-2B", "qwen3-vl_4b": "Qwen3-VL-4B", "qwen3-vl_8b": "Qwen3-VL-8B",
    "gemma4_12b": "Gemma4-12B", "minicpm-v_8b": "MiniCPM-V-8B", "ministral-3_8b": "Ministral-3-8B",
    "llava_7b": "LLaVA-7B", "OpenGVLab_InternVL3-8B-hf": "InternVL3-8B",
}


def pope_label(text):
    p = (text or "").strip().lower()
    y, n = bool(re.search(r"\byes\b", p)), bool(re.search(r"\bno\b", p))
    if y and not n: return "yes"
    if n and not y: return "no"
    return p[:3]


def bleu4(pred, refs):
    if not _HAS_NLTK or not refs:
        return None
    hyp = (pred or "").lower().split()
    ref_toks = [str(r).lower().split() for r in refs if r]
    if not hyp or not ref_toks:
        return 0.0
    return sentence_bleu(ref_toks, hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=_SMOOTH)


def load_meta(data_dir):
    if not data_dir:
        return {}
    for fn in ("metadata.json", "multitask_samples_metadata.json"):
        p = os.path.join(data_dir, fn)
        if os.path.exists(p):
            m = json.load(open(p))
            return {(t, s["id"]): s for t, items in m.items() for s in items}
    return {}


def analyze_model(ckpt_path, meta, out_dir, model_name):
    recs = []
    with open(ckpt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    # Back-fill question/ground_truth from metadata if missing.
    for r in recs:
        if "ground_truth" not in r or "question" not in r:
            s = meta.get((r["task"], r["sample_id"]))
            if s:
                r.setdefault("question", s.get("question"))
                r.setdefault("ground_truth", s.get("ground_truth"))

    # Per-model review CSV (sorted for easy manual scanning).
    os.makedirs(out_dir, exist_ok=True)
    review_csv = os.path.join(out_dir, f"review_{model_name}.csv")
    with open(review_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "resolution", "sample_id", "question", "ground_truth",
                    "prediction", "score", "out_tok", "tot_j"])
        for r in sorted(recs, key=lambda r: (r["task"], r["resolution"], r["sample_id"])):
            w.writerow([r["task"], r["resolution"], r["sample_id"], r.get("question", ""),
                        json.dumps(r.get("ground_truth", "")), (r.get("prediction") or "").replace("\n", " "),
                        round(r.get("score", 0), 3), r.get("out_tok", ""), round(r.get("tot_j", 0), 2)])

    # Metrics per (task, resolution).
    groups = defaultdict(list)
    for r in recs:
        groups[(r["task"], r["resolution"])].append(r)

    metrics = {}
    for (task, res), rs in sorted(groups.items()):
        m = {"n": len(rs), "mean_out_tokens": round(sum(x.get("out_tok", 0) for x in rs) / len(rs), 2),
             "mean_tot_j": round(sum(x.get("tot_j", 0) for x in rs) / len(rs), 3)}
        if task == "DocVQA":
            m["metric"] = "ANLS"
            m["score"] = round(100 * sum(compute_anls(x.get("prediction", ""), x.get("ground_truth") or []) for x in rs) / len(rs), 2)
        elif task == "ChartQA":
            m["metric"] = "relaxed_acc"
            m["score"] = round(100 * sum(eval_chartqa(x.get("prediction", ""), x.get("ground_truth") or []) for x in rs) / len(rs), 2)
        elif task == "POPE":
            tp = fp = fn = tn = 0
            for x in rs:
                gt = (x.get("ground_truth") or ["no"])[0]
                pr = pope_label(x.get("prediction", ""))
                if pr == "yes" and gt == "yes": tp += 1
                elif pr == "yes" and gt == "no": fp += 1
                elif pr == "no" and gt == "yes": fn += 1
                else: tn += 1
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            m.update({"metric": "accuracy+F1", "score": round(100 * (tp + tn) / len(rs), 2),
                      "precision": round(100 * prec, 2), "recall": round(100 * rec, 2),
                      "f1": round(100 * f1, 2), "pos_rate_gt": round(100 * (tp + fn) / len(rs), 1)})
        else:  # COCO
            m["metric"] = "caption_tokens(+BLEU4)"
            m["score"] = m["mean_out_tokens"]
            bleus = [bleu4(x.get("prediction", ""), x.get("ground_truth") or []) for x in rs]
            bleus = [b for b in bleus if b is not None]
            if bleus:
                m["bleu4"] = round(100 * sum(bleus) / len(bleus), 2)
        metrics[f"{task}|{res}"] = m
    return metrics, review_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out_dir = args.out or os.path.join(args.results_dir, "analysis")
    meta = load_meta(args.data_dir)
    if not _HAS_NLTK:
        print("[!] nltk missing -> COCO BLEU skipped (pip install nltk).")

    all_metrics = {}
    rows = []
    for ckpt in sorted(glob.glob(os.path.join(args.results_dir, "*", "checkpoint.jsonl"))):
        key = os.path.basename(os.path.dirname(ckpt))
        name = DISPLAY.get(key, key)
        metrics, review = analyze_model(ckpt, meta, out_dir, name)
        all_metrics[name] = metrics
        print(f"[✓] {name}: {len(metrics)} task/res cells  -> {os.path.basename(review)}")
        for cell, m in metrics.items():
            task, res = cell.split("|")
            rows.append({"model": name, "task": task, "resolution": res, **m})

    json.dump(all_metrics, open(os.path.join(out_dir, "proper_metrics.json"), "w"), indent=2)
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(out_dir, "proper_metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", "task", "resolution"] +
                               [k for k in keys if k not in ("model", "task", "resolution")])
            w.writeheader(); w.writerows(rows)
    print(f"\n[✓] Wrote {out_dir}/proper_metrics.json, proper_metrics.csv and per-model review_*.csv")


if __name__ == "__main__":
    main()
