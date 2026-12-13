#!/usr/bin/env python3
"""
GreenVLM v4 official scoring. Reads results/v4/<phase>/<model>/checkpoint.jsonl and
applies the official metrics (src/metrics.py) per model x phase x task x resolution:
  DocVQA -> ANLS ; ChartQA -> relaxed acc (human/aug/avg) ;
  POPE_* -> Accuracy/Precision/Recall/F1/Yes-ratio ; COCO -> BLEU/METEOR/ROUGE-L/CIDEr.

Writes <results-dir>/official_scores.json and official_scores.csv.
Run from the project root:  python3 src/score_v4.py --results-dir results/v4
"""
import os, re, csv, json, glob, argparse
from collections import defaultdict

import metrics as M


def _load(ckpt):
    recs = []
    with open(ckpt) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def score_cell(task, recs):
    ok = [r for r in recs if "error" not in r]
    n_err = len(recs) - len(ok)
    n_flag = sum(1 for r in ok if r.get("cache_flag"))
    base = {"n": len(ok), "n_error": n_err, "n_cache_flagged": n_flag}
    if not ok:
        return base
    preds = [r.get("prediction", "") for r in ok]
    gts = [r.get("ground_truth") or [] for r in ok]
    if task == "DocVQA":
        base["ANLS"] = round(M.anls_score(preds, gts), 2)
    elif task == "ChartQA":
        base.update({k: round(v, 2) for k, v in M.chartqa_scores(ok).items()})
    elif task.startswith("POPE"):
        p = [M.pope_parse(x) for x in preds]
        g = [str((gt or ["no"])[0]).strip().lower() for gt in gts]
        base.update({k: round(v, 2) for k, v in M.pope_metrics(p, g).items()})
    elif task == "COCO":
        refs = {r["sample_id"]: (r.get("ground_truth") or []) for r in ok}
        pr = {r["sample_id"]: [r.get("prediction", "")] for r in ok}
        base.update({k: round(v, 2) for k, v in M.coco_caption_scores(refs, pr).items()})
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/v4")
    args = ap.parse_args()

    phases = [d for d in ("capped", "uncapped") if os.path.isdir(os.path.join(args.results_dir, d))]
    if not phases:                       # treat results-dir itself as a phase dir
        phases = [""]

    out = {}
    rows = []
    for phase in phases:
        pdir = os.path.join(args.results_dir, phase) if phase else args.results_dir
        for ckpt in sorted(glob.glob(os.path.join(pdir, "*", "checkpoint.jsonl"))):
            model = os.path.basename(os.path.dirname(ckpt))
            recs = _load(ckpt)
            cells = defaultdict(list)
            for r in recs:
                cells[(r["task"], r["resolution"])].append(r)
            for (task, res), rs in sorted(cells.items()):
                sc = score_cell(task, rs)
                out.setdefault(phase or "all", {}).setdefault(model, {})[f"{task}|{res}"] = sc
                rows.append({"phase": phase or "all", "model": model, "task": task,
                             "resolution": res, **sc})
                print(f"[{phase or 'all'}] {model} {task} {res}: "
                      + ", ".join(f"{k}={v}" for k, v in sc.items() if k not in ("n", "n_error", "n_cache_flagged")))

    json.dump(out, open(os.path.join(args.results_dir, "official_scores.json"), "w"), indent=2)
    if rows:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(args.results_dir, "official_scores.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"\n[✓] Wrote {args.results_dir}/official_scores.json and official_scores.csv")


if __name__ == "__main__":
    main()
