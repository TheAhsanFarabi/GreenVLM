#!/usr/bin/env python3
"""
GreenVLM: Multi-Task Dataset Downloader & Cache.
Pulls standardized benchmarks from Hugging Face:
- DocVQA (Document Intelligence)
- ChartQA (Visual Data Reasoning)
- POPE (Object Probing / Hallucination)
- COCO (Image Captioning)

Usage:
    python3 src/download_datasets.py --samples 50 --output data/multitask_samples
"""

import os
import sys
import json
import random
import hashlib
import argparse
import datasets
from PIL import Image

# Per-task HuggingFace source + field mapping. These benchmarks ship MULTIPLE
# question rows per image (ChartQA ~2, POPE ~6, DocVQA several). We deduplicate by
# image content and keep ONE sample per unique image, so every sample is an
# independent visual-prefill measurement (no repeated images inflating the stats).
TASK_CFG = {
    "DocVQA":  dict(path="lmms-lab/DocVQA", name="DocVQA", split="validation",
                    prefix="doc", q="question", img="image", gt="answers"),
    "ChartQA": dict(path="HuggingFaceM4/ChartQA", name=None, split="test",
                    prefix="chart", q="query", img="image", gt="label"),
    "POPE":    dict(path="lmms-lab/POPE", name=None, split="test",
                    prefix="pope", q="question", img="image", gt="answer"),
    "COCO":    dict(path="lmms-lab/COCO-Caption", name=None, split="val",
                    prefix="coco", q=None, img="image", gt="answer"),
}


def download_task_samples(task: str, target_count: int, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    task_dir = os.path.join(output_dir, task.lower())
    os.makedirs(task_dir, exist_ok=True)

    cfg = TASK_CFG[task]
    print(f"\n[*] Pulling {target_count} UNIQUE-image samples for {task}...")

    if cfg["name"]:
        ds = datasets.load_dataset(cfg["path"], cfg["name"], split=cfg["split"], streaming=True)
    else:
        ds = datasets.load_dataset(cfg["path"], split=cfg["split"], streaming=True)

    if task == "POPE":
        return _download_pope_balanced(ds, cfg, target_count, task_dir)

    samples, seen, count = [], set(), 0
    for row in ds:
        if count >= target_count:
            break
        img = row.get(cfg["img"])
        if img is None:
            continue
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Deduplicate on pixel content: skip any image we've already saved.
        h = hashlib.md5(img.tobytes()).hexdigest()
        if h in seen:
            continue

        if task == "COCO":
            q = "Describe this image in detail."
            gt = row.get(cfg["gt"]) or []            # reference captions (for BLEU/CIDEr)
        else:
            q = row.get(cfg["q"])
            gt = row.get(cfg["gt"])
            if not q or not gt:
                continue
            if task == "POPE":
                gt = [str(gt).strip().lower()]

        seen.add(h)
        path = os.path.join(task_dir, f"{cfg['prefix']}_{count:03d}.png")
        img.save(path)
        samples.append({"id": count, "task": task, "image_path": path,
                        "question": q, "ground_truth": gt})
        count += 1
        if count % 25 == 0 or count == target_count:
            print(f"    [{task}] {count}/{target_count} unique-image samples cached")

    if count < target_count:
        print(f"    [!] {task}: only {count} unique images available in the split.")
    return samples


def _download_pope_balanced(ds, cfg, target_count, task_dir):
    """POPE sampler with a label-balanced design: ~50% 'yes' / 50% 'no', and a
    DIFFERENT unique image for every question. POPE ships ~6 probes per image with a
    skewed yes/no mix; taking the first probe per image biases the label distribution
    (which inflates precision/accuracy). Here we keep at most one probe per image and
    cap each label at target_count/2 so the final set is balanced and image-disjoint."""
    half = target_count // 2
    need = {"yes": target_count - half, "no": half}  # 50/50 (odd -> one extra 'yes')
    counts = {"yes": 0, "no": 0}
    used_images = set()
    samples, idx = [], 0

    for row in ds:
        if counts["yes"] >= need["yes"] and counts["no"] >= need["no"]:
            break
        img = row.get(cfg["img"])
        if img is None:
            continue
        if img.mode != "RGB":
            img = img.convert("RGB")
        h = hashlib.md5(img.tobytes()).hexdigest()
        if h in used_images:          # one question per unique image
            continue
        q = row.get(cfg["q"])
        ans = str(row.get(cfg["gt"]) or "").strip().lower()
        if not q or ans not in ("yes", "no"):
            continue
        if counts[ans] >= need[ans]:  # that label is already full
            continue

        used_images.add(h)
        path = os.path.join(task_dir, f"{cfg['prefix']}_{idx:03d}.png")
        img.save(path)
        samples.append({"id": idx, "task": "POPE", "image_path": path,
                        "question": q, "ground_truth": [ans]})
        counts[ans] += 1
        idx += 1
        if idx % 25 == 0:
            print(f"    [POPE] {idx}/{target_count}  (yes={counts['yes']} no={counts['no']})")

    # Interleave labels (deterministic) and renumber ids so any prefix of the set is
    # ~balanced — avoids a "first 125 all yes" ordering artifact and keeps partial runs fair.
    random.Random(42).shuffle(samples)
    for i, s in enumerate(samples):
        s["id"] = i

    print(f"    [POPE] balanced set: yes={counts['yes']} no={counts['no']} total={len(samples)} "
          f"(all images distinct, labels interleaved)")
    if len(samples) < target_count:
        print(f"    [!] POPE: only {len(samples)} balanced unique-image samples available.")
    return samples


def main():
    parser = argparse.ArgumentParser(description="Download benchmarks for GreenVLM")
    parser.add_argument("--samples", type=int, default=25, help="Number of samples per task (default: 25)")
    parser.add_argument("--tasks", nargs="+", default=["DocVQA", "ChartQA", "POPE", "COCO"], help="Tasks to pull")
    parser.add_argument("--output", type=str, default="data/multitask_samples", help="Output directory")
    args = parser.parse_args()

    all_meta = {}
    for t in args.tasks:
        samples = download_task_samples(t, args.samples, args.output)
        all_meta[t] = samples

    # Merge into any existing metadata so re-pulling a single task (e.g. POPE) does
    # not drop the others already cached in this directory.
    meta_file = os.path.join(args.output, "metadata.json")
    merged = {}
    if os.path.exists(meta_file):
        try:
            merged = json.load(open(meta_file))
        except Exception:
            merged = {}
    merged.update(all_meta)
    with open(meta_file, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"\n[✓] Cached tasks {args.tasks} to '{args.output}/' (metadata merged).")

if __name__ == "__main__":
    main()
    # The `datasets`/`pyarrow`/`aiohttp` streaming backends spin up background
    # threads that are not always joined cleanly at interpreter shutdown, which
    # can trigger a benign-but-alarming "Fatal Python error: PyGILState_Release"
    # (shown by Ubuntu's apport as "python3.12 unexpectedly stopped") *after* the
    # data is already written. Flush and hard-exit to skip that buggy finalizer.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
