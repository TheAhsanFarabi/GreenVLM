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


# ============================================================================
# v4 MODE: 6 tasks, rich per-sample schema, deterministic (seed 42), dedup by
# md5 of decoded RGB pixels, images saved at ORIGINAL resolution.
# ============================================================================
V4_SEED = 42
V4_PROMPTS = {
    "DocVQA":  "{question}\nAnswer the question using a single word or phrase.",
    "ChartQA": "{question}\nAnswer the question using a single word or phrase.",
    "POPE":    "{question}\nAnswer the question using a single word or phrase.",
    "COCO":    "Describe this image concisely in 2 sentences.",
}


def _md5_rgb(img):
    return hashlib.md5(img.convert("RGB").tobytes()).hexdigest()


def _save_png(img, path):
    img.convert("RGB").save(path)   # original resolution; run-time does the resize


def _build_docvqa(task_dir):
    ds = datasets.load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", streaming=True)
    seen, out, i = set(), [], 0
    for r in ds:
        if len(out) >= 250:
            break
        img = r.get("image")
        if img is None:
            continue
        h = _md5_rgb(img)
        if h in seen:
            continue
        q, ans = r.get("question"), r.get("answers") or []
        if not q or not ans:
            continue
        seen.add(h)
        p = os.path.join(task_dir, f"doc_{i:03d}.png"); _save_png(img, p)
        out.append(dict(id=i, task="DocVQA", image_path=p, question=q,
                        prompt=V4_PROMPTS["DocVQA"].format(question=q),
                        ground_truth=list(ans), image_md5=h,
                        source_dataset="lmms-lab/DocVQA", source_split="validation",
                        source_id=str(r.get("questionId"))))
        i += 1
    return out


def _build_chartqa(task_dir):
    ds = datasets.load_dataset("HuggingFaceM4/ChartQA", split="test", streaming=True)
    seen, cnt, buf = set(), {"human": 0, "augmented": 0}, []
    for r in ds:
        if cnt["human"] >= 125 and cnt["augmented"] >= 125:
            break
        img = r.get("image")
        if img is None:
            continue
        h = _md5_rgb(img)
        if h in seen:
            continue
        typ = "human" if str(r.get("human_or_machine")) == "0" else "augmented"
        if cnt[typ] >= 125:
            continue
        q, lab = r.get("query"), r.get("label") or []
        if not q or not lab:
            continue
        seen.add(h); cnt[typ] += 1
        rec = dict(task="ChartQA", question=q, prompt=V4_PROMPTS["ChartQA"].format(question=q),
                   ground_truth=list(lab), image_md5=h, chartqa_type=typ,
                   source_dataset="HuggingFaceM4/ChartQA", source_split="test", source_id=None)
        buf.append((rec, img))
    random.Random(V4_SEED).shuffle(buf)        # interleave human/augmented
    out = []
    for i, (rec, img) in enumerate(buf):
        p = os.path.join(task_dir, f"chart_{i:03d}.png"); _save_png(img, p)
        rec["id"] = i; rec["image_path"] = p; out.append(rec)
    return out, cnt


def _build_pope_all(base_dir):
    """One streaming pass over POPE; bucket the 3 category splits, each balanced
    125 yes / 125 no with images unique WITHIN the split."""
    ds = datasets.load_dataset("lmms-lab/POPE", split="test", streaming=True)
    splits = ["random", "popular", "adversarial"]
    st = {s: {"seen": set(), "yes": 0, "no": 0, "buf": []} for s in splits}
    done = lambda: all(st[s]["yes"] >= 125 and st[s]["no"] >= 125 for s in splits)
    for r in ds:
        if done():
            break
        cat = str(r.get("category"))
        if cat not in st:
            continue
        s = st[cat]
        if s["yes"] >= 125 and s["no"] >= 125:
            continue
        img = r.get("image")
        if img is None:
            continue
        h = _md5_rgb(img)
        if h in s["seen"]:
            continue
        ans = str(r.get("answer") or "").strip().lower()
        q = r.get("question")
        if ans not in ("yes", "no") or not q:
            continue
        if s[ans] >= 125:
            continue
        s["seen"].add(h); s[ans] += 1
        rec = dict(task=f"POPE_{cat}", question=q, prompt=V4_PROMPTS["POPE"].format(question=q),
                   ground_truth=[ans], image_md5=h, pope_split=cat,
                   source_dataset="lmms-lab/POPE", source_split="test",
                   source_id=str(r.get("question_id")), image_source=str(r.get("image_source")))
        s["buf"].append((rec, img))
    result = {}
    for s in splits:
        buf = st[s]["buf"]; random.Random(V4_SEED).shuffle(buf)
        task_dir = os.path.join(base_dir, f"pope_{s}"); os.makedirs(task_dir, exist_ok=True)
        out = []
        for i, (rec, img) in enumerate(buf):
            p = os.path.join(task_dir, f"pope_{i:03d}.png"); _save_png(img, p)
            rec["id"] = i; rec["image_path"] = p; out.append(rec)
        result[f"POPE_{s}"] = out
    return result, st


def _build_coco(task_dir):
    ds = datasets.load_dataset("lmms-lab/COCO-Caption", split="val", streaming=True)
    seen, out, i = set(), [], 0
    for r in ds:
        if len(out) >= 250:
            break
        img = r.get("image")
        if img is None:
            continue
        h = _md5_rgb(img)
        if h in seen:
            continue
        refs = r.get("answer") or []
        if not refs:
            continue
        seen.add(h)
        p = os.path.join(task_dir, f"coco_{i:03d}.png"); _save_png(img, p)
        out.append(dict(id=i, task="COCO", image_path=p, question=V4_PROMPTS["COCO"],
                        prompt=V4_PROMPTS["COCO"], ground_truth=list(refs), image_md5=h,
                        source_dataset="lmms-lab/COCO-Caption", source_split="val",
                        source_id=str(r.get("question_id"))))
        i += 1
    return out


def build_v4(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    meta = {}
    print("[v4] DocVQA ..."); dd = os.path.join(output_dir, "docvqa"); os.makedirs(dd, exist_ok=True)
    meta["DocVQA"] = _build_docvqa(dd)
    print("[v4] ChartQA ..."); cd = os.path.join(output_dir, "chartqa"); os.makedirs(cd, exist_ok=True)
    meta["ChartQA"], _cc = _build_chartqa(cd)
    print("[v4] POPE random/popular/adversarial ...")
    pres, _ps = _build_pope_all(output_dir); meta.update(pres)
    print("[v4] COCO ..."); cod = os.path.join(output_dir, "coco"); os.makedirs(cod, exist_ok=True)
    meta["COCO"] = _build_coco(cod)
    return meta


def _write_v4_readme(output_dir, meta):
    import collections
    lines = ["# GreenVLM v4 dataset", "",
             f"Deterministic (seed {V4_SEED}); dedup by md5 of decoded RGB pixels; 250 samples/task;",
             "one question per unique image within a task; images saved at original resolution.", "",
             "| task | n | source | split | selection rule |", "|---|---|---|---|---|",
             "| DocVQA | 250 | lmms-lab/DocVQA (DocVQA) | validation | first 250 unique images |",
             "| ChartQA | 250 | HuggingFaceM4/ChartQA | test | 125 human + 125 augmented, unique images, interleaved |",
             "| POPE_random | 250 | lmms-lab/POPE | test | category=random, 125 yes/125 no, unique images |",
             "| POPE_popular | 250 | lmms-lab/POPE | test | category=popular, 125 yes/125 no, unique images |",
             "| POPE_adversarial | 250 | lmms-lab/POPE | test | category=adversarial, 125 yes/125 no, unique images |",
             "| COCO | 250 | lmms-lab/COCO-Caption | val | first 250 unique images, all reference captions |", ""]
    open(os.path.join(output_dir, "README_data.md"), "w").write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Download benchmarks for GreenVLM")
    parser.add_argument("--samples", type=int, default=25, help="Number of samples per task (default: 25)")
    parser.add_argument("--tasks", nargs="+", default=["DocVQA", "ChartQA", "POPE", "COCO"], help="Tasks to pull")
    parser.add_argument("--output", type=str, default="data/multitask_samples", help="Output directory")
    parser.add_argument("--mode", type=str, default="legacy", choices=["legacy", "v4"],
                        help="'legacy' (old 4-task mode) or 'v4' (final 6-task dataset).")
    args = parser.parse_args()

    # --- v4: final 6-task dataset ---------------------------------------------
    if args.mode == "v4":
        meta = build_v4(args.output)
        with open(os.path.join(args.output, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        _write_v4_readme(args.output, meta)
        print(f"\n[✓] v4 dataset written to '{args.output}/' "
              f"({ {k: len(v) for k, v in meta.items()} }).")
        return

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
