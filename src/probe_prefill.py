#!/usr/bin/env python3
"""
GreenVLM probe: visual-token counts + a DIRECT prefill-energy measurement.

Answers the two questions the v3 checkpoints cannot:
  1. How many visual tokens does each model actually receive at 224/448/896?
     (Ollama resizes/tiles internally, so pixels != tokens.)
       visual_tokens = prompt_eval_count(image + prompt) - prompt_eval_count(prompt only)
  2. Is the time-based Seeing/Speaking split right?
     Each sample is re-run with num_predict=1 (prefill + 1 token) while reading NVML's
     hardware ENERGY COUNTER (nvmlDeviceGetTotalEnergyConsumption) before/after. That
     is a direct prefill-energy measurement, compared against the v3 run's see_j for
     the same samples (aggregated per cell, so counter granularity averages out).

Same prompts, same resize, same think setting as main_benchmark.py. Every model is
unloaded before the next one starts (this also prevents the InternVL OOM seen in v3).

Usage (run from the GreenVLM folder, GPU otherwise idle):
  python3 probe_prefill.py --data-dir data/full_samples_v3 \
      --results-dir results/v3/capped --out results/v3/probe --n 25
  # one model only:
  python3 probe_prefill.py ... --models minicpm-v:8b
"""
import argparse, json, os, sys, time, urllib.request
from collections import defaultdict

import numpy as np
import yaml

from energy_profiler import HardwareEnergyTracker
from main_benchmark import resize_image_b64

OLLAMA = "http://localhost:11434"
PROMPTS = {
    "DocVQA": "Question: {q}\nAnswer directly and concisely using words from the document.",
    "ChartQA": "Question: {q}\nAnswer concisely with the exact value or category from the chart.",
    "POPE": "Question: {q}\nAnswer with exactly one word: 'yes' or 'no'.",
    "COCO": "Describe this image concisely in 2 sentences.",
}

# ------------------------------------------------------------------ NVML energy counter
try:
    import pynvml
    pynvml.nvmlInit()
    _H = pynvml.nvmlDeviceGetHandleByIndex(0)
    try:
        pynvml.nvmlDeviceGetTotalEnergyConsumption(_H)
        HAS_COUNTER = True
    except Exception:
        HAS_COUNTER = False
except Exception:
    _H, HAS_COUNTER = None, False


def energy_mj():
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(_H) if HAS_COUNTER else None


# ------------------------------------------------------------------ Ollama helpers
def _post(path, payload, timeout=300):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _get(path):
    with urllib.request.urlopen(OLLAMA + path, timeout=30) as r:
        return json.loads(r.read().decode())


def unload_all_ollama():
    try:
        for m in _get("/api/ps").get("models", []):
            _post("/api/generate", {"model": m["name"], "keep_alive": 0})
    except Exception as e:
        print(f"[!] could not unload Ollama models: {e}")
    time.sleep(3)


def ollama_call(model, prompt, img_b64=None):
    msg = {"role": "user", "content": prompt}
    if img_b64 is not None:
        msg["images"] = [img_b64]
    payload = {"model": model, "messages": [msg], "stream": False,
               "options": {"temperature": 0.0, "num_predict": 1}}
    if model.split(":")[0].lower().startswith("gemma"):
        payload["think"] = False  # identical to main_benchmark.py
    return _post("/api/chat", payload)


# ------------------------------------------------------------------ HF (InternVL) helpers
def hf_token_count(model_id, quant, prompt, img_b64=None):
    import base64, io
    from PIL import Image
    import internvl_backend as ib
    ib.load_model(model_id, quant)
    content = [{"type": "text", "text": prompt}]
    if img_b64 is not None:
        img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
        content = [{"type": "image", "image": img}] + content
    inp = ib._PROC.apply_chat_template([{"role": "user", "content": content}],
                                       add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt")
    return int(inp["input_ids"].shape[1])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/models.yaml")
    ap.add_argument("--data-dir", default="data/full_samples_v3")
    ap.add_argument("--results-dir", default="results/v3/capped",
                    help="v3 phase to compare see_j against (same samples)")
    ap.add_argument("--out", default="results/v3/probe")
    ap.add_argument("--n", type=int, default=25, help="samples per task per resolution")
    ap.add_argument("--resolutions", nargs="+", type=int, default=[224, 448, 896])
    ap.add_argument("--tasks", nargs="+", default=["DocVQA", "ChartQA", "POPE", "COCO"])
    ap.add_argument("--models", nargs="*", default=None, help="subset of model names")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    print(f"[*] NVML energy counter available: {HAS_COUNTER}")
    if not HAS_COUNTER:
        print("[!] No energy counter -> only token counts + sampled energy will be recorded.")

    cfg = yaml.safe_load(open(a.config))
    models = [m for m in cfg["models"] if not a.models or m["name"] in a.models]
    meta = json.load(open(os.path.join(a.data_dir, "metadata.json")))
    data_base = os.path.dirname(os.path.abspath(a.data_dir))

    raw_path = os.path.join(a.out, "probe_raw.jsonl")
    raw = open(raw_path, "a")
    summary = []

    for m in models:
        name, backend, quant = m["name"], m.get("backend", "ollama"), m.get("quant", "4bit")
        print(f"\n########## {name} ({backend}) ##########")
        unload_all_ollama()

        if backend == "hf":
            from internvl_backend import hf_query

            def call_img(prompt, img):
                return hf_query(name, prompt, img, max_tokens=1, quant=quant)
        else:
            def call_img(prompt, img):
                return ollama_call(name, prompt, img)

        # text-only token count per task (prompt with a fixed dummy question)
        text_tokens = {}
        for t in a.tasks:
            p = PROMPTS[t].format(q=(meta[t][0]["question"] if t != "COCO" else ""))
            try:
                if backend == "hf":
                    text_tokens[t] = hf_token_count(name, quant, p)
                else:
                    text_tokens[t] = ollama_call(name, p).get("prompt_eval_count")
            except Exception as e:
                print(f"[!] text-only count failed for {t}: {e}")
                text_tokens[t] = None
        if backend == "ollama":
            try:
                json.dump(_get("/api/ps"), open(os.path.join(a.out, f"ps_{name.replace(':', '_')}.json"), "w"), indent=2)
            except Exception:
                pass

        # warm-up (not measured)
        s0 = meta[a.tasks[0]][0]
        ip = s0["image_path"] if os.path.exists(s0["image_path"]) else os.path.join(data_base, s0["image_path"])
        try:
            call_img("Describe this image.", resize_image_b64(ip, (448, 448)))
        except Exception as e:
            print(f"[!] warm-up failed: {e}")

        for res in a.resolutions:
            for t in a.tasks:
                for s in meta[t][: a.n]:
                    ip = s["image_path"] if os.path.exists(s["image_path"]) else os.path.join(data_base, s["image_path"])
                    p = PROMPTS[t].format(q=s.get("question", ""))
                    img = resize_image_b64(ip, (res, res))
                    tr = HardwareEnergyTracker(interval_sec=0.02)
                    e0 = energy_mj(); w0 = time.perf_counter(); tr.start()
                    try:
                        r = call_img(p, img)
                    except Exception as e:
                        tr.stop(); print(f"  [Error] {t} {res} id={s['id']}: {e}"); continue
                    st = tr.stop(); w1 = time.perf_counter(); e1 = energy_mj()
                    if backend == "hf":
                        n_prompt = hf_token_count(name, quant, p, img)
                    else:
                        n_prompt = r.get("prompt_eval_count")
                    rec = {
                        "model": name, "task": t, "resolution": f"{res}x{res}", "sample_id": s["id"],
                        "prompt_tokens": n_prompt, "text_tokens": text_tokens.get(t),
                        "visual_tokens": (n_prompt - text_tokens[t]) if (n_prompt and text_tokens.get(t)) else None,
                        "prefill_s": r.get("prompt_eval_duration", 0) / 1e9,
                        "decode_s": r.get("eval_duration", 0) / 1e9,
                        "decode_tokens": r.get("eval_count"),
                        "total_s": r.get("total_duration", 0) / 1e9 if r.get("total_duration") else None,
                        "load_s": r.get("load_duration", 0) / 1e9 if r.get("load_duration") else None,
                        "wall_s": w1 - w0,
                        "E_counter_j": (e1 - e0) / 1000.0 if HAS_COUNTER else None,
                        "E_sampled_j": st["energy_joules"],
                    }
                    raw.write(json.dumps(rec) + "\n"); raw.flush()
                    summary.append(rec)
                print(f"  {res}x{res} {t}: {a.n} samples done")
        if backend == "ollama":
            try:
                _post("/api/generate", {"model": name, "keep_alive": 0})
            except Exception:
                pass
        else:
            import gc, torch, internvl_backend as ib
            ib._MODEL = None; ib._PROC = None; ib._MODEL_ID = None
            gc.collect(); torch.cuda.empty_cache()
    raw.close()

    # ---------------- summary + comparison with v3 see_j
    v3 = {}
    for name in {r["model"] for r in summary}:
        ck = os.path.join(a.results_dir, name.replace("/", "_").replace(":", "_"), "checkpoint.jsonl")
        if os.path.exists(ck):
            for line in open(ck):
                try:
                    x = json.loads(line)
                except Exception:
                    continue
                v3[(name, x["task"], x["resolution"], x["sample_id"])] = x
    cells = defaultdict(list)
    for r in summary:
        cells[(r["model"], r["resolution"], r["task"])].append(r)
    rows = []
    for (m, res, t), rs in sorted(cells.items()):
        vt = [r["visual_tokens"] for r in rs if r["visual_tokens"] is not None]
        ec = [r["E_counter_j"] for r in rs if r["E_counter_j"] is not None]
        matched = [(r, v3.get((m, t, res, r["sample_id"]))) for r in rs]
        matched = [(r, x) for r, x in matched if x is not None]
        row = {"model": m, "resolution": res, "task": t, "n": len(rs),
               "visual_tokens_median": float(np.median(vt)) if vt else None,
               "prefill_s_median": float(np.median([r["prefill_s"] for r in rs])),
               "wall_s_median": float(np.median([r["wall_s"] for r in rs])),
               "E_counter_mean": float(np.mean(ec)) if ec else None,
               "E_sampled_mean": float(np.mean([r["E_sampled_j"] for r in rs]))}
        if matched:
            est = sum(x["see_j"] for _, x in matched)
            samp = sum(r["E_sampled_j"] for r, _ in matched)
            row.update(v3_see_j_mean=est / len(matched),
                       sampled_over_timesplit=samp / est if est else None)
            if all(r["E_counter_j"] is not None for r, _ in matched):
                direct = sum(r["E_counter_j"] for r, _ in matched)
                row["direct_over_timesplit"] = direct / est if est else None
        rows.append(row)
    import csv
    out_csv = os.path.join(a.out, "probe_summary.csv")
    with open(out_csv, "w", newline="") as f:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"\n[✓] raw: {raw_path}\n[✓] summary: {out_csv}")


if __name__ == "__main__":
    main()
