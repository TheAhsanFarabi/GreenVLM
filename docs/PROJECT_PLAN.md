# GreenVLM — Project Plan & Status

**The Illusion of "Free" Vision in Real-World Multimodal Tasks**

_Last updated: 2026-11-20 · Working dir: `vLM energy consumption/GreenVLM`_

---

## 1. The idea in one paragraph

A widely-cited result (Zhan et al., ACM MM 2026) claims that in Vision-Language Models
(VLMs) **autoregressive text decoding consumes 86–97% of inference energy** — i.e. "seeing
is free, speaking is not" — and therefore that pruning visual tokens can save ≤10% of energy.
We argue this is an **artifact of the task they measured** (open-ended captioning, which emits
100–150 output tokens). In **real-world short-answer multimodal workloads** (document OCR,
chart parsing, object probing) the profile **inverts**: the model ingests thousands of visual
tokens but emits 1–5 answer tokens, so the **visual prefill ("Seeing") dominates energy**.
GreenVLM is the empirical study that measures this crossover across many models, tasks, and
image resolutions on real hardware.

---

## 2. Research question & hypotheses

> **"When does looking at an image become more expensive than generating the answer — and is
> the extra visual energy actually worth it?"**

- **H1 — Task crossover:** on short-answer vision tasks, visual prefill ≥ ~50–90% of total
  inference energy (the opposite of the captioning regime).
- **H2 — Phase-transition boundary:** there is a quantifiable boundary (in visual-token count /
  image resolution) where prefill energy crosses 50%.
- **H3 — Energy–accuracy Pareto:** spending more visual energy (higher resolution) buys accuracy
  only up to a diminishing-returns elbow.
- **H4 — Model scale vs task dynamics:** dynamic-resolution architectures keep visual dominance
  as resolution grows; fixed-resolution ones do not.
- **Reasoning-VLM caveat:** chain-of-thought models (Qwen3-VL) re-inflate *decode* energy and are
  the deliberate counter-example.

**Status: all confirmed** on clean data across 8 models (see §7).

---

## 3. Methodology

- **Energy:** `energy_profiler.py` samples the **NVIDIA NVML GPU power rail** every ~20 ms and
  integrates E = Σ P·dt. Total energy is measured directly; the **Seeing/Speaking split** uses the
  prefill-vs-decode *time* ratio (Ollama `prompt_eval_duration` / `eval_duration`; for the HF
  backend, time-to-first-token) applied to the measured Joules.
- **Hardware:** NVIDIA RTX 5060 Ti (16 GB, Blackwell sm_120).
- **Backends:** **Ollama** (local serving, most models) and **HuggingFace transformers**
  (`internvl_backend.py`, for InternVL, 4-bit).
- **Tasks (4):** DocVQA (ANLS), ChartQA (relaxed acc), POPE (accuracy + **F1**), COCO
  (caption tokens + **BLEU-4** vs 5 references).
- **Resolutions:** 224², 448², 896².
- **Generation:** identical greedy decoding (`temperature=0`) for every model; one uniform token
  budget (`--max-tokens`, default 512), plus an **uncapped** mode (`-1`, generate until EOS).
- **Checkpoint/resume:** every inference is written to `checkpoint.jsonl` immediately; interrupted
  runs resume exactly where they stopped.

---

## 4. Models (8)

| Model | Backend | Role |
|---|---|---|
| Qwen3-VL-2B / 4B / 8B | Ollama | reasoning VLMs — decode-dominant contrast + scale study |
| Gemma4-12B | Ollama | standard VLM |
| MiniCPM-V-8B | Ollama | dynamic high-res doc VLM; efficiency leader |
| Ministral-3-8B | Ollama | cleanest resolution phase-transition |
| LLaVA-7B | Ollama | fixed-resolution contrast (H4) |
| InternVL3-8B | HF (4-bit) | dynamic high-res doc VLM; strongest confirmation |

_(llama3.2-vision was dropped: the installed Ollama build cannot load its `mllama` architecture.)_

---

## 5. Datasets

- Pulled from HuggingFace by `download_datasets.py` (streaming, offline cache).
- **v3 clean set (`data/full_samples_v3`):** **250 UNIQUE images per task** — the downloader now
  **deduplicates by image content** (earlier sets repeated the same image across questions: POPE
  had 42 unique in 250, ChartQA 125). COCO now also stores **5 reference captions** per image.
- Total current benchmark: 250 × 4 tasks × 3 resolutions = **3,000 inferences / model**.

---

## 6. Codebase (`GreenVLM/`)

```
main_benchmark.py        # runner: tasks × resolutions × samples, energy, checkpoint, plots
energy_profiler.py       # NVML / RAPL / CPU power sampling → Joules
internvl_backend.py      # HuggingFace backend (InternVL) with prefill/decode timing
download_datasets.py     # dedup downloader (DocVQA/ChartQA/POPE/COCO) + COCO refs
analyze_results.py       # proper metrics (ANLS/relaxed/POPE-F1/COCO-BLEU) + manual-review CSVs
make_combined_figures.py # cross-model phase-transition / Pareto / rho-vs-res / efficiency figures
run_full_benchmark.sh    # config-driven, resumable orchestrator (env-overridable)
configs/models.yaml      # model registry + run defaults
results/                 # pilot_full, full (v1), full_v2, v3/{capped,uncapped}
docs/                    # reports, co-author handoff, reference paper
```

Config-driven: add/remove a model by editing `configs/models.yaml`; point data/results at an
external disk via `DATA_DIR` / `OUT_ROOT` env vars.

---

## 7. Experiments run so far

| Stage | What | Outcome |
|---|---|---|
| **Pilot** | 3→5 models, 5 samples/task | pipeline works; hypothesis directionally confirmed |
| **v1 `results/full`** | 6 models, 250/task | confirmed, but **hyperparameters were non-uniform** (qwen3 got a bigger token budget) — a confound |
| **v2 `results/full_v2`** | 6 models, **uniform 512 tokens** | same conclusions, now rigorous; combined figures + report |
| **v3 `results/v3/{capped,uncapped}`** | **8 models**, **clean dedup data**, **two token regimes**, proper metrics + review sheets | current, most complete run |

### Headline findings (v3, clean data)

- **H1–H4 all hold.** e.g. InternVL DocVQA seeing share 64→**87%** (224→896) with accuracy
  40→**89%**; LLaVA stays flat (fixed-resolution).
- **Reasoning VLMs invert it:** Qwen3-VL (all sizes) are decode-dominant (seeing 16–54%).
- **Model scale (Qwen 2B→8B):** accuracy barely moves (DocVQA 92→90) but energy ~**3×** — the
  **2B is the reasoning efficiency sweet spot**.
- **⭐ Uncapped verbosity cost:** removing the token cap makes some models burn **3–4× more decode
  energy at no accuracy gain** (Gemma4 on DocVQA 3.3×, MiniCPM-V on COCO 4×); self-limiting models
  (InternVL, LLaVA, Ministral) are unaffected. **Token budget is an energy lever.**
- **Resolution's dual effect:** higher resolution *raises* seeing energy but *lowers* speaking
  energy (sharper image → fewer, surer answer tokens; e.g. Qwen3-VL-2B DocVQA 168→91 tokens,
  90→46 J).
- **Most energy-efficient (accuracy/Joule):** **MiniCPM-V-8B and InternVL3-8B** are the practical
  sweet spots; reasoning Qwen models are least efficient. POPE **precision = 100%** for every model
  (they never hallucinate "yes"; errors are missed positives → F1 > accuracy).

---

## 8. Current artifacts

Per results phase (`results/v3/capped`, `results/v3/uncapped`):
- `combined_phase_transition.png`, `combined_pareto.png`, `combined_rho_vs_resolution.png`,
  `combined_efficiency.png`
- `combined_summary.csv/.json` (8 models × 4 tasks × 3 res)
- `analysis/proper_metrics.csv/.json` (canonical metrics incl. POPE F1, COCO BLEU)
- `analysis/review_<model>.csv/.json` (every question, ground truth, prediction, score, energy —
  for manual checking)
- `results/v3/FINAL_REPORT_v3.md` (full write-up)
- Every CSV has a matching JSON copy for easy reading.

---

## 9. How to run / resume

```bash
cd GreenVLM
# both regimes, sequentially (clean energy), resumable — re-run to continue:
nohup bash -c '
  DATA_DIR=data/full_samples_v3 OUT_ROOT=results/v3/capped   MAX_TOKENS=512 bash run_full_benchmark.sh
  DATA_DIR=data/full_samples_v3 OUT_ROOT=results/v3/uncapped MAX_TOKENS=-1  bash run_full_benchmark.sh
' > v3_run.log 2>&1 &

# stop (to use the PC):   pkill -f run_full_benchmark.sh ; pkill -f main_benchmark.py
# analysis after a run:   python3 analyze_results.py --results-dir results/v3/<phase> --data-dir data/full_samples_v3
#                         python3 make_combined_figures.py --results-dir results/v3/<phase>
```
Energy hygiene: no other GPU workload during a run (light CPU/browsing without GPU-accel is fine).

---

## 10. Known limitations (to address before submission)

1. **Seeing/Speaking split is timing-based** (`time_ratio × NVML_total`), not a direct per-phase
   energy measurement — the #1 reviewer target.
2. **Single consumer GPU + Ollama + 4-bit** — hardware/stack generality unproven.
3. **NVML = whole-GPU power** incl. idle; no idle subtraction yet.
4. **250 samples/task** — good for trends; CIs not yet reported (data exists to add them).
5. **POPE after dedup** keeps one probe/image (precision=100% hints a skew); COCO proper metric is
   CIDEr/SPICE (only BLEU-4 computed so far).

---

## 11. Target venue & strategy

- **Best fit:** **EMNLP / ACL** (efficiency + analysis + multimodality + resources tracks) — a
  rigorous measurement study that corrects a cited claim is a recognized *CL genre. **ACM MM /
  CVPR** are also strong (it is fundamentally about visual tokens & resolution).
- **ICML is the weakest** realistic option: it wants a method/theory, not a measurement study.
- **Rough odds as-is:** ICML main ~10–15%; ACL/EMNLP main ~20–30%; **Findings ~40–55%**.
- **Rhetorical anchor:** *reproduce* Zhan et al.'s captioning regime (our COCO does) **and** refute
  it for short-answer in the same paper.

---

## 12. Planned experiments to raise main-conference odds (not yet run)

**Tier 0 — free (reanalysis of existing per-sample data):** add 95% CIs + significance on the
phase transition; subtract idle power → report *marginal* energy; translate Joules → kWh/gCO₂/$;
"reproduce-then-refute" framing.

**Tier 1 — methodology hardening (where acceptance is won):** validate the Seeing/Speaking split
against a direct prefill-only vs full-generation measurement; cross-validate NVML against a second
meter (CodeCarbon / wall-plug); repeatability (3–5× variance).

**Tier 2 — generality:** a second GPU (ideally datacenter A100/L40); fp16 vs 4-bit; batch-size and a
second serving stack (vLLM); 1–2 more tasks (InfographicVQA/OCRBench/AI2D).

**Tier 3 — turn measurement into a method (biggest ceiling-raiser):** an **energy-aware inference
policy** (pick lowest resolution + tightest token cap within ε of peak accuracy → report "X% energy
saved at <1% accuracy loss"); a simple **predictive energy model** `E ≈ a·N_vis + b·N_out + c`.

**Highest-ROI single move:** the energy-aware policy (reframes the paper from benchmark → actionable
method). **Highest-ROI defensive move:** the split validation.

---
```
