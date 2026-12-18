# GreenVLM — Project Report (v4, final)

**When does seeing cost more than speaking? An accuracy-aware energy study of Vision-Language Model inference.**

Last updated: 18 Dec 2026 · Status: final run complete, results frozen, paper writing in progress · Target: ACL 2027 via ARR (deadline 4 Jan 2027 AoE)

---

## Contents

1. [Summary](#1-summary)
2. [Background and related work](#2-background-and-related-work)
3. [Research questions and hypotheses](#3-research-questions-and-hypotheses)
4. [Methodology: what we test and how](#4-methodology-what-we-test-and-how)
5. [Experimental setup](#5-experimental-setup)
6. [Data preprocessing (v4 dataset)](#6-data-preprocessing-v4-dataset)
7. [Energy measurement](#7-energy-measurement)
8. [Evaluation metrics](#8-evaluation-metrics)
9. [Final results](#9-final-results)
10. [Run quality control](#10-run-quality-control)
11. [Project history and fixes](#11-project-history-and-fixes)
12. [Paper outputs (tables and figures)](#12-paper-outputs-tables-and-figures)
13. [Limitations and reviewer risks](#13-limitations-and-reviewer-risks)
14. [Venue, timeline and tasks](#14-venue-timeline-and-tasks)
15. [Repository guide and reproduction](#15-repository-guide-and-reproduction)
16. [Glossary](#16-glossary)

---

## 1. Summary

GreenVLM measures where Vision-Language Model (VLM) inference energy goes, and whether that energy buys accuracy. Every answer has two phases: **Seeing** (prefill: reading the image and the question) and **Speaking** (decode: generating the answer tokens).

Zhan et al. (ACM MM 2026) reported that speaking uses 86–97% of VLM energy, so "seeing is free". They measured image captioning, where answers are long. We test real short-answer tasks (documents, charts, object probing), where the model reads hundreds to thousands of visual tokens but answers in 1–5 words.

**Final results** (v4 run: 8 models, 6 tasks, 71,932 answers, hardware-counter energy):

- Short-answer tasks are seeing-dominated: **77–97%** of energy at 896 px for standard VLMs (DocVQA 77–88%, ChartQA 79–92%, POPE 89–97%).
- Captioning reproduces Zhan et al.: speaking dominates (seeing 25–45%). Reasoning VLMs (Qwen3-VL) are speaking-dominated on every task (18–54%).
- Extra visual energy pays off only for detail-heavy tasks: InternVL3-8B DocVQA goes from 70 to 91 ANLS for 2.5× the energy, while POPE accuracy stays flat.
- **Pixels ≠ tokens:** 7 of 8 models receive the same visual tokens at 224 and 448 px, so downscaling below a model's tile size saves no energy and loses accuracy.
- **Runaway tail:** without a token cap, 1–10% of answers (34% for Qwen3-VL-2B captions) loop to the context limit and use 71–87% of a cell's energy; median energy is unchanged.
- Choosing resolution by task saves **51–82%** of energy on POPE for at most 3.9 points; an oracle router could save 35–78% on ChartQA and POPE with no accuracy loss.
- The time-based seeing/speaking split agrees with direct hardware measurement within 2%.

---

## 2. Background and related work

Whether seeing or speaking dominates depends on how many visual tokens go in and how many answer tokens come out. Captioning emits 40–150 tokens, so decode dominates. Document, chart and probing questions emit 1–5 tokens, so prefill should dominate. Zhan et al. never tested that regime.

| Work | What it does | How GreenVLM differs |
|---|---|---|
| [Zhan et al., "Seeing is Free, Speaking is Not" (ACM MM 2026)](https://arxiv.org/abs/2607.09520) | Edge VLM energy profiling on captioning; decode = 86–97% of energy; visual-token pruning saves ≤10% | We reproduce their regime (COCO) and show where it stops holding (short answers), with accuracy for every inference |
| [Duan et al., "From Single-Shot QA to Continuous Perception" (arXiv 2611.00036, Nov 2026)](https://arxiv.org/pdf/2611.00036) | Jetson boards, 40 COCO images; prefill = 92–97% under continuous perception; regression split | Real benchmarks, 8 models, 3 resolutions, task accuracy, desktop GPU |
| [Seeing at the Edge (arXiv 2610.20136, Oct 2026)](https://arxiv.org/pdf/2610.20136) | Image vs no-image energy regression on edge platforms | Similar to our token probe; we add accuracy and resolution policy |
| [Modality Inflation (arXiv 2512.22695)](https://arxiv.org/pdf/2512.22695v2) | Stage-level MLLM energy on A100 | Datacenter GPU, no task accuracy |
| [CARES (arXiv 2510.19496)](https://arxiv.org/html/2510.19496v1) | Predicts the minimal sufficient input resolution per query | We quantify how much energy such routing can save (oracle headroom) |

Duan et al. and Seeing at the Edge appeared within about 3 months of the ARR deadline, so ACL policy should treat them as contemporaneous (check the current call for papers). We cite and extend them; we do not claim to refute anyone.

**Contribution in one line:** an accuracy-aware, hardware-validated energy breakdown of 8 VLMs on 6 real tasks, showing when seeing costs more than speaking and when that cost is worth paying.

---

## 3. Research questions and hypotheses

Central question: **when does looking at an image cost more than generating the answer, and is the extra visual energy worth it?**

| ID | Hypothesis | Final verdict (v4) |
|---|---|---|
| H1 Task crossover | On short-answer tasks seeing is the majority of energy; on captioning, speaking is | **Confirmed**: 77–97% seeing at 896 px on short answers; COCO 25–45% |
| H2 Visual tokens | Seeing share rises with the number of visual tokens | **Confirmed**: 61–84% at each model's lowest token count → 88–94% at its highest |
| H3 Energy–accuracy | More visual energy buys accuracy only when the task needs detail | **Confirmed**: large gains on DocVQA/ChartQA, flat on POPE |
| H4 Architecture | Dynamic-tiling models keep seeing-dominance as resolution grows; fixed-input models do not | **Confirmed with a nuance**: in Ollama, Qwen3-VL behaves as fixed (1,026 tokens at every size) |
| Reasoning caveat | Chain-of-thought re-inflates decode energy | **Confirmed**: Qwen3-VL seeing share 18–54% |
| Budget | A token cap mainly protects against rare runaway loops | **Confirmed, stronger than in v3**: looping answers use 71–87% of a cell's energy |

---

## 4. Methodology: what we test and how

GreenVLM is a controlled measurement study: we vary four factors, hold everything else fixed, and record accuracy and energy for every answer. The same 250 images per task are used in every condition, so all comparisons are paired.

![Measurement pipeline](final/figures/pipeline.png)


### Study design

| Role | Variables |
|---|---|
| Factors we vary | Model (8) · task (6) · input resolution (224, 448, 896 px) · output budget (capped 512 tokens, uncapped) |
| Held constant | GPU and driver · serving software and versions · 4-bit weights · greedy decoding (temperature 0) · one prompt per task · batch size 1 · one request at a time · 8,192-token context · model loaded and warmed up before measuring · no other GPU work |
| What we measure | Task accuracy · total energy (hardware counter and sampled) · seeing and speaking energy · visual tokens · output tokens · phase times and latency · stop reason (finished or hit the cap) |

Full grid: 8 × 6 × 3 × 2 = 288 conditions × 250 answers = **72,000 inferences**.

### The eight experiments (all from the same run)

| # | Experiment | Question | How it is measured |
|---|---|---|---|
| E1 | Task crossover | Does seeing or speaking dominate, and does it depend on the task? | Seeing share per model × task × resolution; short-answer tasks vs COCO |
| E2 | Visual tokens | How does seeing share grow with visual tokens? | Seeing share and energy vs measured visual tokens per model |
| E3 | Energy–accuracy trade-off | Is the extra visual energy worth it? | Accuracy vs energy across the 3 resolutions per model × task |
| E4 | Pixels vs tokens | Does a smaller input image save energy? | 224 vs 448 px for models that receive the same visual tokens at both sizes |
| E5 | Output budget and runaway | What does a token cap change? | Capped vs uncapped, paired per answer: energy, accuracy, empty answers, looping answers and their energy share |
| E6 | Reasoning and model scale | How do reasoning models and model size change the picture? | Qwen3-VL 2B / 4B / 8B vs standard VLMs: thinking tokens, seeing share, accuracy vs energy |
| E7 | Measurement validation | Is the time-based split correct? | Hardware counter vs 20 ms sampling per answer; v3 probe (direct prefill energy); idle baselines |
| E8 | Energy-aware policy | How much energy could a smarter setting save? | Offline simulation from the logs: per-task static resolution, 448 px instead of 896 px, oracle upper bound |

### What happens for each answer

1. Read the sample (image, prompt, accepted answers) from `metadata.json`.
2. Resize the image to the condition's resolution (square) and encode it as PNG.
3. Read the GPU hardware energy counter and start the 20 ms power sampler.
4. Send one request: greedy decoding, the condition's output budget, 8,192-token context.
5. Receive the answer with its timings: prefill time, decode time, prompt tokens, output tokens, stop reason.
6. Stop the sampler and read the energy counter again.
7. Compute total energy and split it into seeing and speaking by phase time.
8. Score the final answer (never the thinking text) with the task's metric.
9. Write the full record to `checkpoint.jsonl` immediately (resume-safe).
10. After each 250-answer cell, check for cache reuse (prompt tokens below 90% of the cell median).

### Run order

1. Capped budget, then uncapped budget. Within each:
   1. For each of the 8 models: unload every other model, load this one, one warm-up request (not measured).
   2. Tasks in this order: DocVQA → POPE_random → ChartQA → POPE_popular → COCO → POPE_adversarial.
   3. For each task, the 3 resolutions, each over all 250 samples.
2. Unload the model when it finishes.
3. Score all records at the end.

### Statistical analysis

- 95% bootstrap confidence intervals for every accuracy, seeing share and mean energy (2,000 resamples).
- Differences between conditions (448 vs 896 px, a policy vs always-896) use a paired bootstrap of the per-answer difference.
- Energy is reported as mean and median; looping answers are analysed separately because they skew the mean.
- Only answers present in every condition (all 3 resolutions × both budgets) enter the analysis: 71,850 of 71,932 records.

---

## 5. Experimental setup

### Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB, Blackwell; power limit 180 W |
| Driver / CUDA | 595.99.02 / 13.2 |
| Serving | Ollama 0.40.11 (7 models, GGUF weights); HuggingFace Transformers 5.22.2 + bitsandbytes 0.50.2 (InternVL) |
| Python stack | torch 2.11.0+cu128, accelerate 1.15.0, pynvml, pycocoevalcap |
| Ollama server | `OLLAMA_NUM_PARALLEL=1` (one request at a time) |

Exact versions for the final run: `run_meta/v4_env_info.txt`.

### Models (8)

| Model | Type | Backend | Weights | Visual tokens 224 / 448 / 896 px |
|---|---|---|---|---|
| InternVL3-8B | Standard, dynamic tiling | HF Transformers | 4-bit NF4 | 259 / 259 / 1,283 |
| Gemma4-12B | Standard (thinking off) | Ollama | Q4_K_M | 83 / 83 / 363 |
| MiniCPM-V-8B | Standard, dynamic tiling | Ollama | Q4_0 | 66 / 66 / 331 |
| Ministral-3-8B | Standard | Ollama | Q4_K_M | 72 / 272 / 1,056 |
| LLaVA-7B | Standard, fixed input | Ollama | Q4_0 | 577 / 577 / 577 |
| Qwen3-VL-2B | Reasoning (thinking on) | Ollama | Q4_K_M | 1,026 at every size |
| Qwen3-VL-4B | Reasoning (thinking on) | Ollama | Q4_K_M | 1,026 at every size |
| Qwen3-VL-8B | Reasoning (thinking on) | Ollama | Q4_K_M | 1,026 at every size |

Visual tokens = prompt tokens with the image minus prompt tokens without it (validation probe). The v4 prompt-token logs reproduce the same differences. Ministral-3-8B's built-in system prompt adds about 565 text tokens to every prefill; "seeing" therefore means prefill of image + prompt.

### Tasks (6)

| Task | Question type | Typical answer | Main metric |
|---|---|---|---|
| DocVQA | Questions about scanned documents | 1–5 tokens | ANLS |
| ChartQA | Questions about charts (125 human + 125 augmented) | 1–5 tokens | Relaxed accuracy |
| POPE_random | Is object X in the image? (random negatives) | 1–2 tokens | Accuracy, F1 |
| POPE_popular | Same; negatives = frequent COCO objects | 1–2 tokens | Accuracy, F1 |
| POPE_adversarial | Same; negatives = objects that co-occur with the scene | 1–2 tokens | Accuracy, F1 |
| COCO | Two-sentence image description | 35–60 tokens | METEOR, ROUGE-L |

### Run settings

- Resolutions: each image resized to 224×224, 448×448 and 896×896 px (square), sent as PNG.
- Decoding: greedy (temperature 0), identical for all models.
- Budgets: **capped** (max 512 output tokens) and **uncapped** (until the model stops); 8,192-token context for every request.
- Qwen3-VL thinking on (thinking tokens count toward the budget); Gemma4 thinking off.

---

## 6. Data preprocessing (v4 dataset)

`data/full_samples_v4/` holds 6 tasks × 250 samples, one question per unique image within each task, built deterministically (seed 42) by `src/download_datasets.py`.

**Why one question per unique image.** These benchmarks ask several questions about the same image. If the same image came up twice in a row, the server could reuse cached work and seeing would look nearly free. Unique images make every sample an independent seeing measurement. Images are deduplicated by the MD5 hash of their decoded pixels.

| Task | Source (HuggingFace) | Split | Selection rule | Ground truth |
|---|---|---|---|---|
| DocVQA | lmms-lab/DocVQA (config DocVQA) | validation | First 250 unique images | All accepted answers (1–4) |
| ChartQA | HuggingFaceM4/ChartQA | test | 125 human + 125 augmented, all images different | Label |
| POPE_random | lmms-lab/POPE, category random | test | 125 yes + 125 no, unique images within the task | yes / no |
| POPE_popular | lmms-lab/POPE, category popular | test | 125 yes + 125 no, unique images within the task | yes / no |
| POPE_adversarial | lmms-lab/POPE, category adversarial | test | 125 yes + 125 no, unique images within the task | yes / no |
| COCO | lmms-lab/COCO-Caption | val | First 250 unique images | All reference captions (5–6) |

All three POPE splits use the same 250 images with different questions; Section 7 explains how cache reuse between them is prevented.

**Prompts** (standard lmms-eval post-prompts, stored in `metadata.json`):

| Task | Prompt sent to the model |
|---|---|
| DocVQA, ChartQA, POPE (all splits) | `{question}` + "Answer the question using a single word or phrase." |
| COCO | "Describe this image concisely in 2 sentences." |

COCO keeps a two-sentence description on purpose: its role is the long-answer contrast matching Zhan et al.'s regime. Images are stored at original resolution and resized to square at run time so every model receives identical pixel counts (a controlled design choice that distorts aspect ratio).

---

## 7. Energy measurement

Each answer's energy is measured two ways at once, then split into seeing and speaking by phase time.

1. **Total energy.** NVML's hardware energy counter (`nvmlDeviceGetTotalEnergyConsumption`) is read just before and after each request. A background thread also samples GPU power every 20 ms and integrates it (E = Σ P·Δt). Final results use the **hardware counter**; it reads 3% more than the sampler overall (2–9% per model).
2. **Phase times.** Ollama reports prefill time (`prompt_eval_duration`) and decode time (`eval_duration`). For InternVL, prefill time is time-to-first-token.
3. **Seeing/speaking split.** seeing share = t_prefill / (t_prefill + t_decode); E_seeing = E × share; E_speaking = E × (1 − share). A cell's seeing share is the sum of seeing energy over the sum of total energy for its answers.
4. **Marginal energy.** Idle power × wall time is subtracted. Idle power: 8.9 W before the run, 7.2 W after; 8.0 W used.
5. **Validation of the split.** On 2,400 runs (v3 probe), each sample was re-run with a 1-token answer (almost pure seeing) and measured with the hardware counter. Measured ÷ time-split seeing energy = **0.98** overall (0.94–1.08 per model); 78% of cells within ±10%.
6. **Cache safety.** `OLLAMA_NUM_PARALLEL=1`; the three POPE splits never run back to back; each model is unloaded before the next; a detector flags any answer whose processed prompt tokens fall below 90% of its cell median. **0 flags** in the final run.
7. **Per-answer record** (`checkpoint.jsonl`): prompt, prediction (final answer only), ground truth, prompt and output tokens, phase durations, total and load duration, wall time, stop reason, counter and sampled energy, seeing/speaking energy, thinking length, error and cache flags.

---

## 8. Evaluation metrics

All metrics are re-computed from the saved predictions by `src/final_analysis_v4.py` (and `src/metrics.py`, tested in `tests/test_metrics.py`).

| Task | Metric | Exact rule |
|---|---|---|
| DocVQA | ANLS, as implemented in lmms-eval / VLMEvalKit | Lowercase, strip, collapse spaces. Similarity = 1 − (Levenshtein distance ÷ longer length), best over all accepted answers; 0 when below 0.5 (an exact 0.5 is kept). Mean × 100 |
| ChartQA | Relaxed accuracy, two versions | **Official** (Masry et al. 2022; Pix2Struct code): numbers within 5% (a trailing % divides by 100), else case-insensitive exact match. **Format-robust**: first number in the answer for numeric targets, leading phrase for text targets, same 5% rule. Both reported (human, augmented, mean); format-robust is used in the energy–accuracy analysis |
| POPE (each split) | Accuracy, precision, recall, F1, yes-ratio | Official POPE parser: text before the first period, commas removed, split on spaces; "no" if the words contain No/no/not, else "yes". Positive class = yes. Also pooled over the 3 splits |
| COCO | METEOR and ROUGE-L (main), BLEU-4 | Official COCO caption toolkit (`pycocoevalcap`, PTB tokenizer), corpus-level per cell. CIDEr-D in the appendix only: its length penalty targets one-sentence captions and scores two-sentence descriptions near zero |

**Scoring decisions made after the run** (no new inference; all answers re-scored):

- ANLS now matches the lmms-eval code whose prompts we use; the stricter paper wording scored 2–3.6 points lower because many short numeric answers land exactly on the 0.5 boundary.
- ChartQA's official rule penalizes formatting ("41%" for a target of "41" counts as wrong), cutting some models by up to 45 points; both versions are reported.
- CIDEr-D ranked models by caption brevity on two-sentence descriptions, so METEOR and ROUGE-L are the COCO quality metrics.

| Energy / behaviour metric | Definition |
|---|---|
| Total energy E (J) | Hardware-counter energy per answer |
| Seeing share (%) | Seeing energy ÷ total energy per cell |
| Marginal energy (J) | E − idle power × wall time |
| Visual tokens | Prompt tokens with image − without image |
| Output tokens | Generated tokens, including Qwen thinking tokens |
| Empty-answer rate (%) | Answers with no visible text (Qwen spending its budget on thinking) |
| Looping (runaway) answers | Uncapped answers longer than 512 tokens, and their share of the cell's energy |

---

## 9. Final results

All numbers are from the capped run with hardware-counter energy unless stated. Source files: `final/tables/` and `final/figures/`.

### 9.1 Seeing dominates short answers (H1)

Seeing share of energy at 896 px:

| Task | Standard VLMs | Qwen3-VL (reasoning) |
|---|---|---|
| DocVQA | 77–88% | 33–39% |
| ChartQA | 79–92% | 28–36% |
| POPE (3 splits) | 89–97% | 45–54% |
| COCO (two-sentence description) | 25–45% | 18–22% |

![Fig. 1: seeing share at 896 px per model and task](final/figures/fig1_seeing_share.png)

### 9.2 Seeing grows with visual tokens (H2)

For standard models the short-answer seeing share rises from 61–84% at their lowest token count to 88–94% at their highest (LLaVA-7B stays at 84%: its input is always 577 tokens). Qwen3-VL stays at 32–46% because it always receives 1,026 tokens and spends most energy thinking.

![Fig. 2: seeing share vs visual tokens](final/figures/fig2_tokens_vs_share.png)

### 9.3 Extra visual energy pays off only when the task needs detail (H3)

Accuracy at 224 / 448 / 896 px:

| Model | DocVQA ANLS | ChartQA (format-robust) | POPE accuracy (3 splits) |
|---|---|---|---|
| InternVL3-8B | 40 / 70 / 91 | 68 / 86 / 90 | 93 / 92 / 92 |
| Gemma4-12B | 32 / 43 / 91 | 54 / 73 / 86 | 85 / 85 / 89 |
| MiniCPM-V-8B | 36 / 51 / 85 | 50 / 70 / 83 | 90 / 88 / 90 |
| Ministral-3-8B | 28 / 72 / 88 | 30 / 83 / 89 | 74 / 82 / 84 |
| LLaVA-7B | 26 / 34 / 34 | 21 / 27 / 26 | 76 / 76 / 77 |
| Qwen3-VL-2B | 50 / 86 / 88 | 61 / 83 / 81 | 92 / 91 / 92 |
| Qwen3-VL-4B | 56 / 89 / 91 | 63 / 86 / 86 | 92 / 93 / 92 |
| Qwen3-VL-8B | 64 / 91 / 92 | 70 / 88 / 88 | 91 / 92 / 91 |

Going from 448 to 896 px gives a significant gain (paired bootstrap, 95%) for 4 of 8 models on DocVQA and ChartQA, and 3 of 8 on POPE. For InternVL3-8B, DocVQA energy rises from 35 J to 89 J per answer for +21 ANLS; on POPE the same step buys nothing.

![Fig. 3: accuracy vs energy per answer](final/figures/fig3_pareto.png)

### 9.4 Pixels ≠ tokens

7 of 8 models receive the same visual tokens at 224 and 448 px, so 224 px never saves energy. InternVL3-8B DocVQA costs 35.7 J vs 35.3 J at the two sizes but scores 40 vs 70 ANLS. For Qwen3-VL a smaller image costs *more*: Qwen3-VL-8B uses 417 J at 224 px vs 331 J at 448 px, because it thinks longer about a blurry image.

![Fig. 4: 224 vs 448 px, energy and DocVQA ANLS](final/figures/fig4_pixels_not_tokens.png)

### 9.5 Runaway tail (output budget)

Without a cap, a few answers loop until the 8,192-token context fills and use most of the energy:

| Model · task (uncapped) | Answers that loop | Their share of energy |
|---|---|---|
| MiniCPM-V-8B · COCO | 5.0% | 87% |
| Qwen3-VL-2B · ChartQA | 10.5% | 81% |
| Qwen3-VL-2B · DocVQA | 9.4% | 80% |
| Gemma4-12B · DocVQA | 1.2% | 78% |
| Qwen3-VL-2B · COCO | 34.4% | 71% |

Per answer, uncapped energy has the same median as capped (ratio 0.99–1.03) but a mean up to 2.86× higher (MiniCPM-V-8B; Qwen3-VL-2B 2.47×, Gemma4-12B 1.48×). Looping answers are mostly wrong.

![Fig. 5: looping answers vs their energy share](final/figures/fig5_runaway_tail.png)

### 9.6 Reasoning models and scale

- Qwen3-VL 2B → 8B raises DocVQA from 89 to 95 ANLS (uncapped, 896 px) for 3.3× the energy (104 J → 340 J).
- The 512-token cap costs Qwen up to 6.4 points (Qwen3-VL-4B ChartQA), because thinking can use the whole budget and leave an empty answer; Qwen quality is therefore reported from the uncapped run.
- A sharper image means less thinking: Qwen3-VL-8B DocVQA drops from 417 J at 224 px to 340 J at 896 px.

### 9.7 Energy-aware resolution (simulated offline)

| Model | POPE at 448 instead of 896 px: energy saved | Accuracy change |
|---|---|---|
| MiniCPM-V-8B | 82% | −1.1 pt |
| Ministral-3-8B | 72% | −2.8 pt |
| InternVL3-8B | 64% | −0.7 pt |
| Gemma4-12B | 51% | −3.9 pt |

The static rule (cheapest resolution within 1 point of the best) picks 224 px for InternVL3-8B and MiniCPM-V-8B on POPE, saving 63% and 78%. DocVQA and ChartQA need 896 px. An oracle that picks the cheapest correct resolution per question would save 35–78% on ChartQA and POPE at equal or higher accuracy for the four dynamic-resolution models: the headroom for a confidence-based router.

![Fig. 6: energy saved on POPE at 448 px vs the oracle](final/figures/fig6_policy_pope.png)

### 9.8 Benchmark observations

- POPE behaves as designed: every model scores random ≥ popular ≥ adversarial (InternVL3-8B 96.0 / 92.8 / 87.6% at 896 px). Recall is identical across splits (same "yes" questions); only precision drops.
- ChartQA's official rule is very sensitive to answer format: Gemma4-12B scores 41% official vs 86% format-robust at 896 px.
- COCO's CIDEr-D is near zero for two-sentence descriptions; METEOR and ROUGE-L are used instead.
- Capped and uncapped answers are identical for non-reasoning models when no loop occurs (deterministic greedy decoding).

---

## 10. Run quality control

| Check | Result |
|---|---|
| Run time | 13 Dec 2026 07:07 → 14 Dec 2026 07:08 (24 h) |
| Records | 71,932 of 72,000 (99.9%); 0 error records; no warnings or tracebacks |
| Cache flags | 0; prompt tokens stable within every cell |
| Paired analysis set | 71,850 records (samples present in all 3 resolutions × both budgets) |
| Hardware counter ÷ sampler | 1.03 overall; per-model median 1.02–1.09 |
| Overhead outside timed phases | median 0.02–0.13 s per answer |
| Idle power | 8.9 W before, 7.2 W after |

**Missing records (34 per budget, the same samples in both budgets).** Ollama fails on these images every time; they are excluded by the paired analysis.

| Model | Task · resolution (sample ids) | Per budget |
|---|---|---|
| LLaVA-7B | ChartQA 224 (32, 59, 95, 187) · 448 (32, 36, 59, 95, 168) · 896 (14, 32, 36, 95, 168); DocVQA 224 (60, 238) · 448 (0) · 896 (0, 239) | 19 |
| Ministral-3-8B | DocVQA 224 (60, 69, 204, 232, 238); ChartQA 224 (154) | 6 |
| Gemma4-12B | DocVQA 224 (69, 138) · 448 (69, 238) | 4 |
| Qwen3-VL-2B | DocVQA 224 (112, 238) | 2 |
| Qwen3-VL-8B | DocVQA 224 (112, 241) | 2 |
| MiniCPM-V-8B | COCO 224 (75) | 1 |

Per-model counter/sampler ratios:

| Model | n | Median | IQR | p5 | p95 |
|---|---|---|---|---|---|
| Gemma4-12B | 8,992 | 1.047 | 0.293 | 0.749 | 1.402 |
| LLaVA-7B | 8,962 | 1.094 | 0.204 | 0.725 | 1.410 |
| MiniCPM-V-8B | 8,997 | 1.063 | 0.426 | 0.477 | 1.861 |
| Ministral-3-8B | 8,968 | 1.066 | 0.201 | 0.793 | 1.351 |
| InternVL3-8B | 9,000 | 1.080 | 0.247 | 0.816 | 1.347 |
| Qwen3-VL-2B | 8,996 | 1.029 | 0.135 | 0.840 | 1.246 |
| Qwen3-VL-4B | 9,000 | 1.027 | 0.073 | 0.933 | 1.153 |
| Qwen3-VL-8B | 8,996 | 1.022 | 0.047 | 0.977 | 1.124 |

Wide spreads (MiniCPM-V) come from sub-second answers, where counter granularity dominates; totals agree within 3%.

---

## 11. Project history and fixes

| Run | What it was | Main problem found |
|---|---|---|
| v4 (final, Dec 2026) | 8 models, 6 tasks, official metrics, hardware counter per answer, cache safety | — |
| v3 + probe | 8 models, 4 tasks, deduplicated images, both budgets; 2,400-run validation probe | See below |
| v2 | 6 models, uniform 512-token budget | Repeated images in the data |
| v1 | 6 models, 250 per task | Token budgets differed between models |
| Pilot | 3–5 models, 5 samples per task | Pipeline only |

| Problem found in v3 | Effect | v4 fix |
|---|---|---|
| POPE kept the first probe per image, so all answers were "yes" | Precision 100% for every model | Balanced 125 yes / 125 no per split |
| POPE split not recorded | Not comparable to POPE papers | Three separate POPE tasks |
| ChartQA accepted substrings ("1" for "10") | +0–4.5 points | Official + format-robust relaxed accuracy |
| Non-yes/no POPE answers counted as "no" | Small inflation | Official POPE parser |
| COCO used per-sentence BLEU | Not comparable | Official toolkit (METEOR, ROUGE-L, BLEU-4) |
| InternVL out-of-memory (Ollama models left in VRAM) | Missing samples | Models unloaded between runs |
| "Uncapped" limited by the 4,096-token default context | Loops cut at 4,096 | Context 8,192 set explicitly |
| Visual tokens and hardware energy not logged per answer | Needed a separate probe | Logged for every answer |
| InternVL output tokens counted as text chunks | Wrong counts | Counted from generated token ids |

---

## 12. Paper outputs (tables and figures)

Generated by `src/final_analysis_v4.py` and `src/make_figures_v4.py` into `results/v4/final/` (tables as CSV + LaTeX, figures as PDF + PNG).

| Output | File | Shows |
|---|---|---|
| Table 1 | `table1_models` | Models, backend, weights, visual tokens and prefill time per resolution |
| Table 2 | `table2_validation` | Hardware counter vs sampler; direct vs time-split seeing energy (probe) |
| Table 3 | `table3_main` | Quality (95% CI), energy and seeing share per model × task × resolution |
| Table 4 | `table4_runaway` | Looping answers and their energy share, uncapped |
| Table 5 | `table5_budget` | Uncapped vs capped energy, mean and median |
| Table 6 | `table6_policy` | Static, 448 px and oracle resolution policies |
| Appendix A1–A5 | `tableA1`–`tableA5` | POPE per split; ChartQA official vs robust; COCO metrics; Qwen capped vs uncapped; paired bootstrap tests |
| Fig. 1 | `fig1_seeing_share` | Seeing share at 896 px per model and task (H1) |
| Fig. 2 | `fig2_tokens_vs_share` | Seeing share vs visual tokens (H2) |
| Fig. 3 | `fig3_pareto` | Accuracy vs energy per task (H3) |
| Fig. 4 | `fig4_pixels_not_tokens` | 224 vs 448 px: same energy, lower accuracy |
| Fig. 5 | `fig5_runaway_tail` | Looping answers vs their energy share |
| Fig. 6 | `fig6_policy_pope` | Energy saved by lower resolution on POPE vs the oracle |

---

## 13. Limitations and reviewer risks

| Expected reviewer question | Our answer |
|---|---|
| Does this generalize beyond one RTX 5060 Ti? | Deliberate setting: local, single-user inference on consumer hardware. Duan et al. cover Jetson, Modality Inflation covers A100. Scope stated clearly |
| 4-bit quantization and batch size 1? | Matches how local VLMs are served; stated as scope |
| Is the time-based split valid? | Validated against the hardware counter (ratio 0.98 on 2,400 runs); v4 logs the counter for every answer |
| NVML measures the whole GPU, including idle | Idle baselines recorded; marginal energy reported |
| Only 250 samples per task | 95% CIs on every number; seeing-share CIs ±1–4 points; accuracy CIs about ±5 points; paired tests |
| Are "pixels ≠ tokens" results specific to Ollama? | Partly, and that is the point: it describes what deployed stacks actually do |
| Square resizing distorts documents | Controlled design so all models get identical pixel counts |
| Is this just a measurement study? | Adds an energy-aware policy simulation and oracle headroom; a confidence-based router is future work |
| Overlap with Zhan / Duan / Seeing at the Edge | Contemporaneous; we add accuracy, real benchmarks, 8 models, resolution sweep and runaway analysis |
| ChartQA official scores look low for some models | Official rule penalizes answer format; both official and format-robust reported |
| 0.1% of requests fail in Ollama | Same samples every time; excluded by paired analysis; listed in Section 10 |

---

## 14. Venue, timeline and tasks

Submission: ACL 2027 via ACL Rolling Review, efficiency track. Deadline **4 Jan 2027 AoE** (5 Jan, about 6 PM Dhaka time).

| Venue | Fit | Rough odds if well written (our estimate) |
|---|---|---|
| ACL 2027 main | Efficiency track; measurement study that corrects a cited claim | 25–35% |
| ACL 2027 Findings | Same submission; realistic target | 50–60% |
| ACM MM 2027 (spring) | Natural home of Zhan et al.; fallback with ARR reviews | 30–35% |
| TMLR (rolling) | Values correct, well-evidenced claims | 60%+ |

| Dates | Work | Status |
|---|---|---|
| 13–14 Dec | Final v4 run (24 h) | Done |
| 17–18 Dec | Re-scoring, tables, figures, repo sync | Done |
| 18–22 Dec | Introduction, related work, method and results sections on the ACL template | Next |
| by 22 Dec | Full first draft | |
| 23–28 Dec | Co-author and supervisor review | |
| 29 Dec–3 Jan | Revision, Limitations, Responsible NLP checklist, anonymization, appendix | |
| 4 Jan 2027 AoE | Submit | |

Open tasks:

- [x] Final v4 run and analysis
- [ ] Download the ACL/ARR LaTeX template into `paper/`
- [ ] Related work (Zhan, Duan, Seeing at the Edge, Modality Inflation, CARES, token pruning, LLM energy)
- [ ] Introduction and contribution list
- [ ] Method section (setup, measurement, validation, metrics)
- [ ] Results section from the final tables and figures
- [ ] Limitations and ethics statement
- [ ] Method figure as a white-background vector PDF
- [ ] Responsible NLP checklist (including AI-assistant disclosure)
- [ ] Proofreading and anonymization check

---

## 15. Repository guide and reproduction

All code is in `src/` and runs from the project root (`GreenVLM/`).

| Path | Contents |
|---|---|
| `src/main_benchmark.py` | Runs one model over tasks × resolutions; energy, timing, checkpoint, resume |
| `src/energy_profiler.py` | 20 ms NVML power sampling |
| `src/internvl_backend.py` | HuggingFace backend for InternVL3-8B |
| `src/download_datasets.py` | Builds the v4 dataset |
| `src/metrics.py` | ANLS (lmms-eval rule), ChartQA official + robust, POPE parser, COCO toolkit |
| `src/score_v4.py` | Official scoring at the end of the run |
| `src/final_analysis_v4.py` | Re-scoring, CIs, paired tests, all tables |
| `src/make_figures_v4.py` | All paper figures |
| `src/run_full_benchmark.sh` | Runs every model in `configs/models.yaml` for one budget |
| `tests/test_metrics.py` | Metric tests |
| `data/full_samples_v4/` | Final dataset (`metadata.json`, `README_data.md`, images) |
| `results/v4/{capped,uncapped}/` | Per-answer records (`checkpoint.jsonl`) |
| `results/v4/final/` | Final tables, figures, `summary.json` |
| `run_meta/` | Environment snapshot and idle-power baselines |
| `logs/final_run.sh` | Final run script |
| `archive/` | v3 and earlier results, data and pilot code (not tracked) |

**Reproduce:**

1. Python venv in the parent folder (`../.venv`), Ollama with the 7 models pulled, Java (COCO metrics), `OLLAMA_NUM_PARALLEL=1` for the Ollama service.
2. Build data: `python3 src/download_datasets.py` (v4 mode).
3. Test metrics: `python3 -m pytest tests/test_metrics.py`.
4. Run: `nohup systemd-inhibit --what=sleep:idle bash logs/final_run.sh > logs/final_run.log 2>&1 &` (about 24 h; resumable).
5. Analyse: `python3 src/final_analysis_v4.py --export results/v4/export_v4.jsonl.gz --official results/v4/official_scores.csv --out results/v4/final`, then `python3 src/make_figures_v4.py --final results/v4/final`.

---

## 16. Glossary

| Term | Meaning |
|---|---|
| Seeing (prefill) | The model processes the image and prompt before writing anything |
| Speaking (decode) | The model generates answer tokens one at a time |
| Seeing share | Fraction of an answer's energy spent on seeing |
| Visual tokens | The pieces an image becomes inside the model; set by the model's resizing or tiling, not by input pixels |
| Tile size | The image size a model processes per tile; below it, images are upscaled and cost the same |
| Capped / uncapped | Output limited to 512 tokens / generated until the model stops (8,192-token context) |
| Looping (runaway) answer | An uncapped answer stuck in repetition until the context limit |
| NVML | NVIDIA's library for GPU power and the hardware energy counter |
| Marginal energy | Energy minus idle GPU power over the same time |
| ANLS | Average Normalized Levenshtein Similarity (DocVQA) |
| Relaxed accuracy | ChartQA metric: numbers within 5% count as correct |
| Oracle router | Picks the cheapest correct resolution per question using the answers; an upper bound only |
| Paired comparison | Only samples present in every condition are compared |
| ARR / AoE | ACL Rolling Review / Anywhere on Earth (UTC−12) |
