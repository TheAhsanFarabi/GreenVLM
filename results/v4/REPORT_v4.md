# GreenVLM v4 — Factual QC & Results Report

_Computed values only; no interpretation._

## Section A — Run integrity

- Run start: `GreenVLM v4 FINAL RUN — start Sun Dec 13 07:07:36 AM +06 2026`
- Run end: `GreenVLM v4 FINAL RUN — complete Mon Dec 14 07:08:24 AM +06 2026`
- Phase markers: PHASE 1 (capped) and PHASE 2 (uncapped) present in log.
- Expected records: **72000** (2 phases x 8 models x 6 tasks x 3 res x 250)
- Actual records: **71932**  | missing: **68**  | error records: **0**  | cache_flag: **0**
- WARN lines in log: 0; Traceback/Exception lines: 0

Per-model record totals (both phases summed):

| model | records | missing | errors | cache_flag |
|---|---|---|---|---|
| gemma4_12b | 8992 | 8 | 0 | 0 |
| llava_7b | 8962 | 38 | 0 | 0 |
| minicpm-v_8b | 8998 | 2 | 0 | 0 |
| ministral-3_8b | 8988 | 12 | 0 | 0 |
| OpenGVLab_InternVL3-8B-hf | 9000 | 0 | 0 | 0 |
| qwen3-vl_2b | 8996 | 4 | 0 | 0 |
| qwen3-vl_4b | 9000 | 0 | 0 | 0 |
| qwen3-vl_8b | 8996 | 4 | 0 | 0 |

Missing records (first 50):

- capped gemma4_12b DocVQA 224x224 id=69
- capped gemma4_12b DocVQA 224x224 id=138
- capped gemma4_12b DocVQA 448x448 id=69
- capped gemma4_12b DocVQA 448x448 id=238
- capped llava_7b DocVQA 224x224 id=60
- capped llava_7b DocVQA 224x224 id=238
- capped llava_7b DocVQA 448x448 id=0
- capped llava_7b DocVQA 896x896 id=0
- capped llava_7b DocVQA 896x896 id=239
- capped llava_7b ChartQA 224x224 id=32
- capped llava_7b ChartQA 224x224 id=59
- capped llava_7b ChartQA 224x224 id=95
- capped llava_7b ChartQA 224x224 id=187
- capped llava_7b ChartQA 448x448 id=32
- capped llava_7b ChartQA 448x448 id=36
- capped llava_7b ChartQA 448x448 id=59
- capped llava_7b ChartQA 448x448 id=95
- capped llava_7b ChartQA 448x448 id=168
- capped llava_7b ChartQA 896x896 id=14
- capped llava_7b ChartQA 896x896 id=32
- capped llava_7b ChartQA 896x896 id=36
- capped llava_7b ChartQA 896x896 id=95
- capped llava_7b ChartQA 896x896 id=168
- capped minicpm-v_8b COCO 224x224 id=75
- capped ministral-3_8b DocVQA 224x224 id=60
- capped ministral-3_8b DocVQA 224x224 id=69
- capped ministral-3_8b DocVQA 224x224 id=204
- capped ministral-3_8b DocVQA 224x224 id=232
- capped ministral-3_8b DocVQA 224x224 id=238
- capped ministral-3_8b ChartQA 224x224 id=154
- capped qwen3-vl_2b DocVQA 224x224 id=112
- capped qwen3-vl_2b DocVQA 224x224 id=238
- capped qwen3-vl_8b DocVQA 224x224 id=112
- capped qwen3-vl_8b DocVQA 224x224 id=241
- uncapped gemma4_12b DocVQA 224x224 id=69
- uncapped gemma4_12b DocVQA 224x224 id=138
- uncapped gemma4_12b DocVQA 448x448 id=69
- uncapped gemma4_12b DocVQA 448x448 id=238
- uncapped llava_7b DocVQA 224x224 id=60
- uncapped llava_7b DocVQA 224x224 id=238
- uncapped llava_7b DocVQA 448x448 id=0
- uncapped llava_7b DocVQA 896x896 id=0
- uncapped llava_7b DocVQA 896x896 id=239
- uncapped llava_7b ChartQA 224x224 id=32
- uncapped llava_7b ChartQA 224x224 id=59
- uncapped llava_7b ChartQA 224x224 id=95
- uncapped llava_7b ChartQA 224x224 id=187
- uncapped llava_7b ChartQA 448x448 id=32
- uncapped llava_7b ChartQA 448x448 id=36
- uncapped llava_7b ChartQA 448x448 id=59

## Section B — Measurement checks

Idle power (W):

| scope | n | draw_mean | draw_median | instant_mean | instant_median |
|---|---|---|---|---|---|
| IDLE_before | 598 | 8.88 | 8.86 | 8.95 | 8.82 |
| IDLE_after | 598 | 7.19 | 7.28 | 7.32 | 7.27 |

E_counter_j / E_sampled_j and overhead per model:

| model | n | ratio_median | ratio_IQR | p5 | p95 | overhead_median_s |
|---|---|---|---|---|---|---|
| gemma4_12b | 8992 | 1.047 | 0.293 | 0.749 | 1.402 | 0.071 |
| llava_7b | 8962 | 1.094 | 0.204 | 0.725 | 1.41 | 0.074 |
| minicpm-v_8b | 8997 | 1.063 | 0.426 | 0.477 | 1.861 | 0.033 |
| ministral-3_8b | 8968 | 1.066 | 0.201 | 0.793 | 1.351 | 0.036 |
| OpenGVLab_InternVL3-8B-hf | 9000 | 1.08 | 0.247 | 0.816 | 1.347 | 0.022 |
| qwen3-vl_2b | 8996 | 1.029 | 0.135 | 0.84 | 1.246 | 0.11 |
| qwen3-vl_4b | 9000 | 1.027 | 0.073 | 0.933 | 1.153 | 0.129 |
| qwen3-vl_8b | 8996 | 1.022 | 0.047 | 0.977 | 1.124 | 0.128 |

(Per-cell prompt_eval_count / prompt_eval_duration / eval_count medians and pec spread: see B_measurement.csv, scope=cell.)

## Sections C / D / E / F

- C_scores.csv/.json — official metrics per phase x model x task x resolution (+ POPE_avg3).
- D_energy.csv/.json — energy & behaviour per cell (E_counter & tot_j, seeing share, times, tokens, thinking, runaway).
- E_v3_vs_v4.csv/.json — v3 vs v4 seeing share & mean energy (capped), flag_gt15pct.
- export_v4.jsonl.gz — 71932 records, 9.15 MB (prompt/question text excluded).
