# GreenVLM — The Illusion of "Free" Vision in Real-World Multimodal Tasks

Empirical study of VLM inference energy. On open-ended captioning, text decoding dominates
energy (the prior "seeing is free" claim); on **short-answer** tasks (DocVQA, ChartQA, POPE) the
**visual prefill ("seeing") dominates** instead. GreenVLM measures this crossover across 8 models,
4 tasks, and 3 image resolutions on a local GPU (NVML energy). Full write-up: `docs/PROJECT_PLAN.md`
and `results/v3/FINAL_REPORT_v3.md`.

## Layout
```
README.md  requirements.txt  .gitignore
src/        # all code (run from the project root)
configs/    # models.yaml — model registry + run defaults
data/       # datasets (data/full_samples_v3 is the active v3 set)
results/    # results/v3/{capped,uncapped} is the active run
docs/       # PROJECT_PLAN.md, reports, co-author guide, reference paper
paper/      # templates/ (CVPR submission template)
logs/       # run logs (git-ignored)
run_meta/   # env_info, idle-power CSVs, misc run metadata
archive/    # old result sets, data, backups, misc (git-ignored)
```

## src/ files
**Run** — `main_benchmark.py` (benchmark runner: tasks×res×samples, NVML energy, checkpoint/resume,
plots) · `energy_profiler.py` (NVML/RAPL/CPU power → Joules) · `internvl_backend.py` (HF transformers
backend for InternVL) · `download_datasets.py` (dedup downloader; balanced POPE; COCO refs) ·
`run_full_benchmark.sh` (config-driven, resumable orchestrator).
**Analyze** — `analyze_results.py` (canonical metrics: ANLS/relaxed/POPE-F1/COCO-BLEU + review CSVs) ·
`make_combined_figures.py` (cross-model phase-transition / Pareto / efficiency figures) ·
`reanalyze_v3.py` (idle-subtracted re-analysis; policy & runaway-tail CSVs) ·
`probe_prefill.py` (prefill-vs-decode energy-split validation).

## Run (always from the project root)
```bash
# Full v3 run, both token regimes, sequential (clean energy), resumable — re-run to continue:
nohup bash -c '
  DATA_DIR=data/full_samples_v3 OUT_ROOT=results/v3/capped   MAX_TOKENS=512 bash src/run_full_benchmark.sh
  DATA_DIR=data/full_samples_v3 OUT_ROOT=results/v3/uncapped MAX_TOKENS=-1  bash src/run_full_benchmark.sh
' > logs/v3_run.log 2>&1 &

# Stop (to use the PC):   pkill -f run_full_benchmark.sh ; pkill -f main_benchmark.py
# Resume:                 re-run the same command (checkpoints skip finished work)

# Free VRAM before the InternVL (HF) model runs:
for m in $(ollama ps | awk 'NR>1{print $1}'); do ollama stop "$m"; done
```

## Analyze
```bash
python3 src/analyze_results.py --results-dir results/v3/capped --data-dir data/full_samples_v3
python3 src/make_combined_figures.py --results-dir results/v3/capped
python3 src/reanalyze_v3.py --results-dir results/v3 --out results/v3/reanalysis --idle-w 11.3
python3 src/probe_prefill.py            # prefill/decode split validation
```

## Energy hygiene
Run with the GPU otherwise **idle** — close Chrome/VS Code and stop other GPU jobs. NVML measures the
whole GPU, so any background GPU use contaminates the energy numbers.
