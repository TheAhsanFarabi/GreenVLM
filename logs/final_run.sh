#!/bin/bash
# =============================================================================
# GreenVLM v4 — FINAL RUN (do not edit while running).
# Runs capped then uncapped for all 8 models, then official scoring.
# Resumable: re-running the same command skips finished work and retries 'error' records.
# =============================================================================
set -u
cd "$(dirname "$0")/.."            # project root (this script lives in logs/)
export PYTHONUNBUFFERED=1

PY="python3"
[ -x "../.venv/bin/python" ] && PY="../.venv/bin/python"
mkdir -p run_meta

echo "=================================================================="
echo " GreenVLM v4 FINAL RUN — start $(date)"
echo "=================================================================="

if systemctl show ollama --property=Environment 2>/dev/null | grep -q "OLLAMA_NUM_PARALLEL=1"; then
  echo "[ok] OLLAMA_NUM_PARALLEL=1"
else
  echo "[WARN] OLLAMA_NUM_PARALLEL is not confirmed =1 — energy split may be corrupted."
fi

echo "[*] Unloading resident Ollama models ..."
for m in $(ollama ps 2>/dev/null | awk 'NR>1{print $1}'); do ollama stop "$m"; done
sleep 10

# Environment snapshot (for the paper's reproducibility section)
{
  date; nvidia-smi; nvidia-smi -q -d POWER,CLOCK
  ollama --version; ollama list
  "$PY" -m pip freeze | grep -iE "torch|transformers|bitsandbytes|pynvml|accelerate|pycocoevalcap"
} > run_meta/v4_env_info.txt 2>&1
echo "[ok] environment snapshot -> run_meta/v4_env_info.txt"

# Idle baseline BEFORE the run (60 s, GPU idle)
timeout 60 nvidia-smi --query-gpu=timestamp,power.draw,power.draw.instant,temperature.gpu \
  --format=csv -lms 100 > run_meta/v4_idle_before.csv
echo "[ok] idle baseline (before) -> run_meta/v4_idle_before.csv"

echo ""
echo "################## PHASE 1/2: CAPPED (num_predict=512) ##################"
DATA_DIR=data/full_samples_v4 OUT_ROOT=results/v4/capped   MAX_TOKENS=512 bash src/run_full_benchmark.sh

echo ""
echo "################## PHASE 2/2: UNCAPPED (num_predict=-1) #################"
DATA_DIR=data/full_samples_v4 OUT_ROOT=results/v4/uncapped MAX_TOKENS=-1  bash src/run_full_benchmark.sh

# Idle baseline AFTER the run
for m in $(ollama ps 2>/dev/null | awk 'NR>1{print $1}'); do ollama stop "$m"; done
sleep 30
timeout 60 nvidia-smi --query-gpu=timestamp,power.draw,power.draw.instant,temperature.gpu \
  --format=csv -lms 100 > run_meta/v4_idle_after.csv
echo "[ok] idle baseline (after) -> run_meta/v4_idle_after.csv"

echo ""
echo "################## OFFICIAL SCORING ##################"
"$PY" src/score_v4.py --results-dir results/v4

echo ""
echo "=================================================================="
echo " GreenVLM v4 FINAL RUN — complete $(date)"
echo "=================================================================="
