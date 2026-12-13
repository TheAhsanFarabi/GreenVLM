#!/bin/bash
# =============================================================================
# GreenVLM v4 — FINAL RUN (do not edit while running).
# Runs capped then uncapped for all 8 models, then official scoring.
# Start it yourself with:
#   nohup systemd-inhibit --what=sleep:idle bash logs/final_run.sh > logs/final_run.log 2>&1 &
# Watch it live with:
#   tail -f logs/final_run.log
# Resumable: re-running the same command skips finished work and retries 'error' records.
# =============================================================================
set -u
cd "$(dirname "$0")/.."            # project root (this script lives in logs/)
export PYTHONUNBUFFERED=1

PY="python3"
[ -x "../.venv/bin/python" ] && PY="../.venv/bin/python"

echo "=================================================================="
echo " GreenVLM v4 FINAL RUN — start $(date)"
echo "=================================================================="

# Sanity: Ollama must serve one request at a time (no cross-request KV-cache reuse).
if systemctl show ollama --property=Environment 2>/dev/null | grep -q "OLLAMA_NUM_PARALLEL=1"; then
  echo "[ok] OLLAMA_NUM_PARALLEL=1"
else
  echo "[WARN] OLLAMA_NUM_PARALLEL is not confirmed =1 — energy split may be corrupted."
fi

# Free any resident Ollama models before starting.
echo "[*] Unloading resident Ollama models ..."
for m in $(ollama ps 2>/dev/null | awk 'NR>1{print $1}'); do ollama stop "$m"; done

echo ""
echo "################## PHASE 1/2: CAPPED (num_predict=512) ##################"
DATA_DIR=data/full_samples_v4 OUT_ROOT=results/v4/capped   MAX_TOKENS=512 bash src/run_full_benchmark.sh

echo ""
echo "################## PHASE 2/2: UNCAPPED (num_predict=-1) #################"
DATA_DIR=data/full_samples_v4 OUT_ROOT=results/v4/uncapped MAX_TOKENS=-1  bash src/run_full_benchmark.sh

echo ""
echo "################## OFFICIAL SCORING ##################"
"$PY" src/score_v4.py --results-dir results/v4

echo ""
echo "=================================================================="
echo " GreenVLM v4 FINAL RUN — complete $(date)"
echo "=================================================================="
