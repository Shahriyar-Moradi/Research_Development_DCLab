#!/bin/bash
# TTC-005: every step of stage 2 in one chain (2026-12-04). Each step skips what it already wrote, so a rerun resumes.
#   nohup caffeinate -i research/table-text-classifier/experiments/stage2/run_all.sh &
set -euo pipefail
cd "$(dirname "$0")/../../../.."
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
TP=$B/.venv-tabicl/bin/python
S=research/table-text-classifier/experiments/stage2
LOG=$B/runs/table_text/stage2/chain.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
step() { echo "STEP $(date '+%F %T') $*" >> "$LOG"; "$@" >> "$LOG" 2>&1 || { echo "FAILED $(date '+%F %T') $*" >> "$LOG"; exit 1; }; }
step $PY $S/stage2.py train
step $PY $S/stage2.py check
step $PY $S/stage2.py evaluate trees
step $TP $S/tabicl_arm.py
step $PY $S/stage2.py evaluate gliner 50
step $PY $S/stage2.py evaluate gliner 200
step $PY $S/stage2.py evaluate gliner 1000
step $PY $S/stage2.py score
echo "DONE $(date '+%F %T')" >> "$LOG"
