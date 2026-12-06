#!/bin/bash
# big1 round, the Mac's queue after H0 (replaces run_big1.sh part a after H0, 2026-12-06 17:51): the Mac yardstick,
# the three episode tests, then the noise seed and the other sizes. Small tests and scoring only (Colab: big1 only).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
S=research/table-text-classifier/experiments/stage2
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
LOG=$B/runs/table_text/stage2/exp/sprint.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 DCLAB_NO_LIVE_MODELS=1
while ps -eo command | grep -E "[r]un_exp\.sh" >/dev/null; do sleep 30; done
echo "BIG1 START $(date '+%F %T') part b" >> "$LOG"
$PY $S/exp.py pick-tune >> "$LOG" 2>&1
$S/run_exp.sh selection S_y5k S_H1 S_H2 S_P2 S_y5k_s43 B1e10@k10 B1e15
$PY $S/exp.py register >> "$LOG" 2>&1
echo "BIG1 END $(date '+%F %T') part b" >> "$LOG"
