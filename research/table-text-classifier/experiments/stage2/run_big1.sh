#!/bin/bash
# big1 round (plan of 2026-12-06 evening), the Mac's part: small tests and scoring only (the owner's rule: Colab is
# only for the big training). Replaces run_sprint2/3/4.sh and run_big0.sh's queue (stopped 2026-12-06 17:38; BC2 stopped
# at 35 of 55 tables, -0.005 on its first 17). M_H1..M_P2 are added by run_big1b.sh once their sets exist.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
S=research/table-text-classifier/experiments/stage2
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
LOG=$B/runs/table_text/stage2/exp/sprint.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 DCLAB_NO_LIVE_MODELS=1
echo "BIG1 START $(date '+%F %T') part a: H0, then the Mac yardstick" >> "$LOG"
$S/run_exp.sh selection H0
$PY $S/exp.py pick-tune >> "$LOG" 2>&1
$S/run_exp.sh selection S_y5k B1e10@k10 S_y5k_s43 B1e15
echo "BIG1 END $(date '+%F %T') part a" >> "$LOG"
