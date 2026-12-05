#!/bin/bash
# The sprint's GPU chain, Day 1 (plan of 2026-12-06). It starts after tonight's queue (resume.sh --queue) has ended:
# one training at a time. Every step skips what it has already finished, so a stop loses at most one table and the
# same command carries on. Start it with caffeinate so the Mac stays awake:
#   nohup caffeinate -i research/table-text-classifier/experiments/stage2/run_sprint.sh > /dev/null 2>&1 &
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
S=research/table-text-classifier/experiments/stage2
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
X=$B/runs/table_text/stage2/exp
LOG=$X/sprint.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 DCLAB_NO_LIVE_MODELS=1
busy() { ps -eo command | grep -E "[r]esume\.sh|[r]un_tonight\.sh|[r]un_exp\.sh|[d]eberta_ft\.py|[z]eroshot_kev|[z]eroshot_anyjev|[c]ards\.py draft" >/dev/null; }
while busy; do sleep 60; done
echo "SPRINT START $(date '+%F %T') day 1" >> "$LOG"
# 1. F0: full fine-tuning smoke test (memory, speed, bugs) before any paid GPU
if [ ! -f "$X/F0/rows1600_b8/f0.json" ]; then
  echo "START $(date '+%F %T') F0" >> "$LOG"
  $PY $S/exp.py f0 1600 8 >> "$LOG" 2>&1 || echo "FAILED $(date '+%F %T') F0" >> "$LOG"
fi
# 2. the Phase B winners together; 3. the best tuning so far at the other sizes
$S/run_exp.sh selection BC1 BC2 B1e6@k10 B1e6@k100 B1e6@k200
echo "SPRINT END $(date '+%F %T') day 1" >> "$LOG"
