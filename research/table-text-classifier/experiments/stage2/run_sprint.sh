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
busy() { ps -eo command | grep -E "[r]esume\.sh|[r]un_tonight\.sh|[r]un_exp\.sh|[d]eberta_ft\.py|[z]eroshot_kev|[z]eroshot_anyjev|[c]ards\.py draft|[e]xp\.py f0" >/dev/null; }
while busy; do sleep 60; done
echo "SPRINT START $(date '+%F %T') day 1" >> "$LOG"
# 1. F0 ran from this chain's first start (10:34); restarted at 10:55 the chain waits for it (busy) and does not rerun it
# 2. the Phase B winners together; 3. the best tuning so far at the other sizes
$S/run_exp.sh selection BC3 BC1 BC2 B1e15 B1e10@k10   # B1e10 replaced B1e6 at 03:55 (it won); BC3 added 10:35; @k100 and @k200 moved to run_sprint3.sh at 10:55 (Colab ends 2026-12-08: Day 2 first)
echo "SPRINT END $(date '+%F %T') day 1" >> "$LOG"
