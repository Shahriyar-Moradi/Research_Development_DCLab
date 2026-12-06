#!/bin/bash
# The sprint's GPU chain, Day 3 part 1: the pre-training tests built after Day 1 (C6 so far), after run_sprint2.sh has
# ended. Day 3's combine and 20,000-row check go in a later chain, once Day 2's scores say what to combine.
#   nohup caffeinate -i research/table-text-classifier/experiments/stage2/run_sprint3.sh > /dev/null 2>&1 &
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
S=research/table-text-classifier/experiments/stage2
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
LOG=$B/runs/table_text/stage2/exp/sprint.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 DCLAB_NO_LIVE_MODELS=1
busy() { ps -eo command | grep -E "[r]un_sprint\.sh|[r]un_sprint2\.sh|[r]esume\.sh|[r]un_tonight\.sh|[r]un_exp\.sh|[d]eberta_ft\.py|[z]eroshot_kev|[z]eroshot_anyjev|[c]ards\.py draft" >/dev/null; }
while busy; do sleep 60; done
echo "SPRINT START $(date '+%F %T') day 3 part 1" >> "$LOG"
$PY $S/exp.py pick-tune >> "$LOG" 2>&1
$S/run_exp.sh selection B1e10@k100 B1e10@k200 S_shuf   # the two sizes moved here from Day 1 at 10:55 (Colab ends 2026-12-08)
$PY $S/exp.py register >> "$LOG" 2>&1
echo "SPRINT END $(date '+%F %T') day 3 part 1" >> "$LOG"
