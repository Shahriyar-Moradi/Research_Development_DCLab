#!/bin/bash
# The sprint's GPU chain, Day 3 part 2a: the 20,000-row reference (today's recipe, seeds 42 and 43), after
# run_sprint3.sh has ended. It does not depend on Day 2's scores; the winners at 20,000 rows go in a later chain.
#   nohup caffeinate -i research/table-text-classifier/experiments/stage2/run_sprint4.sh > /dev/null 2>&1 &
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
S=research/table-text-classifier/experiments/stage2
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
LOG=$B/runs/table_text/stage2/exp/sprint.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 DCLAB_NO_LIVE_MODELS=1
busy() { ps -eo command | grep -E "[r]un_sprint\.sh|[r]un_sprint2\.sh|[r]un_sprint3\.sh|[r]esume\.sh|[r]un_tonight\.sh|[r]un_exp\.sh|[d]eberta_ft\.py|[z]eroshot_kev|[z]eroshot_anyjev|[c]ards\.py draft" >/dev/null; }
while busy; do sleep 60; done
echo "SPRINT START $(date '+%F %T') day 3 part 2a" >> "$LOG"
$PY $S/exp.py pick-tune >> "$LOG" 2>&1
$S/run_exp.sh selection S_y20k S_y20k_s43
$PY $S/exp.py register >> "$LOG" 2>&1
echo "SPRINT END $(date '+%F %T') day 3 part 2a" >> "$LOG"
