#!/bin/bash
# The sprint's GPU chain, Day 2 (plan of 2026-12-06): small retrains on 5,000 rows, one change each against the
# yardstick, each then tuned on the 55 selection tables at k = 50. Starts after run_sprint.sh (Day 1) has ended.
# The tuning they use is chosen by exp.py pick-tune, a rule fixed before Day 1's scores. Resumable: every step skips
# what is finished.
#   nohup caffeinate -i research/table-text-classifier/experiments/stage2/run_sprint2.sh > /dev/null 2>&1 &
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
S=research/table-text-classifier/experiments/stage2
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
LOG=$B/runs/table_text/stage2/exp/sprint.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 DCLAB_NO_LIVE_MODELS=1
busy() { ps -eo command | grep -E "[r]un_sprint\.sh|[r]esume\.sh|[r]un_tonight\.sh|[r]un_exp\.sh|[d]eberta_ft\.py|[z]eroshot_kev|[z]eroshot_anyjev|[c]ards\.py draft" >/dev/null; }
while busy; do sleep 60; done
echo "SPRINT START $(date '+%F %T') day 2" >> "$LOG"
$PY $S/exp.py pick-tune >> "$LOG" 2>&1
# most telling first: the yardstick, the card (Experiment X, X2; added 2026-12-06 10:25 at the owner's request), full fine-tuning, more tables, decile numbers, numeracy rows (C8, added 10:50), the training noise, breadth vs depth, clean data, the rest
$S/run_exp.sh selection S_y5k S_X2 S_more S_d10 S_num S_X0 S_y5k_s43 S_w25x200 S_w200x25 S_clean S_xonly S_w50x100 S_w100x50 S_balanced S_lr2 S_b32 S_y5k_d1 S_dora
$PY $S/exp.py register >> "$LOG" 2>&1
echo "SPRINT END $(date '+%F %T') day 2" >> "$LOG"
