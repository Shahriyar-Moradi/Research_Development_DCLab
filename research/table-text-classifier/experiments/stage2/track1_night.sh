#!/bin/bash
# Track 1, night of 2026-12-08 (plan approved that day; rules in EXPERIMENTS.md "Track 1 ... fixed 17:20"):
# after S1 (one GPU job at a time), step B on the 23 dev tables, the copy choice, step C on dev, the setting choice,
# C's winner (if any) on the 55 selection tables, then step E. Each step's choice is made by track1.py's coded rule.
cd "$(dirname "$0")/../../../.." || exit 1
PY=training_records/training_bundle/round1/.venv-train/bin/python
S=research/table-text-classifier/experiments/stage2
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
while pgrep -f "s1_queue.sh|s1_probe.py|run_exp.sh" > /dev/null; do sleep 60; done
echo "B start $(date '+%F %T')"
bash $S/run_exp.sh dev BC3 big1_p2final big1_best lr3_L1 lr3_L1f
$PY $S/track1.py pick-copy 2>&1 | grep -v -i warn
echo "C start $(date '+%F %T')"
bash $S/run_exp.sh dev C_e10_lr1 C_e20_lr1 C_e5_lr3
go=$($PY $S/track1.py pick-tune 2>&1 | grep -v -i warn | tee /dev/stderr | tail -1)
if [ "$go" != "NONE" ]; then
  bash $S/run_exp.sh selection "$go"
  copy=$($PY -c "import json;print(json.load(open('training_records/training_bundle/round1/runs/table_text/stage2/exp/track1_choice.json'))['copy'])")
  $PY $S/exp.py compare "$copy" "$go" roc_auc 0.01 2>&1 | grep -v -i warn
fi
$PY $S/track1.py blend 2>&1 | grep -v -i warn
echo "TRACK1 NIGHT DONE $(date '+%F %T')"
