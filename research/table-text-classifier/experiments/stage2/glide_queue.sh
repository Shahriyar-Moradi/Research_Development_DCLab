#!/bin/bash
# After after_d.sh (2026-12-09): R4 then G1 zero-shot on dev, one GPU job at a time. Log: exp/glide/queue.log
cd "$(dirname "$0")/../../../.."
X=training_records/training_bundle/round1/runs/table_text/stage2/exp; LOG=$X/glide/queue.log; mkdir -p $X/glide
PY=training_records/training_bundle/round1/.venv-train/bin/python; S=research/table-text-classifier/experiments/stage2
until grep -q "AFTER-D DONE" $X/vast/d/queue.log 2>/dev/null; do sleep 60; done
say() { echo "=== $* $(date '+%F %T')" >> "$LOG"; }
for job in "reader 0.4B" "run G1 0.4B" "run G1 2B"; do
  say "$job START"; $PY $S/glide_probe.py $job --role dev --device mps >> "$LOG" 2>&1 || say "$job FAILED"; say "$job END"
done
$PY -c "
import sys; sys.path.insert(0, '$S'); import track1 as T
for r in ('G1_glide0.4B', 'G1_glide2B', 'random_forest@k50', 'logistic@k50'):
    print('DEV', r, round(T.mean_auc(r, 'dev')[0], 4))" >> "$LOG" 2>&1
say "GLIDE QUEUE DONE"
