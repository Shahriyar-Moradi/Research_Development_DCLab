#!/bin/bash
# Checkpoint averaging rule (EXPERIMENTS.md, 2026-12-09): avg_win passed dev (0.7541 >= 0.7486), so it is tuned on the
# 55 selection tables after the GLiDE queue (one GPU job at a time on the Mac), then compared with D1_pick.
cd "$(dirname "$0")/../../../.."
S=research/table-text-classifier/experiments/stage2; PY=training_records/training_bundle/round1/.venv-train/bin/python
X=training_records/training_bundle/round1/runs/table_text/stage2/exp; LOG=$X/vast/d/queue.log
say() { echo "=== $* $(date '+%F %T')" >> "$LOG"; }
until grep -q "GLIDE QUEUE DONE" $X/glide/queue.log 2>/dev/null; do sleep 60; done
say "D1_avgwin tuned START"; bash $S/run_exp.sh selection D1_avgwin; say "D1_avgwin tuned END"
$PY -c "import sys; sys.path.insert(0,'$S'); import track1; track1.compare('selection','D1_pick','D1_avgwin')" >> "$LOG" 2>&1
say "AVGWIN DONE"
