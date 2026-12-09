#!/bin/bash
# D3 rule (EXPERIMENTS.md, 2026-12-09 13:55): after the D1 average's tuned run (one GPU job at a time on the Mac), every
# saved copy of D3a and D3b is probed on the 23 dev tables (S1's probe) and the best is chosen (d_score.py pick).
# Tuned on the 55 only if its dev score >= D1's 0.7516 + 0.005 (decided by hand after reading the picks).
cd "$(dirname "$0")/../../../.."
S=research/table-text-classifier/experiments/stage2; PY=training_records/training_bundle/round1/.venv-train/bin/python
X=training_records/training_bundle/round1/runs/table_text/stage2/exp; LOG=$X/vast/d/queue.log
say() { echo "=== $* $(date '+%F %T')" >> "$LOG"; }
until grep -q "AVGWIN DONE" "$LOG"; do sleep 60; done
for r in D3a D3b; do say "$r pick START"; $PY $S/d_score.py pick $r >> "$LOG" 2>&1 || say "$r pick FAILED"; say "$r pick END"; done
say "D3 PICKS DONE"
