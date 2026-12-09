#!/bin/bash
# S1 (rule in EXPERIMENTS.md "S1: reader + comparer", fixed 2026-12-08 16:26): vectors of the 55 selection tables for
# three encoders on the Mac GPU, the comparers on CPU, then the report. One GPU job: refuses to start beside a scoring run.
cd "$(dirname "$0")/../../../.." || exit 1
PY=training_records/training_bundle/round1/.venv-train/bin/python
S=research/table-text-classifier/experiments/stage2
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
pgrep -f "run_exp.sh|s1_probe.py embed" > /dev/null && { echo "another GPU job is running; not started"; exit 1; }
for e in base cross g2; do
  t0=$(date +%s)
  $PY $S/s1_probe.py embed $e 2>&1 | grep -E "Error|Traceback|raise|disagree|rows for"
  echo "S1 embed $e: $(( $(date +%s) - t0 )) s ($(ls training_records/training_bundle/round1/runs/table_text/stage2/exp/s1/$e | wc -l | tr -d ' ') tables)"
  $PY $S/s1_probe.py heads $e 2>&1 | grep -E "Error|Traceback"; echo "S1 heads $e done $(date '+%T')"
done
$PY $S/s1_probe.py report 2>&1 | grep -v -i warn
echo "S1 ALL DONE $(date '+%T')"
