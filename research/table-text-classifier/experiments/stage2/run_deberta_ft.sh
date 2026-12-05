#!/bin/bash
# Experiment Z-FT: DeBERTa fine-tuned on every selection table's 50 rows, one table a process (as Phase B).
# Waits until Phase B (run_exp.sh) has ended: one GPU training at a time. Finished tables are skipped, so a stop
# loses at most one table and the same command carries on.
R=$(cd "$(dirname "$0")/../../../.." && pwd)
S=$R/research/table-text-classifier/experiments/stage2
PY=$R/training_records/training_bundle/round1/.venv-train/bin/python
LOG=$R/training_records/training_bundle/round1/runs/table_text/stage2/exp/runs.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 ZS_DEVICE=mps
while pgrep -f "run_exp.sh" >/dev/null; do sleep 60; done
n=$($PY $S/exp.py count selection)
n=$(( n < ${ZFT_TABLES:-15} ? n : ${ZFT_TABLES:-15} ))   # the owner (2026-12-06): the first 15 tables only, to free the GPU for the sprint
echo "START $(date '+%F %T') Z-FT deberta selection ($n tables)" >> "$LOG"
for i in $(seq 0 $((n - 1))); do
  $PY $S/deberta_ft.py tune "$i" >> "$LOG" 2>&1 || echo "FAILED $(date '+%F %T') Z-FT deberta $i" >> "$LOG"
done
echo "END $(date '+%F %T') Z-FT deberta" >> "$LOG"
