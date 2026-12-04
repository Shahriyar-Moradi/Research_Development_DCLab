#!/bin/bash
# Stage 2b: run tuning recipes on every table of a role, one table a process (L19), after any running stage 2 step.
#   run_exp.sh ROLE RECIPE [RECIPE ...]      e.g. run_exp.sh selection B0 B0s43 B0s44
set -euo pipefail
cd "$(dirname "$0")/../../../.."
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
S=research/table-text-classifier/experiments/stage2
LOG=$B/runs/table_text/stage2/exp/runs.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
role=$1; shift
CHAIN=$B/runs/table_text/stage2/chain.log                    # one GPU job at a time: after stage 2's DONE line
until grep -aq "^DONE" "$CHAIN"; do grep -aq "^FAILED" <(tail -3 "$CHAIN") && exit 1; sleep 30; done
n=$($PY $S/exp.py count "$role")
for rid in "$@"; do
  echo "START $(date '+%F %T') $rid $role ($n tables)" >> "$LOG"
  for i in $(seq 0 $((n - 1))); do
    $PY $S/exp.py tune "$rid" "$i" "$role" >> "$LOG" 2>&1 || echo "FAILED $(date '+%F %T') $rid $i" >> "$LOG"
  done
  echo "END $(date '+%F %T') $rid" >> "$LOG"
done
