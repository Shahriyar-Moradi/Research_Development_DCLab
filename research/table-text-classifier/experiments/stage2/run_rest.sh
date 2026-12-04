#!/bin/bash
# The rest of stage 2's chain after the baselines: wait for them, then GLiNER at each k and score (once).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
S=research/table-text-classifier/experiments/stage2
LOG=$B/runs/table_text/stage2/chain.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
until grep -aq "^BASELINES DONE\|^FAILED .* baselines" "$LOG"; do sleep 30; done
grep -aq "^BASELINES DONE" "$LOG" || exit 1
step() { echo "STEP $(date '+%F %T') $*" >> "$LOG"; "$@" >> "$LOG" 2>&1 || { echo "FAILED $(date '+%F %T') $*" >> "$LOG"; exit 1; }; }
step $PY $S/stage2.py evaluate gliner 50
step $PY $S/stage2.py evaluate gliner 200
step $PY $S/stage2.py evaluate gliner 1000
step $PY $S/stage2.py score
echo "DONE $(date '+%F %T')" >> "$LOG"
