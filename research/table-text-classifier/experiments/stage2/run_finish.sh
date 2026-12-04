#!/bin/bash
# Stage 2's end after the owner's change of 2026-12-04 20:00 (GATE amended_2): finish the GLiNER arms at k = 200, skip
# k = 1,000, then score once. It replaces run_gliner.sh, whose shell was stopped while its last table kept running;
# `wait_pid` is that table's process, finished before this one starts so two never tune at once.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
S=research/table-text-classifier/experiments/stage2
LOG=$B/runs/table_text/stage2/chain.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 TTC_TABLES_PER_PROCESS=1
fail() { echo "FAILED $(date '+%F %T') $*" >> "$LOG"; exit 1; }
wait_pid=${1:-}
if [ -n "$wait_pid" ]; then
  while kill -0 "$wait_pid" 2>/dev/null; do sleep 15; done
fi
echo "STEP $(date '+%F %T') run_finish.sh: evaluate gliner 200, then score (k = 1,000 GLiNER skipped, GATE amended_2)" >> "$LOG"
while :; do
  out=$(mktemp)
  $PY $S/stage2.py evaluate gliner 200 > "$out" 2>&1 || { cat "$out" >> "$LOG"; rm -f "$out"; fail "evaluate gliner 200"; }
  cat "$out" >> "$LOG"
  grep -aq "^PARTIAL" "$out" || { rm -f "$out"; break; }
  rm -f "$out"
done
echo "STEP $(date '+%F %T') score" >> "$LOG"
$PY $S/stage2.py score >> "$LOG" 2>&1 || fail "score"
echo "DONE $(date '+%F %T')" >> "$LOG"
