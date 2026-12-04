#!/bin/bash
# Stage 2's GLiNER evaluations and the single score, one test table per process (2026-12-04): in one long process
# every new model left memory behind and tuning slowed from 20-37 s a table to 900-3,400 s, with 27 GB of swap.
# Each command resumes from the saved prediction files; score runs once, after every k is complete.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
S=research/table-text-classifier/experiments/stage2
LOG=$B/runs/table_text/stage2/chain.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 TTC_TABLES_PER_PROCESS=1
fail() { echo "FAILED $(date '+%F %T') $*" >> "$LOG"; exit 1; }
for k in 50 200 1000; do
  echo "STEP $(date '+%F %T') evaluate gliner $k (one table a process)" >> "$LOG"
  while :; do
    out=$(mktemp)
    $PY $S/stage2.py evaluate gliner $k > "$out" 2>&1 || { cat "$out" >> "$LOG"; rm -f "$out"; fail "evaluate gliner $k"; }
    cat "$out" >> "$LOG"
    grep -aq "^PARTIAL" "$out" || { rm -f "$out"; break; }
    rm -f "$out"
  done
done
echo "STEP $(date '+%F %T') score" >> "$LOG"
$PY $S/stage2.py score >> "$LOG" 2>&1 || fail "score"
echo "DONE $(date '+%F %T')" >> "$LOG"
