#!/bin/bash
# D's scoring on the Mac (2026-12-09; rule in EXPERIMENTS.md "D"), one GPU job at a time, in order: for each run as soon
# as it is home and verified, the copy chosen on dev; then each chosen copy tuned and scored on the 55 selection tables;
# then each chosen copy's frozen vectors (S1) on the selection tables; then the report. Log: exp/vast/d/queue.log.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
B=training_records/training_bundle/round1; PY=$B/.venv-train/bin/python; S=research/table-text-classifier/experiments/stage2
O=$B/runs/table_text/stage2/exp/vast/d; LOG=$O/queue.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
say() { echo "=== $* $(date '+%F %T')" | tee -a "$LOG"; }
for r in D1 D2; do
  until [ -f "$O/out/$r/DONE" ]; do grep -q "=== $r FAILED" "$O/d.log" 2>/dev/null && { say "$r FAILED on the machine"; break; }; sleep 60; done
  [ -f "$O/out/$r/DONE" ] || continue
  ok=0                                                           # DONE can arrive before the big files (rsync's order): retry
  for i in $(seq 1 20); do sleep 120; $PY $S/d_score.py verify $r >> "$LOG" 2>&1 && { ok=1; break; }; done
  [ $ok = 1 ] || { say "$r verify FAILED for 40 min"; continue; }
  say "$r pick START"; $PY $S/d_score.py pick $r 2>&1 | grep -v "^\[transformers\]" >> "$LOG"; say "$r pick END"
done
for r in D1 D2; do
  [ -f $S/recipes/${r}_pick.json ] || continue
  say "$r tuned START"; bash $S/run_exp.sh selection ${r}_pick; say "$r tuned END"
done
for r in D1 D2; do
  f=$O/${r}_pick.json; [ -f "$f" ] || continue
  enc="$r@$($PY -c "import json;print(json.load(open('$f'))['chosen'])")"
  say "$enc vectors START"; ( $PY $S/s1_probe.py embed "$enc" && $PY $S/s1_probe.py heads "$enc" ) 2>&1 | grep -v "^\[transformers\]" | tail -3 >> "$LOG"; say "$enc vectors END"
done
$PY $S/d_score.py report >> "$LOG" 2>&1
say "ALL DONE"
