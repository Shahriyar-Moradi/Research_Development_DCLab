#!/bin/bash
# Rule "1B" (EXPERIMENTS.md, 2026-12-09 11:15): the 1B passed dev, so its frozen vectors are judged on the 55 selection
# tables (S1's probe) against base and D1's reader, after the D3 picks (one GPU job at a time on the Mac). This is the
# free gate before any 1B retraining is rented.
cd "$(dirname "$0")/../../../.."
S=research/table-text-classifier/experiments/stage2; PY=training_records/training_bundle/round1/.venv-train/bin/python
X=training_records/training_bundle/round1/runs/table_text/stage2/exp; LOG=$X/vast/d/queue.log
say() { echo "=== $* $(date '+%F %T')" >> "$LOG"; }
until grep -q "D3 PICKS DONE" "$LOG"; do sleep 60; done
# D3a's pick stopped at 16:59 on an exact logit tie (s1_probe check fixed to allow ties); it is rerun first
say "D3a pick (rerun) START"; $PY $S/d_score.py pick D3a >> "$LOG" 2>&1 || say "D3a pick FAILED"; say "D3a pick (rerun) END"
say "dec1b selection START"
$PY $S/s1_probe.py embed dec1b >> "$LOG" 2>&1 && $PY $S/s1_probe.py heads dec1b >> "$LOG" 2>&1 || say "dec1b selection FAILED"
$PY - >> "$LOG" 2>&1 <<'PYEOF'
import json, sys
sys.path.insert(0, "research/table-text-classifier/experiments/stage2")
import track1, s1_probe as S1, exp as E
d1 = json.loads((E.EXP / "vast" / "d" / "D1_pick.json").read_text())["chosen"]
for ref in ("S1_base_mean_logreg", S1.rid(f"D1@{d1}", "mean", "logreg")):
    track1.compare("selection", ref, S1.rid("dec1b", "mean", "logreg"))
PYEOF
say "dec1b selection END"
