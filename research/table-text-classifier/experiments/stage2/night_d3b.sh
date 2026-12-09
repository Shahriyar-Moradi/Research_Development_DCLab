#!/bin/bash
# Tonight's Mac queue (EXPERIMENTS.md, 2026-12-09 18:05): after the 1B gate, D3b tuned on the 55, its frozen vectors on
# the 55, then S4 on its reader (dev, then the 55). One GPU job at a time.
cd "$(dirname "$0")/../../../.."
S=research/table-text-classifier/experiments/stage2; PY=training_records/training_bundle/round1/.venv-train/bin/python
X=training_records/training_bundle/round1/runs/table_text/stage2/exp; LOG=$X/vast/d/queue.log
say() { echo "=== $* $(date '+%F %T')" >> "$LOG"; }
until grep -q "dec1b selection END" "$LOG"; do sleep 60; done
CH=$($PY -c "import json; print(json.load(open('$X/vast/d/D3b_pick.json'))['chosen'])")
say "D3b tuned START ($CH)"; bash $S/run_exp.sh selection D3b_pick; say "D3b tuned END"
$PY -c "import sys; sys.path.insert(0,'$S'); import track1; [track1.compare('selection', r, 'D3b_pick') for r in ('D1_pick','BC3')]" >> "$LOG" 2>&1
say "D3b frozen START"
$PY $S/s1_probe.py embed "D3b@$CH" >> "$LOG" 2>&1 && $PY $S/s1_probe.py heads "D3b@$CH" >> "$LOG" 2>&1 || say "D3b frozen FAILED"
$PY - "$CH" >> "$LOG" 2>&1 <<'PYEOF'
import json, sys
sys.path.insert(0, "research/table-text-classifier/experiments/stage2")
import track1, s1_probe as S1, exp as E
d1 = json.loads((E.EXP / "vast" / "d" / "D1_pick.json").read_text())["chosen"]
track1.compare("selection", S1.rid(f"D1@{d1}", "mean", "logreg"), S1.rid(f"D3b@{sys.argv[1]}", "mean", "logreg"))
PYEOF
say "D3b frozen END"
say "S4 D3b START"
$PY $S/s4_numbers.py run "D3b@$CH" pca16 --role dev >> "$LOG" 2>&1 && $PY $S/s4_numbers.py run "D3b@$CH" pca16 >> "$LOG" 2>&1 || say "S4 D3b FAILED"
$PY - "$CH" >> "$LOG" 2>&1 <<'PYEOF'
import json, sys
sys.path.insert(0, "research/table-text-classifier/experiments/stage2")
import track1, exp as E
d1 = json.loads((E.EXP / "vast" / "d" / "D1_pick.json").read_text())["chosen"]
new = f"S4_D3b-{sys.argv[1]}_pca16"
for role in ("dev", "selection"):
    s = E.scores(new, role)["roc_auc"].mean(); print(f"S4 D3b {role}: {s:.4f}", flush=True)
for ref in (f"S4_D1-{d1}_pca16", "random_forest@k50"):
    track1.compare("selection", ref, new)
PYEOF
say "S4 D3b END"
say "NIGHT D3B DONE"
