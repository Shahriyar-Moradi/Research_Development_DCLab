#!/bin/bash
# Rule "1B" (EXPERIMENTS.md, 2026-12-09 11:15): after D's queue, one GPU job at a time on the Mac:
#   the 1B reader's dev probe, then the two D1 averages' dev probes; the scores go to exp/vast/d/after_d.json.
cd "$(dirname "$0")/../../../.."
S=research/table-text-classifier/experiments/stage2; PY=training_records/training_bundle/round1/.venv-train/bin/python
X=training_records/training_bundle/round1/runs/table_text/stage2/exp; LOG=$X/vast/d/queue.log
say() { echo "=== $* $(date '+%F %T')" >> "$LOG"; }
until grep -q "ALL DONE" "$LOG"; do sleep 60; done
until grep -q "avg_win: written" $X/vast/d/avg.log 2>/dev/null; do sleep 60; done
for enc in dec1b 'D1~avg_all' 'D1~avg_win'; do
  say "$enc dev probe START"
  $PY - "$enc" >> "$LOG" 2>&1 <<'PYEOF'
import json, sys
sys.path.insert(0, "research/table-text-classifier/experiments/stage2")
import d_score as D, exp as E
enc = sys.argv[1]
r = D.dev_auc(enc)
f = E.EXP / "vast" / "d" / "after_d.json"
d = json.loads(f.read_text()) if f.exists() else {}
d[enc] = r; f.write_text(json.dumps(d, indent=1))
print(f"DEV {enc}: mean {r['mean']:.4f} both {r['both']:.4f} score {r['score']:.4f}", flush=True)
PYEOF
  say "$enc dev probe END"
done
say "AFTER-D DONE"
