#!/bin/bash
# Resume stage 2b after the owner's stop of 2026-12-05 21:37 (STATUS_2026-12-05.md). Every step skips what is finished.
#   resume.sh            Phase B's rest (B1e10 tables 22-54, then B2lr3), then the redraft of the 11 refused cards
#   resume.sh --queue    the same, then the zero-shot and fine-tune queue: Kev, AnyJev, DeBERTa on 50 rows (run_tonight.sh)
# One GPU job at a time. caffeinate keeps the Mac awake: on 12-05 the Mac slept once it stopped, and a table hung.
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
S=research/table-text-classifier/experiments/stage2
X=training_records/training_bundle/round1/runs/table_text/stage2/exp
LOG=$X/runs.log
QWEN=qwen4:35b-a3b-nvfp4-ctx64k                      # 64k context: ~25 GB (the default 262k held 59 GB and swapped)
echo "RESUME $(date '+%F %T') stage 2b" >> "$LOG"
caffeinate -i $S/run_exp.sh selection B1e10 B2lr3    # B6avg needs no run: it is the mean of B0, B0s43 and B0s44
echo "PHASE B ENDED $(date '+%F %T')" >> "$LOG"
mkdir -p $X/cards_refused_first_try
.venv/bin/python - "$X" <<'EOF'
import glob, json, os, shutil, sys
x = sys.argv[1]
for f in glob.glob(f"{x}/cards/*.json"):
    if not json.load(open(f))["ok"]:  # the refused first try is kept beside, never overwritten
        shutil.move(f, f"{x}/cards_refused_first_try/{os.path.basename(f)}")
        print("redraft", os.path.basename(f))
EOF
caffeinate -i .venv/bin/python $S/cards.py draft --model $QWEN --role all --yes 2>&1 | grep -av Warning >> "$LOG"
ollama stop $QWEN
echo "REDRAFT ENDED $(date '+%F %T')" >> "$LOG"
if [ "${1:-}" = "--queue" ]; then
  caffeinate -i $S/run_tonight.sh
fi
