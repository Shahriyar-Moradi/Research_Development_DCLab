#!/bin/bash
# Tonight's queue (2026-12-05), one GPU job at a time, each step after the one before ends:
#   1. Phase B (already running: run_exp.sh)   2. the redraft of the 11 refused cards (already queued)
#   3. Kev-0.8B zero-shot   4. AnyJev on Qwen3.5-0.8B zero-shot   5. DeBERTa fine-tuned on 50 rows (run_deberta_ft.sh)
# A step that fails is logged and the next one still runs. Every step skips the tables it has already finished.
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
S=research/table-text-classifier/experiments/stage2
X=training_records/training_bundle/round1/runs/table_text/stage2/exp
K=data/downloads/third_party_code/kev
A=$R/data/downloads/third_party_code/anyjev_0.3.0/src
LOG=$X/runs.log
while pgrep -f "run_exp.sh|cards.py draft" >/dev/null; do sleep 60; done
sleep 120; while pgrep -f "cards.py draft" >/dev/null; do sleep 60; done          # the card redraft starts after Phase B
echo "START $(date '+%F %T') Z kev08" >> "$LOG"
env -u TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD HF_HUB_OFFLINE=1 $K/.venv/bin/python $S/zeroshot_kev.py "$R/$K" $X/_work/zeroshot_inputs_selection.jsonl $X/runs >> "$LOG" 2>&1 || echo "FAILED $(date '+%F %T') Z kev08" >> "$LOG"
echo "START $(date '+%F %T') Z anyjev08" >> "$LOG"
HF_HUB_OFFLINE=1 ZS_DEVICE=mps $K/.venv/bin/python $S/zeroshot_anyjev.py "$A" $X/_work/zeroshot_inputs_selection.jsonl $X/runs >> "$LOG" 2>&1 || echo "FAILED $(date '+%F %T') Z anyjev08" >> "$LOG"
$S/run_deberta_ft.sh
echo "TONIGHT DONE $(date '+%F %T')" >> "$LOG"
