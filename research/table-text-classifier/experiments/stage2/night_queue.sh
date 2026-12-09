#!/bin/bash
# The night of 2026-12-09 (after Colab lost Drive at 04:27: its re-mount needs the owner's click). One GPU job at a time:
#   1. the rest of S2's training vectors on the Mac  (batch 1: 7x faster than 32 on MPS, same vectors) (s2_embed.py skips the 455 tables Colab finished; same check passed:
#      Colab T4 and Mac agree to cosine 0.99999994 on the same table);
#   2. S2's heads on the Mac's CPU (in the background, beside the GPU), then S2's choice on dev and its one judgement;
#   3. D's scoring queue (d_queue.sh), which resumes the copy choice where it stopped.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
B=training_records/training_bundle/round1; PY=$B/.venv-train/bin/python; S=research/table-text-classifier/experiments/stage2
X=$B/runs/table_text/stage2/exp; LOG=$X/s2/night.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
say() { echo "=== $* $(date '+%F %T')" | tee -a "$LOG"; }
say "S2 vectors (Mac) START"
$PY $S/s2_embed.py $X/colab/S2 $X/s2/vectors --batch 1 --device mps 2>&1 | grep -v "^\[transformers\]" >> "$LOG"
[ -f $X/s2/vectors/DONE ] || { say "S2 vectors FAILED"; }
say "S2 vectors END"
if [ -f $X/s2/vectors/DONE ]; then
  ( say "S2 heads (CPU) START"; CUDA_VISIBLE_DEVICES= $PY $S/s2_train.py $X/colab/S2 $X/s2/vectors $X/s2/heads >> "$LOG" 2>&1
    say "S2 heads END"; $PY $S/s2_head.py choose >> "$LOG" 2>&1 && $PY $S/s2_head.py judge >> "$LOG" 2>&1; say "S2 judged" ) &
fi
bash $S/d_queue.sh
wait
say "NIGHT DONE"
