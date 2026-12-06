#!/bin/bash
# big1 on Colab (plan of 2026-12-06 evening): the parts of a full fine-tuning, one fresh process each (L36: no leak
# carried over), each starting from the previous part's whole model, each copied to Drive as soon as it ends (L43: a
# lost runtime costs at most one part). Rerun after a lost runtime: parts already on Drive are skipped and the next
# starts from the last one there. Only training runs here; tuning and scoring are on the Mac (the owner's rule).
#   bash /content/drive/MyDrive/dclab_stage2b/big1/colab_big1.sh
set -uo pipefail
D=/content/drive/MyDrive/dclab_stage2b/big1          # the bundle on Drive (read) and its results (out_parts/, written)
B=/content/big1                                     # the bundle on the fast local disk
LOG=/content/big1_train.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qE "A100|H100|G4|RTX PRO 6000" || { echo "REFUSED: not the best GPU (L43)" | tee -a "$LOG"; exit 1; }
[ -d "$B" ] || cp -r "$D" "$B"
N=$(python -c "import json;print(json.load(open('$B/manifest.json'))['parts'])")
mkdir -p "$D/out_parts"
prev=""
for i in $(seq 0 $((N-1))); do
  if [ -f "$D/out_parts/full_part$i/DONE" ]; then prev="$D/out_parts/full_part$i/whole_final"; echo "part $i: on Drive, skipped" | tee -a "$LOG"; continue; fi
  echo "=== PART $i START $(date -u +%FT%TZ) from ${prev:-the base}" | tee -a "$LOG"
  ( cd "$B" && python colab_train.py "$B" train --method full --train "train_part$i.jsonl" --out "full_part$i" ${prev:+--base "$prev"} ) >> "$LOG" 2>&1
  rc=$?
  o="$B/out/full_part$i"
  bad=$(find "$o" -name failed_batches.jsonl -size +0 2>/dev/null | head -1)
  if [ $rc -ne 0 ] || [ -n "$bad" ] || [ ! -f "$o/whole_final/model.safetensors" ]; then
    echo "=== PART $i FAILED rc=$rc skipped_batches=${bad:-none} $(date -u +%FT%TZ)" | tee -a "$LOG"; exit 1
  fi
  mkdir -p "$D/out_parts/full_part$i"
  cp -r "$o/whole_final" "$o/run.json" "$D/out_parts/full_part$i/"
  [ -d "$o/whole_best" ] && cp -r "$o/whole_best" "$D/out_parts/full_part$i/"
  ( cd "$D/out_parts/full_part$i" && sha256sum whole_final/model.safetensors > SHA256SUMS && date -u +%FT%TZ > DONE )
  cp "$LOG" "$D/out_parts/"
  rm -rf "$o/checkpoint-"* "$o/best" "$o/final"          # local disk: keep only what the next part needs
  prev="$D/out_parts/full_part$i/whole_final"
  echo "=== PART $i DONE $(date -u +%FT%TZ)" | tee -a "$LOG"
done
echo "=== ALL PARTS DONE $(date -u +%FT%TZ)" | tee -a "$LOG"; cp "$LOG" "$D/out_parts/"
