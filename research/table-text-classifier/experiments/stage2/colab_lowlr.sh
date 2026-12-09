#!/bin/bash
# big1_lowlr on Colab (2026-12-08): one fresh full fine-tuning on big1's part-0 rows (the same 162,500 rows, dev rows
# and colab_train.py as big1_plain part 0), with the encoder's learning rate halved (1e-5 -> 5e-6) and one schedule.
# It asks one question: was big1's rising dev loss from the learning rate? Compared with big1 part 0, only that differs.
# Run it in the FOREGROUND of a cell, so the cell keeps printing (L43b: background processes do not count as activity):
#   !bash /content/drive/MyDrive/dclab_stage2b/big1_lowlr/colab_lowlr.sh probe    # 50 steps: speed, memory, hours
#   !bash /content/drive/MyDrive/dclab_stage2b/big1_lowlr/colab_lowlr.sh          # the run
# 2026-12-08 03:40 (the owner: "Yes, L4 now"; no G4 or A100 was free): the L4 (24 GB, bf16) is allowed for this run
# only. Gradient checkpointing is on so batch 16 fits; it recomputes activations and does not change the training's
# math (same batch, rows, learning rates, schedule and seed as planned). The T4 stays refused (no bf16).
# 2026-12-08 10:50 (the owner: "Rerun on G4 only"): the L4 run was lost at 52 % with nothing on Drive (L46). This
# rerun is G4 only (then, 11:05, "A100 is fine too"; 11:15, no G4 or A100 free, the owner chose Colab again: the L4 too), and a saver copies the trainer's best checkpoint to Drive (out/best_ckpt) after every check that
# improves it, and the log every minute, so a lost runtime keeps what it made. Checkpointing stays on (same bundle,
# same math as the lost run); it only costs speed.
set -uo pipefail
D=/content/drive/MyDrive/dclab_stage2b/big1_lowlr    # the bundle on Drive (read) and its results (out/, written)
B=/content/big1_lowlr                                # the bundle on the fast local disk
LOG=/content/big1_lowlr.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qE "G4|RTX PRO 6000|A100|L4" || { echo "REFUSED: not a G4, A100 or L4" | tee -a "$LOG"; exit 1; }
[ -d "$B" ] || cp -r "$D" "$B"
if [ "${1:-}" = probe ]; then ( cd "$B" && python colab_train.py "$B" probe --method full --steps 50 ) 2>&1 | tee -a "$LOG"; cp "$B/out/probe_full/probe.json" "$D/probe.json" 2>/dev/null; exit 0; fi
rm -rf "$B/out"
o="$B/out/full_lowlr"
mkdir -p "$D/out"
saver() {                       # the best checkpoint to Drive once it has stopped changing for 60 s; the log each minute
  local last=""
  while sleep 60; do
    cp "$LOG" "$D/" 2>/dev/null
    [ -d "$o/best" ] || continue
    local m; m=$(find "$o/best" -type f -printf '%T@\n' | sort -n | tail -1)
    [ -n "$m" ] && [ "$m" != "$last" ] || continue
    [ $(( $(date +%s) - ${m%.*} )) -ge 60 ] || continue
    rm -rf "$D/out/best_tmp" && cp -r "$o/best" "$D/out/best_tmp" && rm -rf "$D/out/best_ckpt" \
      && mv "$D/out/best_tmp" "$D/out/best_ckpt" && last="$m" \
      && echo "=== SAVED best checkpoint to Drive $(date -u +%FT%TZ)" | tee -a "$LOG"
  done
}
saver & SAVER=$!
echo "=== START $(date -u +%FT%TZ)" | tee -a "$LOG"
( cd "$B" && python colab_train.py "$B" train --method full --out full_lowlr ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
kill $SAVER 2>/dev/null
bad=$(find "$o" -name failed_batches.jsonl -size +0 2>/dev/null | head -1)
if [ "$rc" -ne 0 ] || [ -n "$bad" ] || [ ! -f "$o/whole_final/model.safetensors" ]; then
  echo "=== FAILED rc=$rc skipped_batches=${bad:-none} $(date -u +%FT%TZ)" | tee -a "$LOG"; cp "$LOG" "$D/"; exit 1
fi
cp -r "$o/whole_final" "$o/run.json" "$D/out/"
[ -d "$o/whole_best" ] && cp -r "$o/whole_best" "$D/out/"
( cd "$D/out" && sha256sum whole_*/model.safetensors > SHA256SUMS && date -u +%FT%TZ > DONE )
cp "$LOG" "$D/"
echo "=== DONE $(date -u +%FT%TZ): on Drive in dclab_stage2b/big1_lowlr/out; now run runtime.unassign()" | tee -a "$LOG"
