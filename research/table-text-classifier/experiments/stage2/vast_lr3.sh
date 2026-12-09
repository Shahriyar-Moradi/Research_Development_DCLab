#!/bin/bash
# lr3 on a rented Vast.ai machine (2026-12-08; the rule is in EXPERIMENTS.md, fixed 11:45 before any run): three full
# fine-tunings on big1_plain part 0's rows, one after the other (L1: encoder lr 5e-6 seed 42; L2: 5e-6 seed 43;
# B2: 1e-5 seed 43). Runs ON THE RENTED MACHINE, started by vast_lr3_drive.sh from the Mac:
#   bash /workspace/lr3/vast_lr3.sh probe     # 50 steps of L1: speed and memory
#   bash /workspace/lr3/vast_lr3.sh           # the three runs; a finished run (out/<run>/DONE) is skipped on rerun
# Only training rows are here (no selection, dev or test table row); tuning and scoring stay on the Mac. Each run's
# whole models land in out/<run>/ as soon as it ends, so the Mac can copy them while the next run trains (L46).
set -uo pipefail
W=/workspace/lr3
LOG=$W/lr3.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf
# The image's Python (3.10, torch 2.5.1+cu121) is too old: no Blackwell kernels, and transformers 5.24.1 needs a newer
# Python. So the run gets its own Python 3.13 (as on Colab) made by uv, with Colab's torch and the Mac's libraries.
PY=/workspace/py/bin/python
if [ ! -f "$W/.deps_ok" ]; then
  { /venv/main/bin/pip -q install uv && UV=/venv/main/bin/uv && $UV venv /workspace/py --python 3.13 \
    && $UV pip install -q --python $PY torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 \
    && $UV pip install -q --python $PY gliner2==2.1.0 peft==0.21.2 transformers==5.24.1 accelerate==1.15.0 safetensors==0.8.0 huggingface_hub \
    && { $UV pip uninstall -q --python $PY torchao || true; } \
    && touch "$W/.deps_ok"; } >> "$LOG" 2>&1 || { echo "install failed (see $LOG)" | tee -a "$LOG"; exit 1; }
fi
export PATH=/workspace/py/bin:$PATH
python -c "import torch,gliner2;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'bf16',torch.cuda.is_bf16_supported())" 2>&1 | tee -a "$LOG"
for r in L1 L2 B2; do for f in train.jsonl dev.jsonl colab_train.py; do ln -sf "$W/common/$f" "$W/$r/$f"; done; done
if [ "${1:-}" = probe ]; then
  ( cd "$W/L1" && python colab_train.py "$W/L1" probe --method full --steps 50 ) 2>&1 | tee -a "$LOG" | tail -30
  exit 0
fi
mkdir -p "$W/out"
for r in L1 L2 B2; do
  [ -f "$W/out/$r/DONE" ] && { echo "$r: done, skipped" | tee -a "$LOG"; continue; }
  rm -rf "$W/$r/out"
  echo "=== $r START $(date -u +%FT%TZ)" | tee -a "$LOG"
  ( cd "$W/$r" && python colab_train.py "$W/$r" train --method full --out run ) >> "$LOG" 2>&1
  rc=$?
  o="$W/$r/out/run"
  bad=$(find "$o" -name failed_batches.jsonl -size +0 2>/dev/null | head -1)
  if [ $rc -ne 0 ] || [ -n "$bad" ] || [ ! -f "$o/whole_best/model.safetensors" ]; then
    echo "=== $r FAILED rc=$rc skipped_batches=${bad:-none} $(date -u +%FT%TZ)" | tee -a "$LOG"; continue
  fi
  mkdir -p "$W/out/$r"
  mv "$o/whole_best" "$o/whole_final" "$o/run.json" "$W/out/$r/"
  ( cd "$W/out/$r" && sha256sum whole_*/model.safetensors > SHA256SUMS && date -u +%FT%TZ > DONE )
  rm -rf "$W/$r/out"                              # checkpoints: ~6 GB a run; the whole models are kept
  echo "=== $r DONE $(date -u +%FT%TZ)" | tee -a "$LOG"
done
date -u +%FT%TZ > "$W/out/ALL_DONE"
echo "=== ALL DONE $(date -u +%FT%TZ)" | tee -a "$LOG"
