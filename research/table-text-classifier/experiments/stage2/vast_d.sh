#!/bin/bash
# D on a rented Vast.ai machine (2026-12-09; the rule is in EXPERIMENTS.md "D", fixed 02:40 before any run): two LoRA
# runs, one after the other. D1: cross's recipe on cross's rows minus the 54 non-free tables. D2: G1's recipe (big1
# part 0) with LoRA instead of full fine-tuning. Runs ON THE RENTED MACHINE, started by vast_d_drive.sh from the Mac:
#   bash /workspace/d/vast_d.sh probe     # 50 steps of D2 (the bigger batch): speed and memory
#   bash /workspace/d/vast_d.sh           # both runs; a finished run (out/<run>/DONE) is skipped on rerun
# Only training rows are here. Every check's adapter is kept (the copy is chosen on the Mac by S1's probe, not dev loss).
set -uo pipefail
W=/workspace/d
RUNS=${RUNS:-D1 D2}; TAG=${TAG:-}                # D3 (2026-12-09): RUNS="D3a D3b" TAG=_d3
LOG=$W/d$TAG.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf
PY=/workspace/py/bin/python                       # as lr3: its own Python 3.13 with Colab's torch and the Mac's libraries
if [ ! -f "$W/.deps_ok" ]; then
  { /venv/main/bin/pip -q install uv && UV=/venv/main/bin/uv && $UV venv /workspace/py --python 3.13 \
    && $UV pip install -q --python $PY torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 \
    && $UV pip install -q --python $PY gliner2==2.1.0 peft==0.21.2 transformers==5.24.1 accelerate==1.15.0 safetensors==0.8.0 huggingface_hub \
    && { $UV pip uninstall -q --python $PY torchao || true; } \
    && touch "$W/.deps_ok"; } >> "$LOG" 2>&1 || { echo "install failed (see $LOG)" | tee -a "$LOG"; exit 1; }
fi
export PATH=/workspace/py/bin:$PATH
python -c "import torch,gliner2;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'bf16',torch.cuda.is_bf16_supported())" 2>&1 | tee -a "$LOG"
if [ "${1:-}" = probe ]; then
  ( cd "$W/${PROBE:-D2}" && python colab_train.py "$W/${PROBE:-D2}" probe --method lora --steps 50 ) 2>&1 | tee -a "$LOG" | tail -30
  exit 0
fi
mkdir -p "$W/out"
for r in $RUNS; do
  [ -f "$W/out/$r/DONE" ] && { echo "$r: done, skipped" | tee -a "$LOG"; continue; }
  rm -rf "$W/$r/out"
  echo "=== $r START $(date -u +%FT%TZ)" | tee -a "$LOG"
  ( cd "$W/$r" && python colab_train.py "$W/$r" train --method lora --out run ) >> "$LOG" 2>&1
  rc=$?
  o="$W/$r/out/run"
  bad=$(find "$o" -name failed_batches.jsonl -size +0 2>/dev/null | head -1)
  if [ $rc -ne 0 ] || [ -n "$bad" ] || [ ! -f "$o/whole_final/model.safetensors" ]; then
    echo "=== $r FAILED rc=$rc skipped_batches=${bad:-none} $(date -u +%FT%TZ)" | tee -a "$LOG"; continue
  fi
  mkdir -p "$W/out/$r"
  mv "$o"/* "$W/out/$r/"                          # adapters (checkpoint-*, best, final), whole_best, whole_final, run.json
  ( cd "$W/out/$r" && find . -type f ! -name SHA256SUMS ! -name DONE -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && date -u +%FT%TZ > DONE )
  echo "=== $r DONE $(date -u +%FT%TZ)" | tee -a "$LOG"
done
date -u +%FT%TZ > "$W/out/ALL_DONE$TAG"
echo "=== ALL DONE $(date -u +%FT%TZ)" | tee -a "$LOG"
