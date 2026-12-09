#!/bin/bash
# S2 on Colab (2026-12-09; rule in EXPERIMENTS.md "S2"): the base GLiNER's mean vectors of the 809 clean training tables.
# Paste into Colab's terminal once the runtime has a GPU:  bash /content/drive/MyDrive/dclab_stage2b/S2/s2_colab.sh
# It installs what is missing, checks the bundle, runs the self-check, then embeds and trains the heads (s2_train.py)
# in the background; vectors, heads and the
# log go straight to Drive (S2_out/), so a cut session loses nothing (a finished table is skipped on rerun).
set -uo pipefail
ROOT=/content/drive/MyDrive/dclab_stage2b; B=/content/S2; OUT=$ROOT/S2_out
mkdir -p $B $OUT; cp $ROOT/S2/* $B/
python -c "import gliner2" 2>/dev/null || pip -q install gliner2==2.1.0 peft==0.21.2 transformers==5.24.1 accelerate==1.15.0 safetensors==0.8.0
pip -q uninstall -y torchao 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv | tee $OUT/gpu.txt
cd $B && python s2_embed.py $B $OUT --selfcheck --batch 32 2>&1 | tail -3 | tee $OUT/selfcheck.txt
grep -q '"ok": true' $OUT/selfcheck.txt || { echo "SELF-CHECK FAILED: not embedding"; exit 1; }
setsid nohup bash -c "python s2_embed.py $B $OUT --batch 32 > $OUT/embed.log 2>&1 && python s2_train.py $B $OUT $OUT/heads > $OUT/train.log 2>&1" < /dev/null > /dev/null 2>&1 &
echo "embedding, then the heads, in the background; progress: tail -f $OUT/embed.log $OUT/train.log"
