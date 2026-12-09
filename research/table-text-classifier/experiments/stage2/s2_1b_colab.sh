#!/bin/bash
# 1B reader on Colab (2026-12-09; rule in EXPERIMENTS.md "1B"): GLiNER2.5-Decide-1B's mean vectors of S2's 809 clean
# training tables (training rows only). Paste into Colab's terminal once the runtime has a GPU:
#   bash /content/drive/MyDrive/dclab_stage2b/S2/s2_1b_colab.sh
# Vectors and the log go straight to Drive (S2_1B_out/); a finished table is skipped on rerun.
set -uo pipefail
ROOT=/content/drive/MyDrive/dclab_stage2b; B=/content/S2; OUT=$ROOT/S2_1B_out
REPO=fastino/GLiNER2.5-Decide-1B; REV=da610f69e987dcba7f3df3085c1e47c3c8888d58
mkdir -p $B $OUT; cp $ROOT/S2/* $B/
python -c "import gliner2" 2>/dev/null || pip -q install gliner2==2.1.0 peft==0.21.2 transformers==5.24.1 accelerate==1.15.0 safetensors==0.8.0
pip -q uninstall -y torchao 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv | tee $OUT/gpu.txt
cd $B && python s2_embed.py $B $OUT --selfcheck --batch 16 --repo $REPO --revision $REV 2>&1 | tail -3 | tee $OUT/selfcheck.txt
grep -q '"ok": true' $OUT/selfcheck.txt || { echo "SELF-CHECK FAILED: not embedding"; exit 1; }
setsid nohup bash -c "python s2_embed.py $B $OUT --batch 16 --repo $REPO --revision $REV > $OUT/embed.log 2>&1" < /dev/null > /dev/null 2>&1 &
echo "embedding in the background; progress: tail -f $OUT/embed.log"
