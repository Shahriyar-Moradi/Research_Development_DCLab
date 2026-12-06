#!/bin/bash
# Kept in the repo from the Drive copy (dclab_stage2b/go.sh) that Colab runs: bash $ROOT/go.sh [workers].
# Day 2 on one GPU: N workers (default 2, each capped at 45% of the GPU once big0 has ended; 28% beside it) beside big0, recipes dealt round-robin in priority order; logs mirrored to Drive.
# 2026-12-06 07:58: 193.6 units at 13.1/h; k = 50 only and the 11 most telling recipes first (KS, RECIPES override).
# A worker refuses any fit whose trainer skipped a batch; rerun this script after the pass to redo what is missing.
ROOT=/content/drive/MyDrive/dclab_stage2b; B=/content/day2; OUT=$ROOT/day2_out
cp $ROOT/day2/colab_day2.py $ROOT/day2/manifest.json $B/
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DAY2_MEM_FRACTION=${DAY2_MEM_FRACTION:-0.45}
R=(${RECIPES:-S_y5k S_X2 S_full S_more S_y5k_s43 S_d10 S_num S_X0 S_clean S_balanced S_w25x200})
N=${1:-2}
mkdir -p $OUT/logs; cd $B
rm -f /content/work/*.refused                                      # a new pass retries recipes refused in a fresh process
for i in $(seq 0 $((N-1))); do echo "=== RESTART $(date -u +%FT%TZ) cap $DAY2_MEM_FRACTION" >> /content/w$i.log; done   # ledger L41
for d in /content/work/C_*; do                                     # a model whose pre-training finished is reused
  [ -d "$d/model" ] && [ -f "$OUT/runs/$(basename $d)/pretrain.json" ] && [ ! -f "$d/pretrained.ok" ] && date -u +%FT%TZ > "$d/pretrained.ok"
done
for i in $(seq 0 $((N-1))); do
  mine=""; for j in "${!R[@]}"; do [ $((j % N)) -eq $i ] && mine="$mine${R[$j]},"; done
  # exit code 3 = "N tables done, start me again" (frees what gliner2 keeps on the GPU); anything else ends the worker
  setsid nohup bash -c "cd $B; while :; do python colab_day2.py $B $OUT --only ${mine%,} --ks ${KS:-50} --max-tables ${MAXT:-4}; [ \$? -eq 3 ] || break; done" >> /content/w$i.log 2>&1 < /dev/null &
  echo "worker $i: ${mine%,}"
done
pgrep -f "sleep 120" > /dev/null || setsid nohup bash -c "while true; do cp /content/w*.log /content/big0_train.log $OUT/logs/ 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv > $OUT/logs/gpu.txt; sleep 120; done" > /dev/null 2>&1 < /dev/null &
sleep 3; echo "running: $(pgrep -fc colab_day2.py)"
