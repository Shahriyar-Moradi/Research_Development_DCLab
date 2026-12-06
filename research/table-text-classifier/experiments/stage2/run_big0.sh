#!/bin/bash
# Score big0 on the Mac (the owner, 2026-12-06): BC1's last tables, then big0's two copies (Bbig0, Bbig0f), then the
# rest of Day 1's queue. Replaces run_sprint.sh's single run_exp.sh call, which was stopped between two tables.
# The later chains (run_sprint2-4.sh) are paused (SIGSTOP) by the caller and resumed here once big0's run_exp.sh is
# running, so their busy() check keeps them waiting: one GPU training at a time.
#   nohup caffeinate -i research/table-text-classifier/experiments/stage2/run_big0.sh PAUSED_PIDS... > /dev/null 2>&1 &
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
S=research/table-text-classifier/experiments/stage2
B=training_records/training_bundle/round1
PY=$B/.venv-train/bin/python
X=$B/runs/table_text/stage2/exp
LOG=$X/sprint.log
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 DCLAB_NO_LIVE_MODELS=1
while pgrep -f "exp.py tune" > /dev/null; do sleep 5; done             # the table that was running when the loop stopped
echo "BIG0 CHAIN START $(date '+%F %T')" >> "$LOG"
$S/run_exp.sh selection BC1                                            # BC1's remaining tables (done ones are skipped)
until [ -f $X/colab/big0/out_full/whole_best/model.safetensors ] && [ -f $X/colab/big0/out_full/whole_final/model.safetensors ] \
      && ! pgrep -f "rsync -a .*big0/out_full" > /dev/null; do sleep 30; done      # big0's copies still arriving from Drive
$S/run_exp.sh selection Bbig0 Bbig0f BC2 B1e15 B1e10@k10 &
sleep 10; kill -CONT "$@" 2>/dev/null                                  # the later chains see run_exp.sh and keep waiting
wait
echo "BIG0 CHAIN END $(date '+%F %T')" >> "$LOG"
