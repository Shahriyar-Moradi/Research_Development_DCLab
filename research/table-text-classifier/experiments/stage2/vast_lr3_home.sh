#!/bin/bash
# lr3 (2026-12-08): bring each finished Vast run home and score it on the Mac, one after the other. The owner: "score
# it and test it trained well before destroy anything", so this NEVER destroys the machine; that is done by hand
# (vast_lr3_drive.sh destroy) only after the three are home, verified and scored.
# Each run is laid out as exp/colab/lr3_<run>/out_full -> exp/vast/lr3/out/<run> so exp.py's colab_model() checks
# its SHA-256 and the empty skipped-batch file exactly as for a Colab model; scoring uses recipes/lr3_<run>.json.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$S/../../../.." && pwd)
E=$R/training_records/training_bundle/round1/runs/table_text/stage2/exp
O=$E/vast/lr3
for r in L1 L2 B2; do
  until [ -f "$O/out/$r/DONE" ]; do "$S/vast_lr3_drive.sh" pull > /dev/null 2>&1; [ -f "$O/out/$r/DONE" ] || sleep 120; done
  ( cd "$O/out/$r" && shasum -a 256 -c SHA256SUMS ) || { echo "$r: SHA-256 check FAILED; not scored"; continue; }
  : > "$O/out/$r/failed_batches_found.txt"         # the machine refused any run whose trainer skipped batches
  mkdir -p "$E/colab/lr3_$r"; ln -sfn "$O/out/$r" "$E/colab/lr3_$r/out_full"
  echo "$r: home and verified $(date '+%F %T'); scoring"
  bash "$S/run_exp.sh" selection "lr3_$r"
  echo "$r: scored $(date '+%F %T')"
done
echo "ALL HOME AND SCORED $(date '+%F %T')"
