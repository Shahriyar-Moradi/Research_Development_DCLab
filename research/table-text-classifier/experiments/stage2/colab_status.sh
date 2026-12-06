#!/bin/bash
# On the Mac: a condensed live view of the Colab jobs, read from the Drive mirror that colab_go.sh writes every 2 min.
# Shows the mirror's age, GPU memory, and for big0 and each worker: skipped (OOM) batches, refused fits, the last
# results and the last two tqdm lines. Counts include lines of earlier, killed runs in the same log (ledger L41).
D=$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/dclab_stage2b 2>/dev/null | head -1)
L="$D/day2_out/logs"; R="$D/day2_out/runs"
now=$(date +%s)
echo "mirror age: $(( now - $(stat -f %m "$L/gpu.txt") )) s | GPU: $(tail -1 "$L/gpu.txt")"
for f in "$L/big0_train.log" "$L"/w[01].log; do
  n=$(basename "$f" .log)
  if [ $(( now - $(stat -f %m "$f") )) -gt 300 ]; then continue; fi
  echo "== $n   OOM batches: $(grep -c 'OOM at step' "$f")   refused: $(grep -c REFUSED "$f")"
  grep -E "^C_|REFUSED|Traceback|Error:" "$f" | tail -3
  tr '\r' '\n' < "$f" | grep -E "Training: +[0-9]+%" | tail -2 | cut -c1-125
done
echo "== results: $(ls "$R" | grep -c '^C_') run folders, $(find "$R" -path '*C_*/selection/*.json' | wc -l | tr -d ' ') table files"
