#!/bin/bash
# E1 and E2 on Colab (2026-12-09; rules in EXPERIMENTS.md "E1", "E2"; the owner chose Colab's A100 over Vast at 19:55).
# LoRA on GLiNER2.5-Decide-1B with D3b's rows (E1) and D3b + the 41 L1 tables' rows (E2). Training rows only.
# Paste into a Colab cell once the runtime has its GPU and Drive is mounted:
#   bash /content/drive/MyDrive/dclab_stage2b/E/colab_e.sh probe     # 50 steps of E1: seconds a step, peak GPU memory
#   bash /content/drive/MyDrive/dclab_stage2b/E/colab_e.sh train     # E1 then E2 in the background; a finished run is skipped
# The trainer cannot resume: if Colab drops the runtime, a run starts over (its adapters copied so far stay on Drive).
# Kept on Drive (E_out/<run>/): every checkpoint adapter, final, whole_final (the merged copy), run.json, SHA256SUMS, DONE.
set -uo pipefail
ROOT=/content/drive/MyDrive/dclab_stage2b; SRC=$ROOT/E; OUT=$ROOT/E_out; W=/content/E
mkdir -p $W $OUT
python -c "import gliner2" 2>/dev/null || pip -q install gliner2==2.1.0 peft==0.21.2 transformers==5.24.1 accelerate==1.15.0 safetensors==0.8.0
pip -q uninstall -y torchao 2>/dev/null || true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv | tee $OUT/gpu.txt

fetch() {  # the bundle from Drive, checked against its own manifest
  rm -rf $W/$1 && cp -r $SRC/$1 $W/$1
  ( cd $W/$1 && python - <<'EOF'
import hashlib, json
m = json.load(open("manifest.json"))
bad = [f for f, h in m["sha256"].items() if hashlib.sha256(open(f, "rb").read()).hexdigest() != h]
print("bundle", m["name"], "ok" if not bad else f"BAD {bad}"); raise SystemExit(1 if bad else 0)
EOF
  )
}

if [ "${1:-}" = probe ]; then
  fetch E1 || exit 1
  ( cd $W/E1 && python colab_train.py $W/E1 probe --method lora --steps 50 ) 2>&1 | tee $OUT/probe.log | tail -15
  exit 0
fi

cat > $W/runs.sh <<EOF
set -uo pipefail
for r in E1 E1b E2; do
  [ -f $OUT/\$r/DONE ] && { echo "\$r: done, skipped"; continue; }
  rm -rf $W/\$r && cp -r $SRC/\$r $W/\$r
  echo "=== \$r START \$(date -u +%FT%TZ)"
  mkdir -p $OUT/\$r
  ( while sleep 600; do for c in $W/\$r/out/run/checkpoint-*; do [ -d "\$c" ] && rsync -a "\$c" $OUT/\$r/; done; done ) &
  SYNC=\$!
  ( cd $W/\$r && python colab_train.py $W/\$r train --method lora --out run )
  rc=\$?; kill \$SYNC 2>/dev/null
  o=$W/\$r/out/run
  bad=\$(find \$o -name failed_batches.jsonl -size +0 2>/dev/null | head -1)
  if [ \$rc -ne 0 ] || [ -n "\$bad" ] || [ ! -f \$o/whole_final/model.safetensors ]; then
    echo "=== \$r FAILED rc=\$rc skipped_batches=\${bad:-none} \$(date -u +%FT%TZ)"; continue
  fi
  rm -rf \$o/whole_best                                   # the dev-loss copy: never used (the copy is chosen by S1's probe)
  ( cd \$o && find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
  rsync -a \$o/ $OUT/\$r/
  ( cd $OUT/\$r && sha256sum -c --quiet SHA256SUMS ) && date -u +%FT%TZ > $OUT/\$r/DONE
  echo "=== \$r DONE \$(date -u +%FT%TZ)"
done
date -u +%FT%TZ > $OUT/ALL_DONE
echo "=== ALL DONE"
EOF
setsid nohup bash $W/runs.sh > $OUT/train.log 2>&1 < /dev/null &
echo "training in the background; progress: tail -f $OUT/train.log"
