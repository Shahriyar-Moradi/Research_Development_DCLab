#!/bin/bash
# big0 back to Drive (as the notebook's cell 7): the two whole models, run.json, the trainer's logs and config; then
# the skipped-batch check (ledger L35) and SHA-256s of every copied file, written beside them.
O=/content/big0/out/full; DST=/content/drive/MyDrive/dclab_stage2b/big0/out_full
mkdir -p $DST
ls -la $O > $DST/out_listing.txt
find $O -name failed_batches.jsonl > $DST/failed_batches_found.txt
echo "failed_batches files: $(wc -l < $DST/failed_batches_found.txt)"
for n in whole_best whole_final logs run.json training_config.json; do [ -e $O/$n ] && cp -r $O/$n $DST/; done
cp /content/big0_train.log $DST/
cd $DST && find . -type f ! -name SHA256SUMS -exec sha256sum {} + > SHA256SUMS
du -sh $DST/*; echo saved
