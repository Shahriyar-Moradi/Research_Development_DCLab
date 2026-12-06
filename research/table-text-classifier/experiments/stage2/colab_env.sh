#!/bin/bash
# Snapshot of the Colab machine for the record: Python, torch, CUDA, GPU, packages, OS, disk, what is in /content.
E=/content/drive/MyDrive/dclab_stage2b/day2_out/env; mkdir -p $E
date -u +%FT%TZ > $E/taken_at.txt
nvidia-smi > $E/nvidia_smi.txt 2>&1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > $E/gpu.csv 2>&1
python -c "import sys,torch,transformers,peft;print('python',sys.version);print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version());print('transformers',transformers.__version__);print('peft',peft.__version__);import gliner2;print('gliner2',getattr(gliner2,'__version__','?'))" > $E/versions.txt 2>&1
: pip freeze already taken #pip freeze > $E/pip_freeze.txt 2>&1
cat /etc/os-release > $E/os.txt; uname -a >> $E/os.txt; nproc >> $E/os.txt; free -g >> $E/os.txt; df -h /content >> $E/os.txt
du -sh /content/work/* /content/big0 /content/day2 > $E/content_sizes.txt 2>/dev/null   # never /content/*: it holds the Drive mount
find /content -maxdepth 3 -name failed_batches.jsonl > $E/failed_batches_found.txt 2>&1
ps aux | grep -E "colab_day2|colab_train" | grep -v grep > $E/processes.txt
ls -laR /content/big0/out 2>/dev/null | head -80 > $E/big0_out_ls.txt
echo done; cat $E/versions.txt
