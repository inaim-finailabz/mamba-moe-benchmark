#!/bin/sh
# Baseline check: all six at GPU scale with PyTorch default Linear init, 3 seeds. Safe to rerun: skips finished models.
set -e
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1 2; do
  for a in transformer mamba moe_transformer moe_mamba moe_swa hybrid; do
    O=results_gpu_init/seed$s
    [ -f $O/$a.json ] && continue
    echo "seed $s"
    .venv/bin/python train.py --arch $a --size gpu --tokens 1e8 --batch 24 --accum 6 --lr 1e-3 --init default --seed $s \
      --data data/tinystories_train.txt --val data/tinystories_valid.txt --out $O
  done
done
echo ALL DONE
