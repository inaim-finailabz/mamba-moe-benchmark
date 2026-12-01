#!/bin/sh
# Full benchmark on the CUDA box: 6 architectures, same token budget, then decode benchmark.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${OUT:-results_gpu}
TOKENS=${TOKENS:-1e8}
for a in transformer mamba moe_transformer moe_mamba moe_swa hybrid; do
  $PY train.py --arch $a --size gpu --tokens $TOKENS --batch 24 --accum 6 --lr 1e-3 \
     --data data/tinystories_train.txt --val data/tinystories_valid.txt --out $OUT
done
$PY bench_decode.py --size gpu --out $OUT --ctx 512,2048,8192,32768,65536 --batch 4
