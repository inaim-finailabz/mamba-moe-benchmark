#!/bin/sh
# Step 1: does a small conv let attention models train? Step 2: how many facts until Mamba fails?
# Seed 0 unless SEED is set. Safe to rerun: skips finished runs.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-.venv/bin/python}; SEED=${SEED:-0}; OUT=results_recall_next/seed$SEED
run() { # subdir json-name args...
  D=$OUT/$1; J=$D/$2.json; shift 2
  [ -f "$J" ] && return
  $PY -u recall.py --init default --curriculum --seed $SEED --steps 30000 --out $D "$@" || echo "FAILED $J"
}
# 1. attention + conv, same task as before (100 keys)
run conv/kv32 transformer_conv4_L256 --arch transformer --attn_conv 4 --len 256 --n_kv 32
for n in 8 16 32 64; do for a in transformer moe_transformer moe_swa; do
  run conv/kv$n ${a}_conv4_L1024 --arch $a --attn_conv 4 --len 1024 --n_kv $n --eval_lens 2048,4096
done; done
# 2. Mamba capacity: 1024 keys, 2048 tokens for every fact count; 64 is the control
for n in 64 128 256 512; do
  run cap/kv$n mamba_L2048 --arch mamba --len 2048 --n_kv $n --n_keys 1024 --accum 2
done
echo ALL DONE
