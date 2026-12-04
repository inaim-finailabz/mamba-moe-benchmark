#!/bin/sh
# Stage 1 (Mamba-2 only): finish the attention baseline, then 64-512 facts with a gradual start, incl. light hybrids.
# Waits for PID $1 if given. Seed 0 unless SEED is set. Safe to rerun: skips finished runs.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-.venv/bin/python}; SEED=${SEED:-0}; OUT=results_recall_next/seed$SEED
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 10; done; fi
run() { # subdir json-name args...
  D=$OUT/$1; J=$D/$2.json; shift 2
  [ -f "$J" ] && return
  $PY -u recall.py --init default --curriculum --seed $SEED --steps 30000 --out $D "$@" || echo "FAILED $J"
}
# 1. attention baseline at 1K, same schedule as the earlier runs
for n in 16 32 64; do for a in transformer moe_transformer; do
  run conv/kv$n ${a}_conv4_L1024 --arch $a --attn_conv 4 --len 1024 --n_kv $n --eval_lens 2048,4096
done; done
# 2. capacity at 2K, 1024 keys, number of facts grows during training, same schedule for every model
for n in 128 256 512 64; do
  C="--len 2048 --n_kv $n --n_keys 1024 --accum 2 --kv_curriculum"
  run capc/kv$n mamba_L2048 --arch mamba $C
  run capc/kv$n light_hybrid_kvh1_L2048 --arch light_hybrid --kv_heads 1 $C
  run capc/kv$n light_hybrid_L2048 --arch light_hybrid $C
  run capc/kv$n transformer_conv4_L2048 --arch transformer --attn_conv 4 $C
done
echo ALL DONE
