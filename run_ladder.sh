#!/bin/sh
# Attention ladder: 0, 1, 2 or 4 attention layers of 4, normal or shared KV head; Mamba-2 base; 256 and 512 facts at 2K; 3 seeds.
# Same schedule as stage 1 part 2. Seed 0 reuses finished stage 1 runs. Waits for PID $1 if given. Safe to rerun.
# The 4-layer (pure Transformer) models need a conv before attention to learn; the hybrids have none, as in stage 1.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/mamba-next/.venv/bin/python; S1=$HOME/mamba-next/results_recall_next/seed0/capc
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
for s in 0 1 2; do for n in 256 512; do
  run() { # json-name args...
    J=$1; shift; D=results_ladder/seed$s/kv$n
    [ -f $D/${J}_L2048.json ] && return
    [ $s = 0 ] && [ -f $S1/kv$n/${J}_L2048.json ] && return
    echo "=== seed $s kv $n $J"
    $PY -u recall.py --init default --curriculum --kv_curriculum --seed $s --steps 30000 --len 2048 --n_kv $n --n_keys 1024 --accum 2 --out $D "$@" || echo "FAILED seed$s kv$n $J"
  }
  run mamba --arch mamba
  run light_hybrid_kvh1 --arch light_hybrid --kv_heads 1
  run light_hybrid --arch light_hybrid
  run light_hybrid_kvh1_ae2 --arch light_hybrid --kv_heads 1 --attn_every 2
  run light_hybrid_ae2 --arch light_hybrid --attn_every 2
  run transformer_kvh1_conv4 --arch transformer --kv_heads 1 --attn_conv 4
  run transformer_conv4 --arch transformer --attn_conv 4
done; done
echo ALL DONE
