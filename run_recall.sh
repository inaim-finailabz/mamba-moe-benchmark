#!/bin/sh
# Full recall test, one seed. Same filler curriculum for every model. Safe to rerun: skips finished runs.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=results_recall; SEED=${SEED:-0}
run() {  # length pairs accum extra-test-lengths
  for a in transformer mamba hybrid moe_mamba moe_transformer moe_swa; do
    D=$OUT/seed$SEED/kv$2
    [ -f $D/${a}_L$1.json ] && continue
    .venv/bin/python recall.py --arch $a --len $1 --n_kv $2 --n_layer 4 --steps 30000 --accum $3 --init default \
      --curriculum --seed $SEED --eval_lens "$4" --out $D || echo "FAILED $a L$1 kv$2"
  done
}
run 1024 8 1 2048,4096      # trained at 1K, also tested at 2K and 4K
run 1024 32 1 2048,4096
run 1024 64 1 2048,4096
run 256 32 1 ""
run 1024 16 1 2048,4096
run 4096 32 4 ""
echo ALL DONE
