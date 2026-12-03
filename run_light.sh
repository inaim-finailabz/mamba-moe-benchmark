#!/bin/sh
# Designs 7-9 on the same recall grid as run_recall.sh. Waits for PID $1 if given. Skips finished runs.
# Design 9 is design 8's weights evaluated with an int8 KV cache (acc_8bit in the JSON).
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-.venv/bin/python}; OUT=results_recall_light; SEED=${SEED:-0}
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
one() { # length pairs accum extra kv_heads name
  D=$OUT/seed$SEED/kv$2
  [ -f $D/$6_L$1.json ] && return
  $PY recall.py --arch light_hybrid --kv_heads $5 --len $1 --n_kv $2 --n_layer 4 --steps 30000 --accum $3 --init default \
    --curriculum --seed $SEED --eval_lens "$4" --out $D || echo "FAILED $6 L$1 kv$2"
}
run() { one "$1" "$2" "$3" "$4" 0 light_hybrid; one "$1" "$2" "$3" "$4" 1 light_hybrid_kvh1; }
run 1024 8 1 2048,4096
run 1024 32 1 2048,4096
run 1024 64 1 2048,4096
run 256 32 1 ""
run 1024 16 1 2048,4096
run 4096 32 4 ""
echo ALL DONE
