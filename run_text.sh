#!/bin/sh
# Stage 2: real text. Mamba-3 main, Mamba-2 control. Waits for PID $1 if given. Safe to rerun: resumes from checkpoints.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; SEED=${SEED:-0}; TOK=${TOK:-200e6}
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
run() { N=$1; shift; [ -f results_text/${N}_s$SEED.json ] && return; $PY -u train_text.py --name $N --seed $SEED --tokens $TOK "$@" $EXTRA || echo "FAILED $N"; }
run hybrid_m3 --arch light_hybrid --ssm 3 --kv_heads 1
run hybrid_m3_moe --arch hybrid --ssm 3 --kv_heads 1
run transformer_conv --arch transformer --attn_conv 4
run mamba3 --arch mamba --ssm 3
run hybrid_m2 --arch light_hybrid --ssm 2 --kv_heads 1
echo ALL DONE
