#!/bin/sh
# Long-text recall: 128 facts, train at LEN tokens, test to 256K. Safe to rerun: resumes and skips finished work.
#   sh run_long.sh probe   speed and memory only (about 10 minutes)
#   sh run_long.sh train   three models, each stopped and saved after MAX_HOURS
#   sh run_long.sh eval    test every trained model
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}; LEN=${LEN:-16384}; STEPS=${STEPS:-15000}; MICRO=${MICRO:-65536}; SEED=${SEED:-0}; MAX_HOURS=${MAX_HOURS:-2.8}
OUT=${OUT:-results_long}; MODELS=${MODELS:-"mamba3 hybrid_m3 transformer"}; CK=${CK:-}
case "$1" in
probe) for L in ${LENS:-8192 16384 32768 65536}; do for mo in $MODELS; do
         $PY -u train_long.py --model $mo --len $L --steps $STEPS --micro $L --tokens 65536 --probe 13 $CK || echo "FAILED probe $mo $L"; done; done;;
train) for mo in $MODELS; do
         [ -f $OUT/${mo}_L${LEN}_kv128_s$SEED.train.json ] && continue
         $PY -u train_long.py --model $mo --len $LEN --steps $STEPS --micro $MICRO --seed $SEED --max_hours $MAX_HOURS --out $OUT $CK || echo "FAILED or stopped: $mo"
       done; echo "TRAIN ALL DONE";;
eval)  for f in $OUT/*.pt; do [ -f "$f" ] || continue; $PY -u eval_long.py "$f" || echo "FAILED eval $f"; done; echo "EVAL ALL DONE";;
*) echo "usage: sh run_long.sh probe|train|eval"; exit 2;;
esac
