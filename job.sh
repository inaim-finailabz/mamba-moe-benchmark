#!/bin/sh
# One ladder run: job.sh SEED FACTS NAME ARGS... Skips finished runs. Logs to logs/.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
s=$1 n=$2 J=$3; shift 3; D=results_ladder/seed$s/kv$n
[ -f $D/${J}_L2048.json ] && exit 0
[ $s = 0 ] && [ -f $HOME/mamba-next/results_recall_next/seed0/capc/kv$n/${J}_L2048.json ] && exit 0
mkdir -p logs; L=logs/s${s}_kv${n}_$J.log
echo "=== seed $s kv $n $J $(date +%H:%M)"
$HOME/mamba-next/.venv/bin/python -u recall.py --init default --curriculum --kv_curriculum --seed $s --steps 30000 --len 2048 --n_kv $n --n_keys 1024 --accum 2 --out $D "$@" >$L 2>&1 && grep DONE $L | tail -n1 | sed "s/^/seed $s kv $n $J: /" || echo "FAILED seed$s kv$n $J"
