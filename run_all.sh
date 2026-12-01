#!/bin/sh
set -e
cd "$(dirname "$0")"
for a in transformer mamba moe_transformer moe_mamba hybrid; do python3 train.py --arch $a "$@"; done
python3 bench_decode.py
