#!/bin/sh
# Attention ladder, seeds run side by side: P runs at once (default 2). Waits for PID $1 if given. Safe to rerun.
cd "$(dirname "$0")" || exit 1
P=${P:-2}
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
for n in 256 512; do
  for j in "mamba --arch mamba" "light_hybrid_kvh1 --arch light_hybrid --kv_heads 1" "light_hybrid --arch light_hybrid" \
           "light_hybrid_kvh1_ae2 --arch light_hybrid --kv_heads 1 --attn_every 2" "light_hybrid_ae2 --arch light_hybrid --attn_every 2" \
           "transformer_kvh1_conv4 --arch transformer --kv_heads 1 --attn_conv 4" "transformer_conv4 --arch transformer --attn_conv 4"; do
    for s in 0 1 2; do
      [ "$s $n ${j%% *}" = "${SKIP:-}" ] && continue
      echo "$s $n $j"
    done
  done
done | xargs -P "$P" -L 1 sh ./job.sh
echo ALL DONE
