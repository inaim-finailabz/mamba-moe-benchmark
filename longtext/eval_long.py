"""Test a trained model at longer lengths with chunked reading: recall, cache size, memory and speed.

  python eval_long.py results_long/mamba3_L16384_kv128_s0.pt --lens 4096,16384,65536,262144
Recall is measured in full precision and, for models with attention, with int8 keys and values. Timing uses one text at a time;
it is only comparable between runs on the same idle GPU. Cache = carried state only; peak also counts working memory."""
import argparse, json, os, time
import torch
from models import Attention, cache_bytes
from longdata import make
from train_long import build, amp

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--lens", default="4096,16384,32768,65536,131072,262144")
ap.add_argument("--places", default="early,middle,late,spread")
ap.add_argument("--seqs", type=int, default=16)
ap.add_argument("--piece", type=int, default=1024, help="tokens read at once")
ap.add_argument("--time_steps", type=int, default=64)
ap.add_argument("--out", default="")
a = ap.parse_args()
dev = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
c = torch.load(a.ckpt, map_location=dev, weights_only=True); t = c["args"]
m = build(t["model"], t["d"], t["n_layer"], t["n_head"], dev); m.load_state_dict(c["model"]); m.eval()
n = t["n_kv"]
attn = any(isinstance(b.mixer, Attention) for b in m.blocks)
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
out = a.out or a.ckpt.replace(".pt", ".eval.json")
res = dict(ckpt=os.path.basename(a.ckpt), train=t, trained_steps=c["step"], complete=c["step"] >= t["steps"], piece=a.piece, seqs=a.seqs,
           gpu=torch.cuda.get_device_name() if dev == "cuda" else dev, rows=[])
if not res["complete"]: print(f"NOTE: training stopped early, {c['step']} of {t['steps']} steps")


@torch.no_grad()
def recall(L, place):
    g = torch.Generator(device=dev).manual_seed(4321); hit = 0
    for _ in range(a.seqs):
        x, ans, q0 = make(1, L, n, dev, g, place); cache = m.init_cache(1, L, dev)
        with amp(dev): lg = m.read(x, cache, a.piece, keep=2 * n)
        hit += (lg[0, ::2].argmax(-1) == ans[0]).sum().item()
    return hit / (a.seqs * n)


@torch.no_grad()
def timing(L):
    x, _, _ = make(1, L, n, dev, torch.Generator(device=dev).manual_seed(1)); r, d = [], []
    for i in range(3):                                                            # first pass is warm-up
        cache = m.init_cache(1, L + a.time_steps, dev); sync(); s = time.perf_counter()
        with amp(dev): m.read(x, cache, a.piece, keep=1)
        sync(); r.append(time.perf_counter() - s); s = time.perf_counter()
        with amp(dev):
            for _ in range(a.time_steps): m.step(x[:, -1:], cache)
        sync(); d.append((time.perf_counter() - s) / a.time_steps * 1000)
    return min(r[1:]), min(d[1:])


for L in [int(v) for v in a.lens.split(",")]:
    for bits in (32, 8) if attn else (32,):
        m.set_cache_bits(bits)
        row = dict(len=L, bits=bits)
        try:
            if dev == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            cache = m.init_cache(1, L, dev); row["cache_mb"] = cache_bytes(cache) / 2**20; del cache
            row["recall"] = {p: recall(L, p) for p in a.places.split(",")}
            row["read_s"], row["ms_per_token"] = timing(L)
            if dev == "cuda": row["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        except torch.cuda.OutOfMemoryError:
            row["error"] = "out of GPU memory"
        res["rows"].append(row); json.dump(res, open(out, "w"), indent=1); print(row, flush=True)
print("DONE", out)
