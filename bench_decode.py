"""Inference benchmark: per-token decode latency and cache memory vs. context length.
Weights don't affect speed, so random-init models are used. The attention KV cache is pre-filled to length t."""
import argparse, json, time, torch
from models import Config, LM, SIZES, Attention

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="tiny")
ap.add_argument("--out", default="results")
ap.add_argument("--archs", default="transformer,mamba,moe_transformer,moe_mamba,moe_swa,hybrid")
ap.add_argument("--ctx", default="256,1024,4096,16384,32768")
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
def sync():
    if dev == "cuda": torch.cuda.synchronize()
    elif dev == "mps": torch.mps.synchronize()
CTX = [int(c) for c in a.ctx.split(",")]
B, N = a.batch, 30
out = {}
for arch in a.archs.split(","):
    m = LM(Config(arch=arch, **SIZES[a.size])).to(dev).eval()
    rows = []
    for t in CTX:
        try:
            cache = m.init_cache(B, t + N + 8, dev)
        except torch.OutOfMemoryError:
            cache = None
            if dev == "cuda": torch.cuda.empty_cache()
            rows.append({"ctx": t, "oom": True})
            print(arch, rows[-1], flush=True)
            continue
        for c in cache:
            if "t" in c: c["t"] = t
        tok = torch.zeros(B, 1, dtype=torch.long, device=dev)
        for _ in range(3): m.step(tok, cache)
        sync(); t0 = time.time()
        for _ in range(N): m.step(tok, cache)
        sync(); ms = (time.time() - t0) / N * 1e3
        mem = 0
        for blk, c in zip(m.blocks, cache):
            if isinstance(blk.mixer, Attention):
                mem += 2 * c["k"][:, :, : min(t, c["k"].size(2))].numel() * 4
            else:
                mem += sum(v.numel() * 4 for v in c.values() if torch.is_tensor(v))
        rows.append({"ctx": t, "ms_per_token": ms, "tok_per_s": B / ms * 1e3, "cache_mb": mem / 2**20})
        print(arch, rows[-1], flush=True)
        del cache
        if dev == "cuda": torch.cuda.empty_cache()
    del m
    out[arch] = rows
json.dump({"batch": B, "size": a.size, "device": dev, "rows": out}, open(f"{a.out}/decode.json", "w"), indent=1)
