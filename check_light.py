"""Designs 7-9: cached decoding must match the parallel forward pass; report real cache size."""
import torch
from models import Config, LM, Attention, MoE, cache_bytes
base = dict(d=128, n_layer=4, n_head=4, ctx=70)
for name, kw, bits in [("transformer", dict(arch="transformer"), 32), ("transformer 8-bit", dict(arch="transformer"), 8),
                       ("7 light hybrid", dict(arch="light_hybrid"), 32), ("8 + 1 KV head", dict(arch="light_hybrid", kv_heads=1), 32),
                       ("9 + 8-bit", dict(arch="light_hybrid", kv_heads=1), 8)]:
    torch.manual_seed(0)
    m = LM(Config(**base, **kw)).eval(); m.set_cache_bits(bits)
    assert not any(isinstance(b.ffn, MoE) for b in m.blocks)
    x = torch.randint(0, 256, (2, 70))
    with torch.no_grad():
        full = m(x); c = m.init_cache(2, 70, "cpu")
        st = torch.cat([m.step(x[:, t:t + 1], c) for t in range(70)], 1)
    err = (full - st).abs().max().item(); assert err < 1e-3, (name, err)
    n_att = sum(isinstance(b.mixer, Attention) for b in m.blocks)
    print(f"{name:18s} params {m.param_counts()[0]/1e6:.3f}M attention layers {n_att}  err {err:.1e}  cache at 4K tokens {cache_bytes(m.init_cache(1, 4096, 'cpu'))/2**20:.2f} MB")
