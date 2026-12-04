"""Chunked reading = whole-text reading = step by step, for every model type. Run: python check_long.py"""
import torch
from models import LM, Config, cache_bytes
torch.manual_seed(0)
CASES = {"mamba2": dict(arch="mamba"), "mamba3": dict(arch="mamba", ssm=3, d_state=16),
         "hybrid_m2": dict(arch="light_hybrid", kv_heads=1), "hybrid_m3": dict(arch="light_hybrid", kv_heads=1, ssm=3, d_state=16),
         "transformer": dict(arch="transformer", attn_conv=4), "transformer_kvh1": dict(arch="transformer", attn_conv=4, kv_heads=1)}
T = 300
for name, kw in CASES.items():
    m = LM(Config(d=64, n_layer=4, n_head=4, ctx=T, **kw)).eval()
    for mod in m.modules():                                   # larger weights than at init, so errors show
        if isinstance(mod, torch.nn.Linear) and mod is not m.head: mod.reset_parameters()
    m.emb.weight.data.normal_(0, .3)
    x = torch.randint(0, 256, (2, T))
    with torch.no_grad():
        full = m(x); scale = full.abs().max().item(); worst = 0
        for bits in (32, 8):
            m.set_cache_bits(bits)
            c = m.init_cache(2, T, "cpu")
            st = torch.cat([m.step(x[:, i:i + 1], c) for i in range(T)], 1)
            if bits == 32: f = (st - full).abs().max().item() / scale; assert f < 1e-3, (name, f)
            for piece in (1, 3, 64, 100, 256, T):
                c = m.init_cache(2, T, "cpu"); size = cache_bytes(c)
                e = (m.read(x, c, piece, keep=T) - st).abs().max().item() / scale; worst = max(worst, e)
                assert e < 1e-3, (name, bits, piece, e)
                assert cache_bytes(c) == size, "cache size changed while reading"
            c = m.init_cache(2, T, "cpu"); m.read(x[:, :250], c, 100)      # read in pieces, then answer step by step
            e2 = (torch.cat([m.step(x[:, i:i + 1], c) for i in range(250, T)], 1) - st[:, 250:]).abs().max().item() / scale
            assert e2 < 1e-3, (name, e2)
            c = m.init_cache(2, T, "cpu"); k = m.read(x, c, 100, keep=137)
            assert k.shape[1] == 137 and (k - st[:, -137:]).abs().max().item() / scale < 1e-3
    print(f"{name:17s} chunked vs step {worst:.1e}   step vs whole {f:.1e}   read-then-step {e2:.1e}", flush=True)
    m.set_cache_bits(32); m.train(); pick = torch.rand(2, T) < .05; g = []   # recomputation keeps the gradients
    for ck in (False, True):
        m.ckpt = ck; m.zero_grad(); m(x, pick=pick).logsumexp(-1).sum().backward()
        g.append(torch.cat([p.grad.flatten() for p in m.parameters()]))
    d = ((g[0] - g[1]).abs().max() / g[0].abs().max()).item(); assert d < 1e-4, d
print("OK")
