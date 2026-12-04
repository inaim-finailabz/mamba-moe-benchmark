"""Attention with the causal conv: step-by-step decoding must match the full forward pass."""
import torch
from models import LM, Config
for arch, kvh in (("transformer", 0), ("moe_swa", 0), ("light_hybrid", 1)):
    m = LM(Config(arch=arch, d=64, n_layer=4, n_head=4, kv_heads=kvh, attn_conv=4, ctx=64, capacity=99.)).eval()
    x = torch.randint(0, 256, (2, 64)); c = m.init_cache(2, 64, "cpu")
    with torch.no_grad():
        err = (m(x) - torch.cat([m.step(x[:, i:i + 1], c) for i in range(64)], 1)).abs().max().item()
    print(arch, err); assert err < 1e-3
