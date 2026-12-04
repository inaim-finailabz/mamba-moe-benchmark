"""Mamba-3 parallel = step-by-step = official recurrence, gradients causal."""
import math, torch, torch.nn.functional as F
from models import LM, Config, Mamba3
torch.manual_seed(0)
for arch in ("mamba", "light_hybrid"):
    m = LM(Config(arch=arch, d=64, n_layer=4, n_head=4, kv_heads=1, ssm=3, ctx=150)).eval()
    x = torch.randint(0, 256, (2, 150)); c = m.init_cache(2, 150, "cpu")
    with torch.no_grad():
        e = (m(x) - torch.cat([m.step(x[:, i:i + 1], c) for i in range(150)], 1)).abs().max().item()
    print(arch, "parallel vs step", e); assert e < 1e-3
# Official reference recurrence (tests/ops/triton/test_mamba3_siso.py), re-derived loop, on random weights
mm = Mamba3(Config(d=64)); torch.nn.init.normal_(mm.in_proj.weight, std=.3); u = torch.randn(2, 100, 64, requires_grad=True)
y = mm(u)
with torch.no_grad():
    z, x, B, C, dt, Adt, trap, ang = mm.inputs(u)
    S = torch.zeros(2, mm.nh, mm.p, mm.n); K = torch.zeros(2, mm.nh, mm.n); V = torch.zeros(2, mm.nh, mm.p); th = 0; out = []
    for t in range(100):
        th = th + ang[:, t]; k, q = mm.rot(B[:, t], th), mm.rot(C[:, t], th); al = Adt[:, t].exp()
        S = al[..., None, None] * S + ((1 - trap[:, t]) * dt[:, t] * al)[..., None, None] * V[..., None] * K[:, :, None] \
            + (trap[:, t] * dt[:, t])[..., None, None] * x[:, t][..., None] * k[:, :, None]
        out.append((torch.einsum("bhpn,bhn->bhp", S, q) + mm.D[:, None] * x[:, t]).flatten(1) * F.silu(z[:, t])); K, V = k, x[:, t]
    e = (mm.out_proj(torch.stack(out, 1)) - y).abs().max().item() / y.abs().max().item()
print("vs official recurrence (relative)", e); assert e < 1e-4
g = torch.autograd.grad(y[:, 40].sum(), u)[0]
leak = g[:, 41:].abs().max().item() / g.abs().max().item(); print("future leak", leak); assert leak < 1e-4
print("OK")
