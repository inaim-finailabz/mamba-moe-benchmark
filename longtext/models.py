"""
Five language-model architectures behind one interface, pure PyTorch (runs on CUDA, MPS or CPU).

  transformer      attention + dense MLP in every layer             (GPT baseline)
  mamba            Mamba-2 (SSD) + dense MLP in every layer          (pure SSM)
  moe_transformer  attention + MoE in every layer                    (Mixtral-style)
  moe_mamba        Mamba-2 + MoE in every layer                      (MoE-Mamba / BlackMamba-style)
  moe_swa          sliding-window attention + MoE in every layer  (Mixtral-v0.1-style)
  light_hybrid     Mamba-2 with attention in 1 layer of 4, dense MLP in every layer (no MoE)
  hybrid           Mamba-2 with attention in 1 layer of 4, MoE in every layer  (Jamba-style)

Every layer is: x += mixer(norm(x)); x += channel_mixer(norm(x)).
The MoE is compute-matched to the dense MLP: 8 experts of hidden 2d, top-2 routing,
so active FFN FLOPs equal one dense MLP of hidden 4d, while total FFN params are 4x.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Config:
    arch: str = "transformer"
    vocab: int = 256            # byte-level
    d: int = 256
    n_layer: int = 8
    n_head: int = 8             # attention heads
    rope_frac: float = 1.0      # share of each head that RoPE rotates; the rest matches purely by content
    kv_heads: int = 0           # grouped-query attention: number of KV heads (0 = n_head)
    ssm: int = 2                # 2 = Mamba-2, 3 = Mamba-3 (SISO)
    attn_conv: int = 0          # causal depthwise conv of this width before attention (0 = none)
    ctx: int = 512
    # Mamba-2
    expand: int = 2
    headdim: int = 32
    d_state: int = 64
    d_conv: int = 4
    chunk: int = 64
    # MoE
    n_exp: int = 8
    top_k: int = 2
    aux_coef: float = 0.01
    capacity: float = 1.25      # expert buffer = capacity * N * top_k / n_exp tokens
    window: int = 0             # sliding-window attention span (0 = full causal attention)
    attn_every: int = 4         # hybrid: attention layer at index i where i % attn_every == attn_every//2


SIZES = {
    # proxy scale actually run on a laptop
    "tiny": dict(d=256, n_layer=8, n_head=8),
    # ~0.25B-total-parameter scale (for a GPU box; MoE variants are ~0.25B total / ~0.1B active)
    "250m": dict(d=768, n_layer=12, n_head=12, ctx=1024),
    # GPU-box scale: ~40M active params, MoE variants ~0.12B total
    "gpu": dict(d=512, n_layer=12, n_head=8, ctx=1024),
}


def layer_kinds(cfg: Config):
    """Return [(mixer, ffn)] per layer."""
    out = []
    for i in range(cfg.n_layer):
        if cfg.arch == "transformer":
            out.append(("attn", "mlp"))
        elif cfg.arch == "mamba":
            out.append(("mamba", "mlp"))
        elif cfg.arch == "moe_transformer":
            out.append(("attn", "moe"))
        elif cfg.arch == "moe_mamba":
            out.append(("mamba", "moe"))
        elif cfg.arch == "moe_swa":
            out.append(("swa", "moe"))
        elif cfg.arch in ("hybrid", "light_hybrid"):
            mixer = "attn" if i % cfg.attn_every == cfg.attn_every // 2 else "mamba"
            out.append((mixer, "moe" if cfg.arch == "hybrid" else "mlp"))
        else:
            raise ValueError(cfg.arch)
    return out


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


# ----------------------------------------------------------------------------- attention
def rope(x, pos):
    # x: (B, H, T, Dh); pos: (T,)
    dh = x.size(-1)
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float64) / dh))
    ang = pos.double()[:, None] * inv[None]                  # float64: float32 drifts past ~100K tokens
    cos, sin = ang.cos().float(), ang.sin().float()
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


def to_int8(x):
    """Symmetric int8 with one fp16 scale per token and head."""
    sc = (x.abs().amax(-1, keepdim=True).float() / 127).clamp_min(1e-6).half()
    return (x.float() / sc.float()).round().clamp(-127, 127).to(torch.int8), sc


def from_int8(x, sc):
    return x.float() * sc.float()


class Attention(nn.Module):
    def __init__(self, cfg: Config, window: int = 0):
        super().__init__()
        self.window = window
        self.h, self.kh = cfg.n_head, cfg.kv_heads or cfg.n_head
        assert self.h % self.kh == 0
        self.dh = cfg.d // cfg.n_head
        self.rd = 2 * int(self.dh * cfg.rope_frac / 2)         # dims rotated by RoPE
        self.cache_bits = 32                                   # 8 = int8 keys and values (inference only)
        if self.kh == self.h:
            self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=False)
        else:
            self.q = nn.Linear(cfg.d, cfg.d, bias=False)
            self.kv = nn.Linear(cfg.d, 2 * self.kh * self.dh, bias=False)
        self.out = nn.Linear(cfg.d, cfg.d, bias=False)
        self.cw = cfg.attn_conv
        if self.cw:
            self.sc = nn.Conv1d(cfg.d, cfg.d, self.cw, groups=cfg.d, padding=self.cw - 1)

    def pos(self, x, p):
        return rope(x, p) if self.rd == self.dh else torch.cat([rope(x[..., :self.rd], p).to(x.dtype), x[..., self.rd:]], -1)

    def project(self, x):
        B, T, D = x.shape
        if self.kh == self.h:
            return self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.kh, self.dh).permute(2, 0, 3, 1, 4)
        return q, k, v

    def share(self, x):                                       # repeat shared KV heads for each query head
        return x if self.kh == self.h else x.repeat_interleave(self.h // self.kh, 1)

    def forward(self, x):
        B, T, D = x.shape
        if self.cw:
            x = x + self.sc(x.transpose(1, 2))[..., :T].transpose(1, 2)
        q, k, v = self.project(x)
        pos = torch.arange(T, device=x.device)
        q, k = self.pos(q, pos), self.pos(k, pos)
        if self.cache_bits == 8 and not self.training:         # what a reader of the int8 cache would see
            k, v = from_int8(*to_int8(k)).to(k.dtype), from_int8(*to_int8(v)).to(v.dtype)
        k, v = self.share(k), self.share(v)
        if self.window and self.window < T:
            i = torch.arange(T, device=x.device)
            mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, D))

    # --- recurrent decoding with a KV cache (grows with context) ---
    def init_cache(self, B, max_len, device):
        c = self.init_kv(B, max_len, device)
        if self.cw:
            c["conv"] = torch.zeros(B, self.sc.in_channels, self.cw, device=device)
        return c

    def init_kv(self, B, max_len, device):
        if self.window:                                       # ring buffer: memory capped at `window` tokens
            max_len = min(max_len, self.window)
        if self.cache_bits == 8:
            z = torch.zeros(B, self.kh, max_len, self.dh, device=device, dtype=torch.int8)
            s = torch.zeros(B, self.kh, max_len, 1, device=device, dtype=torch.float16)
            return {"k": z, "v": z.clone(), "ks": s, "vs": s.clone(), "t": 0}
        z = torch.zeros(B, self.kh, max_len, self.dh, device=device)
        return {"k": z, "v": z.clone(), "t": 0}

    def read(self, x, cache):
        """Read a piece of T tokens on top of the cache. Same result as T step() calls."""
        B, T, D = x.shape
        assert not self.window
        if self.cw:
            h = torch.cat([cache["conv"][..., 1:].to(x.dtype), x.transpose(1, 2)], -1)
            cache["conv"] = h[..., -self.cw:].float()
            x = x + F.conv1d(h, self.sc.weight, self.sc.bias, groups=D).transpose(1, 2)
        q, k, v = self.project(x)
        t = cache["t"]; e = t + T
        assert e <= cache["k"].size(2), "cache too small"
        pos = torch.arange(t, e, device=x.device)
        q, k = self.pos(q, pos), self.pos(k, pos)
        for n_, val in (("k", k), ("v", v)):
            if self.cache_bits == 8:
                val, sc = to_int8(val)
                cache[n_ + "s"][:, :, t:e] = sc
            cache[n_][:, :, t:e] = val
        cache["t"] = e
        K, V = cache["k"][:, :, :e], cache["v"][:, :, :e]
        if self.cache_bits == 8:
            K, V = from_int8(K, cache["ks"][:, :, :e]), from_int8(V, cache["vs"][:, :, :e])
        K, V = K.to(q.dtype), V.to(q.dtype)
        mask = torch.arange(e, device=x.device)[None] <= pos[:, None]
        y = F.scaled_dot_product_attention(q, self.share(K), self.share(V).to(q.dtype), attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T, D))

    def step(self, x, cache):
        B, _, D = x.shape
        if self.cw:
            cache["conv"] = torch.cat([cache["conv"][..., 1:], x.transpose(1, 2)], -1)
            x = x + ((cache["conv"] * self.sc.weight[:, 0]).sum(-1) + self.sc.bias)[:, None]
        q, k, v = self.project(x)
        t = cache["t"]
        pos = torch.tensor([t], device=x.device)
        q, k = self.pos(q, pos), self.pos(k, pos)
        slot = t % cache["k"].size(2)                         # keys carry RoPE, so slot order doesn't matter
        for n_, val in (("k", k), ("v", v)):
            if self.cache_bits == 8:
                val, sc = to_int8(val)
                cache[n_ + "s"][:, :, slot] = sc[:, :, 0]
            cache[n_][:, :, slot] = val[:, :, 0]
        cache["t"] = t + 1
        n = min(t + 1, cache["k"].size(2))
        K, V = cache["k"][:, :, :n], cache["v"][:, :, :n]
        if self.cache_bits == 8:
            K, V = (from_int8(c, cache[s][:, :, :n]).to(q.dtype) for c, s in ((K, "ks"), (V, "vs")))
        y = F.scaled_dot_product_attention(q, self.share(K).to(q.dtype), self.share(V).to(q.dtype))
        return self.out(y.transpose(1, 2).reshape(B, 1, D))


# ----------------------------------------------------------------------------- Mamba-2 (SSD)
def segsum(x):
    """x: (..., T) -> (..., T, T) with out[i, j] = sum(x[j+1..i]) for j <= i, -inf above diagonal."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)                     # (..., T, T): x[..., i, j] = x_i
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~mask, 0)
    xs = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), 0)
    return xs.masked_fill(~mask, float("-inf"))


def ssd(x, A, B, C, chunk, init=None):
    """Chunked state-space-duality scan (Mamba-2), all matmuls, no custom kernels.
    x: (b, l, h, p)  A: (b, l, h)  B, C: (b, l, h, n). Returns y (b, l, h, p), final state (b, h, p, n)."""
    b, l, h, p = x.shape
    c = l // chunk
    x = x.view(b, c, chunk, h, p)
    B = B.view(b, c, chunk, h, -1)
    C = C.view(b, c, chunk, h, -1)
    A = A.view(b, c, chunk, h).permute(0, 3, 1, 2)          # (b, h, c, L)
    A_cs = torch.cumsum(A, -1)

    # 1. intra-chunk (diagonal blocks): quadratic, attention-like
    Lmat = torch.exp(segsum(A))                              # (b, h, c, L, L)
    CB = torch.einsum("bclhn,bcshn->bhcls", C, B)
    Y_diag = torch.einsum("bhcls,bcshp->bclhp", CB * Lmat, x)

    # 2. state at the end of each chunk
    decay = torch.exp(A_cs[..., -1:] - A_cs)                 # (b, h, c, L)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay, x)

    # 3. pass states between chunks (linear recurrence over c chunks)
    states = torch.cat([torch.zeros_like(states[:, :1]) if init is None else init[:, None], states], 1)
    decay_chunk = torch.exp(segsum(F.pad(A_cs[..., -1], (1, 0))))   # (b, h, c+1, c+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final = new_states[:, :-1], new_states[:, -1]

    # 4. state -> output within each chunk
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(A_cs))
    return (Y_diag + Y_off).reshape(b, l, h, p), final


class Mamba2(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        di = cfg.expand * cfg.d
        self.di, self.nh, self.n = di, di // cfg.headdim, cfg.d_state
        self.conv_dim = di + 2 * cfg.d_state
        self.in_proj = nn.Linear(cfg.d, 2 * di + 2 * cfg.d_state + self.nh, bias=False)
        self.conv = nn.Conv1d(self.conv_dim, self.conv_dim, cfg.d_conv, groups=self.conv_dim, padding=cfg.d_conv - 1)
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.exp(torch.empty(self.nh).uniform_(math.log(1e-3), math.log(1e-1))))))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nh).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.nh))
        self.norm = RMSNorm(di)
        self.out_proj = nn.Linear(di, cfg.d, bias=False)

    def _split(self, zxbcdt):
        di, n = self.di, self.n
        return zxbcdt.split([di, self.conv_dim, self.nh], -1)

    def _ssm_inputs(self, xBC, dt):
        di, n, nh, p = self.di, self.n, self.nh, self.cfg.headdim
        x, Bm, Cm = xBC.split([di, n, n], -1)
        dt = F.softplus(dt + self.dt_bias)                   # (..., nh)
        A = -torch.exp(self.A_log)
        return x, Bm, Cm, dt, A

    def forward(self, u):
        Bsz, T, _ = u.shape
        z, xBC, dt = self._split(self.in_proj(u))
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :T].transpose(1, 2))
        x, Bm, Cm, dt, A = self._ssm_inputs(xBC, dt)
        pad = (-T) % self.cfg.chunk
        x = x.view(Bsz, T, self.nh, -1)
        Bh = Bm[:, :, None].expand(Bsz, T, self.nh, self.n)
        Ch = Cm[:, :, None].expand(Bsz, T, self.nh, self.n)
        args = [x * dt[..., None], A * dt, Bh, Ch]
        if pad:
            args = [F.pad(a, (0, 0) * (a.dim() - 2) + (0, pad)) for a in args]
        with torch.autocast(u.device.type, enabled=False):    # the scan's exp/cumsum need fp32
            y, _ = ssd(*[a.float() for a in args], self.cfg.chunk)
        y = y.to(x.dtype)
        y = y[:, :T] + x * self.D[:, None]
        y = self.norm(y.reshape(Bsz, T, self.di) * F.silu(z))
        return self.out_proj(y)

    # --- recurrent decoding: constant-size state regardless of context length ---
    def init_cache(self, B, max_len, device):
        return {"conv": torch.zeros(B, self.conv_dim, self.cfg.d_conv, device=device),
                "ssm": torch.zeros(B, self.nh, self.cfg.headdim, self.n, device=device)}

    def read(self, u, cache):
        Bsz, T, _ = u.shape
        z, xBC, dt = self._split(self.in_proj(u))
        h = torch.cat([cache["conv"][..., 1:].to(xBC.dtype), xBC.transpose(1, 2)], -1)
        cache["conv"] = h[..., -self.cfg.d_conv:].float()
        xBC = F.silu(F.conv1d(h, self.conv.weight, self.conv.bias, groups=self.conv_dim).transpose(1, 2))
        x, Bm, Cm, dt, A = self._ssm_inputs(xBC, dt)
        x = x.view(Bsz, T, self.nh, -1)
        args = [x * dt[..., None], A * dt, Bm[:, :, None].expand(Bsz, T, self.nh, self.n), Cm[:, :, None].expand(Bsz, T, self.nh, self.n)]
        pad = (-T) % self.cfg.chunk
        if pad:                                               # padding has decay 1 and input 0: state unchanged
            args = [F.pad(a, (0, 0) * (a.dim() - 2) + (0, pad)) for a in args]
        with torch.autocast(u.device.type, enabled=False):
            y, cache["ssm"] = ssd(*[a.float() for a in args], self.cfg.chunk, cache["ssm"])
        y = y.to(x.dtype)[:, :T] + x * self.D[:, None]
        return self.out_proj(self.norm(y.reshape(Bsz, T, self.di) * F.silu(z)))

    def step(self, u, cache):
        Bsz = u.size(0)
        z, xBC, dt = self._split(self.in_proj(u[:, 0]))
        cache["conv"] = torch.roll(cache["conv"], -1, -1)
        cache["conv"][..., -1] = xBC
        xBC = F.silu((cache["conv"] * self.conv.weight[:, 0]).sum(-1) + self.conv.bias)
        x, Bm, Cm, dt, A = self._ssm_inputs(xBC, dt)
        x = x.view(Bsz, self.nh, -1)
        dA = torch.exp(dt * A)                                # (B, nh)
        cache["ssm"] = cache["ssm"] * dA[..., None, None] + (dt[..., None] * x)[..., None] * Bm[:, None, None]
        y = (cache["ssm"] @ Cm[:, None, :, None]).squeeze(-1) + x * self.D[:, None]
        y = self.norm(y.reshape(Bsz, self.di) * F.silu(z))
        return self.out_proj(y)[:, None]


def wrap(ang):
    """Running angle in [0, 2 pi), summed in float64 so it stays exact over long texts."""
    return torch.remainder(ang.double().cumsum(1), 2 * math.pi).float()


class Mamba3(nn.Module):
    """Mamba-3 SISO: input-dependent decay, trapezoidal update, rotating (complex) state, no conv.
    Pure PyTorch port of state-spaces/mamba mamba3.py (rope_fraction 0.5, no out-proj norm, no MIMO)."""

    def __init__(self, cfg: Config):
        super().__init__()
        di = cfg.expand * cfg.d
        self.di, self.p, self.nh, self.n, self.chunk = di, cfg.headdim, di // cfg.headdim, cfg.d_state, cfg.chunk
        self.na = (cfg.d_state // 2) // 2
        self.in_proj = nn.Linear(cfg.d, 2 * di + 2 * self.n + 3 * self.nh + self.na, bias=False)
        dt = torch.exp(torch.empty(self.nh).uniform_(math.log(1e-3), math.log(1e-1)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(dt)))
        self.B_bias = nn.Parameter(torch.ones(self.nh, 1, self.n))
        self.C_bias = nn.Parameter(torch.ones(self.nh, 1, self.n))
        self.B_norm, self.C_norm = RMSNorm(self.n), RMSNorm(self.n)
        self.D = nn.Parameter(torch.ones(self.nh))
        self.out_proj = nn.Linear(di, cfg.d, bias=False)

    def inputs(self, u):                                      # u: (b, t, d)
        b, t, _ = u.shape
        z, x, B, C, dt, A, trap, ang = self.in_proj(u).float().split(
            [self.di, self.di, self.n, self.n, self.nh, self.nh, self.nh, self.na], -1)
        A = -(A.clamp_min(0) + 1 / (1 - A.clamp_max(0))).clamp_min(1e-4)
        dt = F.softplus(dt + self.dt_bias)
        ang = torch.tanh(ang)[:, :, None] * math.pi * dt[..., None]          # (b, t, h, na)
        B = self.B_norm(B)[:, :, None] + self.B_bias[:, 0]
        C = self.C_norm(C)[:, :, None] + self.C_bias[:, 0]
        return z, x.view(b, t, self.nh, self.p), B, C, dt, A * dt, torch.sigmoid(trap), ang

    def rot(self, x, ang):
        c, s = ang.cos(), ang.sin()
        a, b = x[..., :2 * self.na:2], x[..., 1:2 * self.na:2]
        return torch.cat([torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2), x[..., 2 * self.na:]], -1)

    def forward(self, u):
        b, T, _ = u.shape
        with torch.autocast(u.device.type, enabled=False):
            z, x, B, C, dt, Adt, trap, ang = self.inputs(u.float())
            ang = wrap(ang)
            B, C = self.rot(B, ang), self.rot(C, ang)
            # s_t = a_t s_(t-1) + a_t (1-trap_t) dt_t k_(t-1) v_(t-1) + trap_t dt_t k_t v_t
            # so token j carries trap_j dt_j + (1-trap_(j+1)) dt_(j+1) at every later step, and only the first part at j
            late = F.pad(((1 - trap) * dt)[:, 1:], (0, 0, 0, 1))
            coef = trap * dt + late
            pad = (-T) % self.chunk
            args = [x * coef[..., None], Adt, B, C]
            if pad:
                args = [F.pad(a, (0, 0) * (a.dim() - 2) + (0, pad)) for a in args]
            y, _ = ssd(*args, self.chunk)
            y = y[:, :T] - (B * C).sum(-1, keepdim=True) * late[..., None] * x + x * self.D[:, None]
            y = y.reshape(b, T, self.di) * F.silu(z)
        return self.out_proj(y.to(u.dtype))

    def init_cache(self, B, max_len, device):
        z = lambda *s: torch.zeros(B, *s, device=device)
        return {"ssm": z(self.nh, self.p, self.n), "k": z(self.nh, self.n), "v": z(self.nh, self.p), "ang": z(self.nh, self.na)}

    def read(self, u, c):
        b, T, _ = u.shape
        with torch.autocast(u.device.type, enabled=False):
            z, x, B, C, dt, Adt, trap, ang = self.inputs(u.float())
            ang = torch.remainder(c["ang"][:, None] + wrap(ang), 2 * math.pi)
            B, C = self.rot(B, ang), self.rot(C, ang)
            # the previous piece's last token had no "late" part yet: add it to the state carried in
            init = c["ssm"] + ((1 - trap) * dt)[:, 0, :, None, None] * c["v"][..., None] * c["k"][:, :, None]
            late = F.pad(((1 - trap) * dt)[:, 1:], (0, 0, 0, 1))
            args = [x * (trap * dt + late)[..., None], Adt, B, C]
            pad = (-T) % self.chunk
            if pad:
                args = [F.pad(a, (0, 0) * (a.dim() - 2) + (0, pad)) for a in args]
            y, c["ssm"] = ssd(*args, self.chunk, init)
            c["k"], c["v"], c["ang"] = B[:, -1].clone(), x[:, -1].clone(), ang[:, -1].clone()
            y = y[:, :T] - (B * C).sum(-1, keepdim=True) * late[..., None] * x + x * self.D[:, None]
            y = y.reshape(b, T, self.di) * F.silu(z)
        return self.out_proj(y.to(u.dtype))

    def step(self, u, c):
        z, x, B, C, dt, Adt, trap, ang = (t[:, 0] for t in self.inputs(u.float()))
        c["ang"] = torch.remainder(c["ang"] + ang, 2 * math.pi)
        B, C = self.rot(B, c["ang"]), self.rot(C, c["ang"])
        outer = lambda v, k, w: w[..., None, None] * v[..., None] * k[:, :, None]
        a = Adt.exp()
        c["ssm"] = a[..., None, None] * c["ssm"] + outer(c["v"], c["k"], a * (1 - trap) * dt) + outer(x, B, trap * dt)
        c["k"], c["v"] = B, x
        y = (c["ssm"] @ C[..., None]).squeeze(-1) + x * self.D[:, None]
        return self.out_proj(y.reshape(u.size(0), self.di) * F.silu(z))[:, None]


# ----------------------------------------------------------------------------- channel mixers
class MLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.fc = nn.Linear(d, hidden, bias=False)
        self.proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class MoE(nn.Module):
    """Top-k token-choice MoE with a Switch-style load-balancing loss."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        hidden = 4 * cfg.d * 1 // cfg.top_k                  # compute-matched to a 4d dense MLP
        self.router = nn.Linear(cfg.d, cfg.n_exp, bias=False)
        self.w1 = nn.Parameter(torch.randn(cfg.n_exp, cfg.d, hidden) * cfg.d ** -0.5)
        self.w2 = nn.Parameter(torch.randn(cfg.n_exp, hidden, cfg.d) * hidden ** -0.5)
        self.aux = torch.zeros(())
        self.load = torch.zeros(cfg.n_exp)

    def forward(self, x):
        shp = x.shape
        x = x.reshape(-1, shp[-1])
        probs = F.softmax(self.router(x).float(), -1)
        topv, topi = probs.topk(self.cfg.top_k, -1)
        topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)
        # load balancing: n_exp * sum_e (fraction of tokens routed to e) * (mean router prob of e)
        frac = F.one_hot(topi, self.cfg.n_exp).float().sum((0, 1)) / topi.numel()
        self.aux = self.cfg.n_exp * (frac * probs.mean(0)).sum()
        self.load = frac.detach()
        # sync-free capacity dispatch: each expert gets a fixed buffer of C slots, overflow tokens are dropped.
        # Only in training: at test time no token is dropped (C = N), so reading a whole text gives the same
        # result as generating it one token at a time, where a single token can never overflow.
        N, k, E = x.size(0), self.cfg.top_k, self.cfg.n_exp
        C = max(4, int(self.cfg.capacity * N * k / E)) if self.training else N
        e_idx = topi.reshape(-1)                                       # (N*k,)
        oh = F.one_hot(e_idx, E)
        pos = ((torch.cumsum(oh, 0) - 1) * oh).sum(-1)                 # rank of this token inside its expert
        keep = pos < C
        slot = torch.where(keep, e_idx * C + pos, torch.full_like(pos, E * C))
        x_rep = x.repeat_interleave(k, 0)
        buf = torch.zeros(E * C + 1, x.size(1), device=x.device, dtype=x.dtype).index_add(0, slot, x_rep)
        h = F.gelu(torch.bmm(buf[:-1].view(E, C, -1), self.w1))
        h = torch.bmm(h, self.w2).reshape(E * C, -1)
        h = torch.cat([h, torch.zeros_like(h[:1])], 0)
        out = (h[slot] * (topv.reshape(-1, 1) * keep[:, None])).view(N, k, -1).sum(1)
        return out.view(shp)


# ----------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cfg, mixer, ffn):
        super().__init__()
        self.kind = (mixer, ffn)
        self.n1, self.n2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.mixer = (Attention(cfg) if mixer == "attn" else
                      Attention(cfg, window=cfg.window or cfg.ctx // 4) if mixer == "swa" else
                      Mamba3(cfg) if cfg.ssm == 3 else Mamba2(cfg))
        self.ffn = MoE(cfg) if ffn == "moe" else MLP(cfg.d, 4 * cfg.d)

    def forward(self, x):
        x = x + self.mixer(self.n1(x))
        return x + self.ffn(self.n2(x))

    def read(self, x, cache):
        x = x + self.mixer.read(self.n1(x), cache)
        return x + self.ffn(self.n2(x))

    def step(self, x, cache):
        x = x + self.mixer.step(self.n1(x), cache)
        return x + self.ffn(self.n2(x))


class LM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.ckpt = False                                     # recompute layers in backward: less memory, slower
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg, m, f) for m, f in layer_kinds(cfg))
        self.norm = RMSNorm(cfg.d)
        self.head = nn.Linear(cfg.d, cfg.vocab, bias=False)
        self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)
        for n, p in self.named_parameters():
            if p.dim() == 2 and "emb" not in n and "router" not in n:
                nn.init.normal_(p, std=0.02)
            if n.endswith(("out.weight", "out_proj.weight", "proj.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def forward(self, idx, targets=None, pick=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = checkpoint(b, x, use_reentrant=False) if self.ckpt and self.training else b(x)
        if pick is not None:                                  # logits only where asked: long texts have few answers
            return self.head(self.norm(x[pick]))
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        aux = sum((b.ffn.aux for b in self.blocks if isinstance(b.ffn, MoE)), torch.zeros((), device=idx.device))
        return logits, loss, aux

    def set_cache_bits(self, bits):
        for b in self.blocks:
            if isinstance(b.mixer, Attention): b.mixer.cache_bits = bits

    def init_cache(self, B, max_len, device):
        return [b.mixer.init_cache(B, max_len, device) for b in self.blocks]

    @torch.no_grad()
    def read(self, idx, cache, piece=1024, keep=0):
        """Chunked reading: feed idx (B, T) in pieces, carrying the cache. Returns logits of the last `keep` tokens."""
        out, T = [], idx.size(1)
        for s in range(0, T, piece):
            x = self.emb(idx[:, s:s + piece])
            for b, c in zip(self.blocks, cache):
                x = b.read(x, c)
            n = min(x.size(1), s + x.size(1) - (T - keep))
            if n > 0:
                out.append(self.head(self.norm(x[:, -n:])))
        return torch.cat(out, 1) if out else None

    @torch.no_grad()
    def step(self, tok, cache):
        x = self.emb(tok)
        for b, c in zip(self.blocks, cache):
            x = b.step(x, c)
        return self.head(self.norm(x))

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        inactive = 0
        for b in self.blocks:
            if isinstance(b.ffn, MoE):
                per_exp = b.ffn.w1[0].numel() + b.ffn.w2[0].numel()
                inactive += per_exp * (self.cfg.n_exp - self.cfg.top_k)
        return total, total - inactive


def cache_bytes(cache):
    n = 0
    for c in cache:
        for v in c.values():
            if torch.is_tensor(v):
                n += v.numel() * v.element_size()
    return n
