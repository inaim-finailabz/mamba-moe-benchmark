"""Train one architecture on byte-level TinyStories for a fixed token budget, write results/<arch>.json."""
import argparse, json, math, os, time
import numpy as np
import torch
from models import Config, LM, SIZES, MoE

p = argparse.ArgumentParser()
p.add_argument("--arch", required=True)
p.add_argument("--size", default="tiny")
p.add_argument("--tokens", type=float, default=6e6)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init", default="repo", choices=["repo", "default"], help="default = PyTorch init for Linear layers")
p.add_argument("--data", default="data/tinystories_valid.txt", help="training text; if --val is given this whole file is train")
p.add_argument("--val", default=None)
p.add_argument("--out", default="results")
p.add_argument("--window", type=int, default=0)
p.add_argument("--accum", type=int, default=1, help="split each batch into this many micro-batches (same math, less memory)")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(a.seed); np.random.seed(a.seed)
cfg = Config(arch=a.arch, window=a.window, **SIZES[a.size])
if a.val:
    train = np.memmap(a.data, dtype=np.uint8, mode="r")
    val = np.frombuffer(open(a.val, "rb").read(), dtype=np.uint8)
else:
    data = np.frombuffer(open(a.data, "rb").read(), dtype=np.uint8)
    split = int(len(data) * 0.95)
    train, val = data[:split], data[split:]
amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
if dev == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

def batch(src, B, T):
    ix = np.random.randint(0, len(src) - T - 1, B)
    x = torch.from_numpy(np.stack([src[i:i + T + 1] for i in ix]).astype(np.int64)).to(dev)
    return x[:, :-1], x[:, 1:]

model = LM(cfg).to(dev)
if a.init == "default":
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear) and mod is not model.head: mod.reset_parameters()
total, active = model.param_counts()
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0}], lr=a.lr, betas=(0.9, 0.95))
steps = int(a.tokens // (a.batch * cfg.ctx))
warm = max(1, steps // 20)
lr_at = lambda s: a.lr * min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))

@torch.no_grad()
def evaluate(n=40):
    model.eval()
    rng = np.random.RandomState(123)
    tot = 0.0
    for _ in range(n):
        ix = rng.randint(0, len(val) - cfg.ctx - 1, a.batch)
        x = torch.from_numpy(np.stack([val[i:i + cfg.ctx + 1] for i in ix]).astype(np.int64)).to(dev)
        with amp:
            tot += model(x[:, :-1], x[:, 1:])[1].item()
    model.train()
    return tot / n / math.log(2)                          # bits per byte

def sync():
    if dev == "mps": torch.mps.synchronize()
    elif dev == "cuda": torch.cuda.synchronize()

curve, t_train = [], 0.0
print(f"{a.arch}: total {total/1e6:.2f}M active {active/1e6:.2f}M, {steps} steps on {dev}", flush=True)
for s in range(steps):
    for g in opt.param_groups: g["lr"] = lr_at(s)
    x, y = batch(train, a.batch, cfg.ctx)
    sync(); t0 = time.time()
    tot_loss = 0.0
    for xm, ym in zip(x.chunk(a.accum), y.chunk(a.accum)):
        with amp:
            _, lm, aux = model(xm, ym)
        ((lm + cfg.aux_coef * aux) / a.accum).backward()
        tot_loss += lm.detach() / a.accum
    loss = tot_loss
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    sync(); t_train += time.time() - t0
    if s % 25 == 0 or s == steps - 1:
        curve.append({"step": s, "tokens": (s + 1) * a.batch * cfg.ctx, "bpb": loss.item() / math.log(2), "time": t_train})
    if s % 150 == 0 or s == steps - 1:
        print(f"  step {s:5d} train bpb {loss.item()/math.log(2):.3f}  {(s+1)*a.batch*cfg.ctx/t_train/1e3:.1f}k tok/s", flush=True)

val_bpb = evaluate()
loads = [b.ffn.load.tolist() for b in model.blocks if isinstance(b.ffn, MoE)]
# sample text
model.eval()
cache = model.init_cache(1, 400, dev)
prompt = b"Once upon a time"
tok = None
for c in prompt:
    with amp:
        logits = model.step(torch.tensor([[c]], device=dev), cache)
out = bytearray(prompt)
g = torch.Generator(device="cpu").manual_seed(0)
for _ in range(300):
    probs = torch.softmax(logits[0, -1].float().cpu() / 0.8, -1)
    nxt = torch.multinomial(probs, 1, generator=g).item()
    out.append(nxt)
    with amp:
        logits = model.step(torch.tensor([[nxt]], device=dev), cache)

os.makedirs(a.out, exist_ok=True)
res = dict(arch=a.arch, size=a.size, d=cfg.d, n_layer=cfg.n_layer, ctx=cfg.ctx, batch=a.batch, lr=a.lr, seed=a.seed, init=a.init,
           peak_mem_gb=(torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None), params_total=total, params_active=active, steps=steps,
           tokens=steps * a.batch * cfg.ctx, train_time_s=t_train, tok_per_s=steps * a.batch * cfg.ctx / t_train,
           val_bpb=val_bpb, curve=curve, expert_load=loads, sample=out.decode("utf-8", "replace"), device=dev)
json.dump(res, open(f"{a.out}/{a.arch}.json", "w"), indent=1)
print(f"  DONE val bpb {val_bpb:.4f}  time {t_train:.0f}s", flush=True)
