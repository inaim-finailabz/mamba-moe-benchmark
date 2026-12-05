"""Multi-query associative recall (MQAR): can the model look back exactly?

Each sequence:  k1 v1 k2 v2 ... k32 v32 | random filler ... | q1 a1 q2 a2 ... q32 a32
Keys and values are re-drawn for every sequence, so the only way to answer a query is
to find its key earlier in the context and copy the value that followed it. The filler
pushes the key/value pairs further back as the sequence length grows.

Default vocab (256): keys 0-99, values 100-199, filler 200-255. Loss and accuracy count only
the answer positions.

  python recall.py --arch hybrid --len 1024 --out results_recall
"""
import argparse, dataclasses, json, math, os, time
import torch, torch.nn.functional as F
from models import LM, Config, MoE, Attention, cache_bytes

ap = argparse.ArgumentParser()
ap.add_argument("--arch", required=True)
ap.add_argument("--len", type=int, default=1024)
ap.add_argument("--n_kv", type=int, default=32)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--d", type=int, default=128)
ap.add_argument("--n_layer", type=int, default=4)
ap.add_argument("--curriculum", action="store_true")  # no filler for 20% of steps, then grow to full length by 70%
ap.add_argument("--init", default="repo", choices=["repo", "default"])  # default = PyTorch Linear init
ap.add_argument("--eval_lens", default="", help="extra test lengths, e.g. 4096 for a model trained at 1024")
ap.add_argument("--kv_curriculum", action="store_true")  # also grow the number of facts, from 2 to n_kv by 50% of steps
ap.add_argument("--n_keys", type=int, default=100)
ap.add_argument("--n_vals", type=int, default=100)
ap.add_argument("--n_fill", type=int, default=56)
ap.add_argument("--rope_frac", type=float, default=1.0)
ap.add_argument("--n_head", type=int, default=4)
ap.add_argument("--shift", action="store_true")  # facts start at a random place instead of token 0
ap.add_argument("--ssm", type=int, default=2, choices=[2, 3, 4])   # 4 = Gated DeltaNet
ap.add_argument("--d_state", type=int, default=64)
ap.add_argument("--attn_conv", type=int, default=0)
ap.add_argument("--attn_every", type=int, default=4)
ap.add_argument("--kv_heads", type=int, default=0)
ap.add_argument("--expand", type=int, default=2)                    # width of Mamba / DeltaNet layers = expand * d
ap.add_argument("--save_weights", action="store_true")                # also save the trained model next to its results
ap.add_argument("--convert_from", default="")                         # start from a saved Transformer (see convert.py)
ap.add_argument("--teacher", default="")                              # learn from a saved model: match its signal after every layer
ap.add_argument("--kd", type=float, default=1.0)                      # weight of that matching loss
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results_recall")
a = ap.parse_args()

dev = os.environ.get("RECALL_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(a.seed)
L, NKV, NK, NV = a.len, a.n_kv, a.n_keys, a.n_vals
VOCAB = NK + NV + a.n_fill                                                       # keys | values | filler
assert L >= 4 * NKV and NKV <= NK


def batch(B, g=None, L=L, n=NKV):
    keys = torch.rand(B, NK, device=dev, generator=g).argsort(1)[:, :n]          # distinct keys
    vals = torch.randint(NK, NK + NV, (B, n), device=dev, generator=g)
    x = torch.randint(NK + NV, VOCAB, (B, L), device=dev, generator=g)           # filler
    o = int(torch.randint(0, L - 4 * n + 1, (1,), device=dev, generator=g)) if a.shift else 0
    x[:, o:o + 2 * n:2], x[:, o + 1:o + 2 * n:2] = keys, vals
    order = torch.rand(B, n, device=dev, generator=g).argsort(1)                 # queries in random order
    q0 = L - 2 * n
    x[:, q0::2] = keys.gather(1, order)
    x[:, q0 + 1::2] = vals.gather(1, order)
    inp, tgt = x[:, :-1].clone(), x[:, 1:]
    # Hide the answers from the input. If they are visible, a model can cross off used values
    # and score H_n/n (34% for n=8) without ever matching a key.
    inp[:, q0 + 1::2] = torch.randint(NK + NV, VOCAB, inp[:, q0 + 1::2].shape, device=dev, generator=g)
    mask = torch.zeros_like(tgt, dtype=torch.bool)
    mask[:, q0::2] = True                                                        # predict a_i from q_i
    return inp, tgt, mask


cfg = Config(arch=a.arch, d=a.d, n_layer=a.n_layer, n_head=a.n_head, rope_frac=a.rope_frac, kv_heads=a.kv_heads, attn_conv=a.attn_conv, ssm=a.ssm, d_state=a.d_state, expand=a.expand, attn_every=a.attn_every, ctx=L, vocab=VOCAB)
name = a.arch + (f"_kvh{a.kv_heads}" if a.kv_heads else "") + (f"_conv{a.attn_conv}" if a.attn_conv else "") + ("_gdn" + (f"s{a.d_state}" if a.d_state != 64 else "") if a.ssm == 4 else "") + (f"_e{a.expand}" if a.expand != 2 else "") + (f"_m{a.ssm}s{a.d_state}" if a.ssm != 4 and (a.ssm, a.d_state) != (2, 64) else "") + (f"_ae{a.attn_every}" if a.attn_every != 4 else "")
m = LM(cfg).to(dev)
if a.init == "default":
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear) and mod is not m.head: mod.reset_parameters()
if a.convert_from:
    from convert import attn_to_hybrid
    copied = attn_to_hybrid(torch.load(a.convert_from, map_location=dev), m)
    name += "_cvt"; print(f"started from {a.convert_from}: {len(copied)} tensors copied")
teacher, hs, ht = None, [], []
if a.teacher:
    ck = torch.load(a.teacher, map_location=dev)
    teacher = LM(Config(**ck["cfg"])).to(dev).eval(); teacher.load_state_dict(ck["model"])
    teacher.requires_grad_(False)
    for b in m.blocks: b.register_forward_hook(lambda mod, i, o: hs.append(o))
    for b in teacher.blocks: b.register_forward_hook(lambda mod, i, o: ht.append(o))
    name += "_kd"
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)


def run(inp):
    hs.clear()
    with amp:
        out = m(inp)
    aux = sum((b.ffn.aux for b in m.blocks if isinstance(b.ffn, MoE)), torch.zeros((), device=dev))
    return out.float(), aux


@torch.no_grad()
def evaluate(n=8, L=L):
    m.eval(); g = torch.Generator(device=dev).manual_seed(1234); hit = tot = 0
    for _ in range(n):
        for _ in range(a.accum):
            inp, tgt, mask = batch(a.batch // a.accum, g, L)
            logits, _ = run(inp)
            hit += (logits.argmax(-1)[mask] == tgt[mask]).sum().item(); tot += mask.sum().item()
    m.train(); return hit / tot


curve, t0 = [], time.time()
step_t = 0.0
for step in range(a.steps):
    if dev == "cuda" and (step < 60): torch.cuda.synchronize()
    ts = time.time()
    lr = a.lr * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
    for gp in opt.param_groups: gp["lr"] = lr
    cur, n = L, NKV
    if a.kv_curriculum:  # facts: half the steps use the current limit, half a random smaller number
        nlim = 2 + int((NKV - 2) * min(1, max(0, (step / a.steps - 0.1) / 0.4)))
        n = nlim if torch.rand(()) < 0.5 else int(torch.randint(1, nlim + 1, (1,)))
    if a.curriculum:  # sample a length between "no filler" and a limit that grows to L
        lim = 4 * n + int((L - 4 * n) * min(1, max(0, (step / a.steps - 0.2) / 0.5)))
        cur = 2 * int(torch.randint(2 * n, lim // 2 + 1, (1,)))
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        inp, tgt, mask = batch(a.batch // a.accum, L=cur, n=n)
        logits, aux = run(inp)
        loss = F.cross_entropy(logits[mask], tgt[mask]) + cfg.aux_coef * aux
        if teacher is not None:   # match the teacher's signal after every layer, scaled by its size
            ht.clear()
            with torch.no_grad(), amp:
                teacher(inp)
            loss = loss + a.kd * sum(F.mse_loss(x.float(), y.float()) / y.float().pow(2).mean() for x, y in zip(hs, ht)) / len(ht)
        (loss / a.accum).backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if dev == "cuda" and step < 60: torch.cuda.synchronize()
    if 10 <= step < 60: step_t += (time.time() - ts) / 50
    if step % 250 == 0 or step == a.steps - 1:
        acc = evaluate(2)
        curve.append((step, loss.item(), acc))
        print(f"{a.arch} L={L} step {step:5d} loss {loss.item():.3f} acc {acc:.3f}", flush=True)

acc = evaluate()
peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None
acc_by_len = {str(L): acc}
for l in [int(v) for v in a.eval_lens.split(",") if v]:
    acc_by_len[str(l)] = evaluate(L=l)
cache_mb = {32: {l: cache_bytes(m.init_cache(1, int(l), dev)) / 2**20 for l in acc_by_len}}   # one sequence
acc_8bit = None
if any(isinstance(b.mixer, Attention) for b in m.blocks):          # same weights, int8 keys and values
    m.set_cache_bits(8)
    acc_8bit = {l: evaluate(L=int(l)) for l in acc_by_len}
    cache_mb[8] = {l: cache_bytes(m.init_cache(1, int(l), dev)) / 2**20 for l in acc_by_len}
    m.set_cache_bits(32)
os.makedirs(a.out, exist_ok=True)
res = dict(arch=a.arch, name=name, expand=a.expand, convert_from=a.convert_from or None, teacher=a.teacher or None, kd=a.kd if a.teacher else None, kv_heads=a.kv_heads or a.n_head, ssm=a.ssm, d_state=a.d_state, attn_layers=[i for i, b in enumerate(m.blocks) if isinstance(b.mixer, Attention)], shift=a.shift, n_head=a.n_head, attn_conv=a.attn_conv, rope_frac=a.rope_frac, params=m.param_counts()[0], acc_8bit=acc_8bit, cache_mb=cache_mb, len=L, n_kv=NKV, d=a.d, n_layer=a.n_layer, steps=a.steps, seed=a.seed, init=a.init, curriculum=a.curriculum, kv_curriculum=a.kv_curriculum, n_keys=NK, n_vals=NV, batch=a.batch, accum=a.accum,
           window=(cfg.window or L // 4) if a.arch == "moe_swa" else None,
           accuracy=acc, acc_by_len=acc_by_len, step_time_s=step_t, peak_gb=peak, bag_baseline=1 / NKV, train_time_s=time.time() - t0, curve=curve, device=dev)
json.dump(res, open(f"{a.out}/{name}_L{L}.json", "w"), indent=1)
if a.save_weights:
    torch.save({"cfg": dataclasses.asdict(cfg), "model": m.state_dict()}, f"{a.out}/{name}_L{L}.pt")
print(f"DONE {a.arch} L={L} recall accuracy {acc:.3f}  ({time.time() - t0:.0f}s)")
