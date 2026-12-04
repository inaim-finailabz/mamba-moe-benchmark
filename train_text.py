"""Real-text benchmark: next-word quality, multi-token recall inside real passages, cache, memory, speed.
  python train_text.py --name hybrid_m3 --arch light_hybrid --ssm 3 --kv_heads 1
Resumes from its checkpoint. Batches keep tokens constant: lengths 1024/2048/4096 rotate."""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from tokenizers import Tokenizer
from models import Config, LM, MoE, Attention, cache_bytes
from textdata import RecallData
p = argparse.ArgumentParser()
p.add_argument("--name", required=True); p.add_argument("--arch", required=True)
p.add_argument("--ssm", type=int, default=3); p.add_argument("--d_state", type=int, default=64)
p.add_argument("--kv_heads", type=int, default=0); p.add_argument("--attn_conv", type=int, default=0)
p.add_argument("--attn_every", type=int, default=3)           # 12 layers: attention in layers 2, 5, 8, 11
p.add_argument("--d", type=int, default=512); p.add_argument("--n_layer", type=int, default=12)
p.add_argument("--tokens", type=float, default=200e6); p.add_argument("--btok", type=int, default=16384); p.add_argument("--micro", type=int, default=4096)
p.add_argument("--lr", type=float, default=6e-4); p.add_argument("--recall_frac", type=float, default=0.15)
p.add_argument("--seed", type=int, default=0); p.add_argument("--data", default="data_text"); p.add_argument("--out", default="results_text")
p.add_argument("--eval_rows", type=int, default=64); p.add_argument("--stop_after", type=int, default=0, help="timing only: stop after N steps, no files")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
amp = torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda")
tok = Tokenizer.from_file(a.data + "/tok.json"); V = tok.get_vocab_size()
mm = lambda n: np.memmap(f"{a.data}/{n}.bin", dtype=np.uint16, mode="r")
tr, va = {k: mm(k + "_train") for k in ("wiki", "book")}, {k: mm(k + "_val") for k in ("wiki", "book")}
LENS = [1024, 2048, 4096]; MAXF = {1024: 16, 2048: 32, 4096: 64}
torch.manual_seed(a.seed)
cfg = Config(arch=a.arch, vocab=V, d=a.d, n_layer=a.n_layer, n_head=8, kv_heads=a.kv_heads, attn_conv=a.attn_conv, attn_every=a.attn_every,
             ssm=a.ssm, d_state=a.d_state, ctx=4096)
m = LM(cfg)
for mod in m.modules():
    if isinstance(mod, torch.nn.Linear) and mod is not m.head: mod.reset_parameters()
m = m.to(dev); total, active = m.param_counts()
nd = [q for n, q in m.named_parameters() if q.dim() < 2 or "bias" in n]; ids = {id(q) for q in nd}
opt = torch.optim.AdamW([{"params": [q for q in m.parameters() if id(q) not in ids], "weight_decay": 0.1}, {"params": nd, "weight_decay": 0}], lr=a.lr, betas=(0.9, 0.95))
steps = int(a.tokens // a.btok); warm = min(1000, steps // 10 + 1)
lr_at = lambda s: a.lr * min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / steps)))
rec_tr, rec_te = RecallData(tok, "train"), RecallData(tok, "test")

def batch(s):                                                 # depends only on (seed, step): every model sees the same data, also after a resume
    r = np.random.RandomState((a.seed * 1000003 + s) % 2**32); L = LENS[s % 3]; rows = []
    for _ in range(a.btok // L):
        src = tr["book" if r.rand() < 0.6 else "wiki"]
        if r.rand() < a.recall_frac:
            n = int(round(2 ** r.uniform(0, math.log2(MAXF[L])))); rows.append(rec_tr.row(r, src, L + 1, n)[0])
        else:
            i = r.randint(0, len(src) - L - 1); rows.append(src[i:i + L + 1].astype(np.int64))
    return torch.from_numpy(np.stack(rows)).to(dev)

def forward(x):
    with amp: h = m(x)
    return h, sum((b.ffn.aux for b in m.blocks if isinstance(b.ffn, MoE)), torch.zeros((), device=dev))

@torch.no_grad()
def lm_eval(k, L=2048, n=48):                                 # perplexity on fixed unseen windows
    m.eval(); v = va[k]; starts = np.linspace(0, len(v) - L - 2, n).astype(int); tot = 0.
    for i in range(0, n, 2):
        x = torch.from_numpy(np.stack([v[j:j + L + 1].astype(np.int64) for j in starts[i:i + 2]])).to(dev)
        lg, _ = forward(x[:, :-1]); tot += F.cross_entropy(lg.float().flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
    m.train(); return math.exp(tot / (n * L))

@torch.no_grad()
def recall_eval(L, n, rows=None):
    """Exact match of the whole answer. Scoring with the true prefix equals greedy decoding being right at every token."""
    m.eval(); r = np.random.RandomState(99 + L + n); hit, cnt = {}, {}
    for _ in range(rows or a.eval_rows):
        x, spans = rec_te.row(r, va["book"], L + 1, n); x = torch.from_numpy(x).to(dev)[None]
        ok = (forward(x[:, :-1])[0].argmax(-1)[0] == x[0, 1:]).cpu().numpy()
        for s, e, t in spans:
            for key in ("all", t): hit[key] = hit.get(key, 0) + int(ok[s - 1:e - 1].all()); cnt[key] = cnt.get(key, 0) + 1
    m.train(); return {k: hit[k] / cnt[k] for k in cnt}

os.makedirs(a.out, exist_ok=True); ck = f"{a.out}/{a.name}_s{a.seed}.pt"; st = 0; log = []; tt = 0.0
if os.path.exists(ck) and not a.stop_after:
    c = torch.load(ck, map_location=dev); m.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); st, log, tt = c["s"], c["log"], c["tt"]
print(f"{a.name}: {total/1e6:.1f}M params, {active/1e6:.1f}M active, vocab {V}, steps {st}->{steps}", flush=True)
for s in range(st, steps):
    if a.stop_after and s >= a.stop_after: break
    for g in opt.param_groups: g["lr"] = lr_at(s)
    x = batch(s); t0 = time.time(); mb = x.split(max(1, a.micro // (x.size(1) - 1))); lt = 0.
    for xm in mb:
        lg, aux = forward(xm[:, :-1]); l = F.cross_entropy(lg.float().flatten(0, 1), xm[:, 1:].flatten())
        w = xm.size(0) / x.size(0); ((l + cfg.aux_coef * aux) * w).backward(); lt += l.detach() * w
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if not torch.isfinite(lt): raise SystemExit(f"loss not finite at step {s}")
    tt += time.time() - t0
    if s % 100 == 0: print(f"{a.name} step {s} loss {lt.item():.3f} {tt / (s - 0 + 1):.2f}s/step", flush=True)
    if (s + 1) % 1000 == 0 and not a.stop_after:
        e = {"step": s + 1, "loss": lt.item(), "ppl_book": lm_eval("book", n=16), "recall_2k_8": recall_eval(2048, 8, 24)["all"]}
        log.append(e); print(a.name, e, flush=True)
        torch.save({"m": m.state_dict(), "o": opt.state_dict(), "s": s + 1, "log": log, "tt": tt}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None
if a.stop_after:
    print(f"TIMING {a.name} peak {peak:.1f} GB, {tt / a.stop_after:.2f}s/step, est {tt / a.stop_after * steps / 3600:.1f} h"); raise SystemExit
GRID = [(L, n) for L in LENS for n in (4, 16, 64) if n <= MAXF[L]]
def full(): return {f"{L}_{n}": recall_eval(L, n) for L, n in GRID}
res = dict(vars(a), params=total, active=active, peak_train_gb=peak, train_s=tt, log=log, ppl={k: lm_eval(k) for k in va}, recall=full(), weights_mb=total * 2 / 2**20)
res["cache_mb"] = {32: {L: cache_bytes(m.init_cache(1, L, dev)) / 2**20 for L in LENS}}
if any(isinstance(b.mixer, Attention) for b in m.blocks):
    m.set_cache_bits(8); res["recall_int8"], res["ppl_int8"] = full(), {k: lm_eval(k) for k in va}
    res["cache_mb"][8] = {L: cache_bytes(m.init_cache(1, L, dev)) / 2**20 for L in LENS}; m.set_cache_bits(32)
m.eval(); c = m.init_cache(1, 512, dev); t = torch.zeros(1, 1, dtype=torch.long, device=dev)
with amp:
    for i in range(300):
        if i == 50: torch.cuda.synchronize(); t0 = time.time()
        t = m.step(t, c)[:, -1].argmax(-1, keepdim=True)
torch.cuda.synchronize(); res["decode_tok_s"] = 250 / (time.time() - t0)  # only comparable if nothing else used the GPU
json.dump(res, open(f"{a.out}/{a.name}_s{a.seed}.json", "w"), indent=1); print("DONE", a.name, res["ppl"], {k: round(v["all"], 3) for k, v in res["recall"].items()}, flush=True)
