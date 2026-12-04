"""Train a small model to recall facts from long text, then test it at longer lengths. One GPU, resumes after a stop.

  python train_long.py --model mamba3 --len 16384 --steps 15000
Each step sees about --tokens tokens, whatever the length, split into micro-batches of at most --micro tokens."""
import argparse, json, math, os, time
import torch, torch.nn.functional as F
from models import LM, Config
from longdata import make, VOCAB

MODELS = {"mamba3": dict(arch="mamba", ssm=3, d_state=16), "hybrid_m3": dict(arch="light_hybrid", kv_heads=1, ssm=3, d_state=16),
          "transformer": dict(arch="transformer", attn_conv=4), "mamba2": dict(arch="mamba"), "hybrid_m2": dict(arch="light_hybrid", kv_heads=1)}


def build(model, d, n_layer, n_head, dev):
    m = LM(Config(d=d, n_layer=n_layer, n_head=n_head, vocab=VOCAB, **MODELS[model]))
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear) and mod is not m.head: mod.reset_parameters()
    return m.to(dev)


def amp(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--len", type=int, default=16384)
    ap.add_argument("--n_kv", type=int, default=128)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--micro", type=int, default=65536)
    ap.add_argument("--ckpt", action="store_true", help="recompute layers: less memory, slower")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--max_hours", type=float, default=0, help="stop and save after this many hours in this process (0 = no limit)")
    ap.add_argument("--probe", type=int, default=0, help="run this many steps at full length and report speed and memory; saves nothing")
    ap.add_argument("--out", default="results_long")
    a = ap.parse_args()
    assert a.len % 2 == 0 and a.len >= 4 * a.n_kv and a.micro <= a.tokens
    dev = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cuda" and os.environ.get("GPU_FRAC"): torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRAC"]))
    torch.manual_seed(a.seed)
    m = build(a.model, a.d, a.n_layer, a.n_head, dev); m.ckpt = a.ckpt
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    name = f"{a.model}_L{a.len}_kv{a.n_kv}_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    path, done = f"{a.out}/{name}.pt", f"{a.out}/{name}.train.json"
    keep = ("model", "len", "n_kv", "steps", "tokens", "lr", "wd", "d", "n_layer", "n_head", "seed")
    start, curve, spent = 0, [], 0.0
    if not a.probe and os.path.exists(path):
        c = torch.load(path, map_location=dev, weights_only=True)
        old = {k: c["args"][k] for k in keep}; new = {k: getattr(a, k) for k in keep}
        assert old == new, f"checkpoint was made with other settings: {old}"
        m.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); start, curve, spent = c["step"], c["curve"], c["spent"]
        torch.manual_seed(a.seed + 100003 * start)                                # data differs from the first pass, model state is exact
        print("resumed at", start, flush=True)

    def save(step):
        torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), step=step, curve=curve, spent=spent + time.time() - t0, args=vars(a)), path + ".tmp")
        os.replace(path + ".tmp", path)

    @torch.no_grad()
    def recall(L, seqs=8):
        m.eval(); g = torch.Generator(device=dev).manual_seed(1234); hit = tot = 0
        for _ in range(seqs):
            x, ans, q0 = make(1, L, a.n_kv, dev, g)
            pick = torch.zeros_like(x, dtype=torch.bool); pick[:, q0::2] = True
            with amp(dev): out = m(x, pick=pick)
            hit += (out.argmax(-1) == ans.flatten()).sum().item(); tot += ans.numel()
        m.train(); return hit / tot

    t0 = time.time(); m.train()
    for step in range(start, a.probe or a.steps):
        if a.probe and dev == "cuda" and step == 3: torch.cuda.synchronize(); tp = time.time()
        f = step / a.steps
        for gp in opt.param_groups: gp["lr"] = a.lr * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * f))
        nlim = 2 + int((a.n_kv - 2) * min(1, max(0, (f - 0.05) / 0.35)))          # facts grow to n_kv by 40% of steps
        n = nlim if torch.rand(()) < 0.5 else int(torch.randint(1, nlim + 1, (1,)))
        lo, hi = 4 * n, a.len                                                     # length limit grows (log scale) to full by 70%
        lim = lo * (hi / lo) ** min(1, max(0, (f - 0.1) / 0.6))
        L = lo * (lim / lo) ** float(torch.rand(()))                              # log-uniform length, half the steps near the limit
        if torch.rand(()) < 0.5: L = lim
        L = min(a.len, max(lo, 2 * int(L // 2)))
        if a.probe: n, L = a.n_kv, a.len
        place = ("spread", "spread", "block", "early")[int(torch.randint(4, (1,)))]
        B = min(64, max(1, a.tokens // L)); mb = max(1, min(B, a.micro // L)); opt.zero_grad(set_to_none=True); left = B; total = 0.0
        while left:
            b = min(mb, left); left -= b
            x, ans, q0 = make(b, L, n, dev, place=place)
            pick = torch.zeros_like(x, dtype=torch.bool); pick[:, q0::2] = True
            with amp(dev): out = m(x, pick=pick)
            loss = F.cross_entropy(out.float(), ans.flatten()) * b / B
            loss.backward(); total += loss.detach()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if a.probe: continue
        if step % 250 == 0 or step == a.steps - 1:
            acc = recall(a.len); curve.append((step, float(total), L, n, acc))
            print(f"{name} step {step} len {L} facts {n} loss {float(total):.3f} recall@{a.len}x{a.n_kv} {acc:.3f} {(spent + time.time() - t0) / 60:.1f}min", flush=True)
        if (step + 1) % a.save_every == 0 or step == a.steps - 1: save(step + 1)
        if a.max_hours and time.time() - t0 > a.max_hours * 3600 and step < a.steps - 1:
            save(step + 1); print("STOPPED at time limit, step", step + 1, flush=True); raise SystemExit(3)
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None
    if a.probe:
        if dev == "cuda": torch.cuda.synchronize()
        s = (time.time() - tp) / (a.probe - 3) if dev == "cuda" and a.probe > 3 else float("nan")
        print(f"PROBE {a.model} L={a.len} micro={a.micro} ckpt={a.ckpt}: {s:.3f} s/step, peak {peak} GB, {a.steps} steps = {s * a.steps / 3600:.1f} h (upper bound: most steps are shorter)"); return
    json.dump(dict(name=name, args=vars(a), params=m.param_counts()[0], curve=curve, peak_gb=peak, train_time_s=spent + time.time() - t0,
                   gpu=torch.cuda.get_device_name() if dev == "cuda" else dev), open(done, "w"), indent=1)
    print("DONE", name, flush=True)


if __name__ == "__main__":
    main()
