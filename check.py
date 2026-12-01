import time, torch
from models import Config, LM, SIZES
torch.manual_seed(0)
for arch in ["transformer","mamba","moe_transformer","moe_mamba","hybrid"]:
    cfg = Config(arch=arch, **SIZES["tiny"]); m = LM(cfg).eval()
    tot, act = m.param_counts()
    x = torch.randint(0,256,(2,70))
    with torch.no_grad():
        full = m(x)
        cache = m.init_cache(2, 70, "cpu"); outs=[]
        for t in range(70): outs.append(m.step(x[:,t:t+1], cache))
        stepl = torch.cat(outs,1)
    err = (full-stepl).abs().max().item()
    # speed on mps
    dev="mps"; mm = LM(cfg).to(dev); opt=torch.optim.AdamW(mm.parameters(),1e-3)
    xb = torch.randint(0,256,(32,512),device=dev)
    for i in range(6):
        if i==2: torch.mps.synchronize(); t0=time.time()
        _,loss,aux = mm(xb,xb); (loss+0.01*aux).backward(); opt.step(); opt.zero_grad()
    torch.mps.synchronize(); dt=(time.time()-t0)/4
    print(f"{arch:16s} total={tot/1e6:5.2f}M active={act/1e6:5.2f}M  step-vs-forward maxerr={err:.2e}  {32*512/dt/1e3:.1f}k tok/s")
