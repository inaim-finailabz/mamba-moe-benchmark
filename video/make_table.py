"""Comparison table image for LinkedIn: first run vs three-seed retrain, plus memory and speed."""
import json, statistics as st
from PIL import Image, ImageDraw, ImageFont
BG, INK, MUTE, LINE, HOT, SKY = "#0b1622", "#f2f6fa", "#93a4b8", "#24405f", "#ff7f1a", "#4fb3e8"
N = {"hybrid": "Hybrid", "moe_mamba": "MoE-Mamba", "mamba": "Mamba", "moe_transformer": "MoE Transformer",
     "moe_swa": "MoE + sliding window", "transformer": "Transformer"}
old = {a: json.load(open(f"../results_gpu/{a}.json"))["val_bpb"] for a in N}
new = {a: [json.load(open(f"../results_gpu_init/seed{s}/{a}.json"))["val_bpb"] for s in range(3)] for a in N}
dec = {a: next(r for r in json.load(open("../results_gpu/decode.json"))["rows"][a] if r["ctx"] == 65536) for a in N}
def F(sz, bold=False): return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", sz, index=1 if bold else 0)
W, H = 1350, 1350
im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
d.text((60, 55), "6 AI architectures, one GPU: what changed on retraining", font=F(46, True), fill=INK)
d.text((60, 122), "Validation bits per byte on TinyStories, lower is better. 38–45M active parameters.", font=F(30), fill=MUTE)
X = [60, 600, 880, 1090, 1290]
for x, t in zip(X, ["Model", "First run\n1 seed", "Retrained\n3 seeds, ± SD", "Memory\nat 65K", "ms/token\nat 65K"]):
    for i, l in enumerate(t.split("\n")):
        d.text((x, 205 + i * 38), l, font=F(30, i == 0), fill=MUTE, anchor="la" if x == 60 else "ra")
order = sorted(N, key=lambda a: st.mean(new[a]))
for i, a in enumerate(order):
    y = 300 + i * 92
    d.line((60, y, W - 60, y), fill=LINE, width=2)
    c = HOT if a == "hybrid" else INK; mb = dec[a]["cache_mb"]
    cells = [N[a], f"{old[a]:.3f}", f"{st.mean(new[a]):.3f} ± {st.stdev(new[a]):.3f}",
             f"{mb/1024:.1f} GB" if mb >= 1024 else f"{mb:.0f} MB" if mb >= 20 else f"{mb:.1f} MB", f"{dec[a]['ms_per_token']:.1f}"]
    for j, (x, t) in enumerate(zip(X, cells)):
        d.text((x, y + 46), t, font=F(34, j in (0, 2)), fill=c if j in (0, 2) else MUTE if j == 1 else INK, anchor="lm" if j == 0 else "rm")
y = 300 + 6 * 92; d.line((60, y, W - 60, y), fill=LINE, width=2)
d.text((60, y + 35), "What happened", font=F(38, True), fill=SKY)
for i, t in enumerate(["1. The first run used one seed, and my weight initialisation could hurt attention.",
                       "2. I retrained all six: PyTorch default initialisation, three seeds each.",
                       "3. The hybrid came first and the Transformer last in all three seeds.",
                       "4. Mamba moved up to 3rd. MoE Transformer and sliding window are tied.",
                       "5. Not measured yet: exact recall over long context."]):
    d.text((60, y + 100 + i * 52), t, font=F(32), fill=INK)
d.text((60, H - 82), "Memory and speed: first run, batch of 4. One dataset, model size and learning rate.", font=F(26), fill=MUTE)
d.text((60, H - 46), "github.com/inaim-finailabz/mamba-moe-benchmark", font=F(26), fill=MUTE)
im.save("comparison_table.png")
