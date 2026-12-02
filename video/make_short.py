"""Render a ~60 s vertical (1080x1920) explainer short from benchmark results.
usage: python make_short.py <results_dir> <out.mp4> [--voice "Daniel"]
Voiceover by macOS `say`, frames by Pillow, muxed with ffmpeg. Captions are burned in (most people watch muted)."""
import json, math, os, subprocess, sys, shutil, tempfile
from PIL import Image, ImageDraw, ImageFont

RES, OUT = sys.argv[1], sys.argv[2]
VOICE = sys.argv[sys.argv.index("--voice") + 1] if "--voice" in sys.argv else "Daniel"
W, H, FPS = 1080, 1920, 30
BG, INK, MUTE, SKY, HOT, DENSE, LINE = "#0b1726", "#eef5fb", "#8fa6bd", "#4fb3e8", "#ff7a1a", "#cfe2f3", "#24405e"

# ---------- fonts
def font(weight, size):
    path = "/System/Library/Fonts/Avenir Next.ttc"
    for i in range(12):
        try:
            f = ImageFont.truetype(path, size, index=i)
        except OSError:
            break
        if f.getname()[1] == weight:
            return f
    return ImageFont.truetype(path, size)
F = {k: font(w, s) for k, (w, s) in {"h1": ("Bold", 96), "h2": ("Demi Bold", 64), "b": ("Medium", 46),
                                     "s": ("Medium", 38), "cap": ("Bold", 56), "big": ("Bold", 150), "xs": ("Medium", 32)}.items()}

# ---------- data
R = {a: json.load(open(f"{RES}/{a}.json")) for a in
     ["transformer", "mamba", "moe_transformer", "moe_swa", "moe_mamba", "hybrid"] if os.path.exists(f"{RES}/{a}.json")}
NAMES = {"transformer": "Transformer", "mamba": "Mamba", "moe_transformer": "MoE Transformer",
         "moe_swa": "MoE + sliding window", "moe_mamba": "MoE-Mamba", "hybrid": "Hybrid (Jamba-style)"}
dec = json.load(open(f"{RES}/decode.json"))
ctx_pick = max(r["ctx"] for r in dec["rows"]["transformer"] if "cache_mb" in r)
CTX_K = round(ctx_pick / 1000)  # 32768 -> 33? use the conventional 32K / 65K label instead
CTX_K = {32768: 32, 65536: 65}.get(ctx_pick, CTX_K)
CTX_WORDS = {32: "thirty two", 65: "sixty five"}.get(CTX_K, str(CTX_K))
def mem_at(a):
    return next(r["cache_mb"] for r in dec["rows"][a] if r["ctx"] == ctx_pick)
def fmt_mb(mb):
    return f"{mb/1024:.1f} GB" if mb >= 1024 else (f"{mb:.0f} MB" if mb >= 20 else f"{mb:.1f} MB")
def say_mb(mb):
    return f"{mb/1024:.1f} gigabytes" if mb >= 1024 else f"{mb:.0f} megabytes" if mb >= 20 else f"{mb:.1f} megabytes"
best = min(R, key=lambda a: R[a]["val_bpb"])
tr, bb = R["transformer"]["val_bpb"], R[best]["val_bpb"]
gain = (tr - bb) / tr * 100
act = R[best]["params_active"] / 1e6
dev = {"cuda": "one gaming GPU", "mps": "a laptop"}.get(R[best]["device"], "one machine")

# ---------- script: (voiceover, scene)
S = [
    (f"I trained six AI architectures on {dev}. The winner was not the Transformer.", "hook"),
    ("GPT, Claude and most chatbots are Transformers. They pay two costs. Memory grows with every word you give them.", "transformer"),
    ("And every weight in the model runs for every single word.", "dense"),
    ("Mamba fixes the first cost. It squeezes the past into a fixed size state, so memory stays flat.", "mamba"),
    ("Mixture of Experts fixes the second. A router sends each word to just two of eight experts.", "moe"),
    ("Combine them, and you get the design behind IBM Granite 4, A I 21 Jamba and NVIDIA Nemotron.", "combo"),
    (f"Similar compute per word. {NAMES[best]} came out best, about {gain:.0f} percent lower loss than the Transformer.", "results"),
    (f"At {CTX_WORDS} thousand tokens, the Transformer's memory needs {say_mb(mem_at('transformer'))}. Mamba needs {say_mb(mem_at('mamba'))}.", "memory"),
    (("The catch: Mamba is weaker at exact recall. So the best models keep a few attention layers. Full code and results in the link."
      if best != "hybrid" else
      "One caution. These are small models, and I have not tested exact recall over long context yet. That's next. Full code in the link."), "outro"),
]

KOKORO = os.environ.get("KOKORO_URL", "http://localhost:8880/v1/audio/speech")
KVOICE = os.environ.get("KOKORO_VOICE", "af_heart")

def tts(text, path):
    """Kokoro (natural voice, on the Jetson) with macOS `say` as fallback."""
    import urllib.request
    try:
        req = urllib.request.Request(KOKORO, data=json.dumps({"model": "kokoro", "input": text.replace("A I 21", "AI21"),
                                     "voice": KVOICE, "response_format": "wav", "speed": 1.05}).encode(),
                                     headers={"Content-Type": "application/json"})
        open(path, "wb").write(urllib.request.urlopen(req, timeout=120).read())
        return "kokoro"
    except Exception as e:
        print("kokoro failed, using say:", e)
        subprocess.run(["say", "-v", VOICE, "-r", "185", "-o", path, "--file-format=WAVE", "--data-format=LEI16@44100", text], check=True)
        return "say"

tmp = tempfile.mkdtemp()
scenes = []
for i, (vo, kind) in enumerate(S):
    aiff = f"{tmp}/vo{i}.wav"
    print(f"voice {i+1}/{len(S)}: {tts(vo, aiff)}", flush=True)
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", aiff]).decode())
    scenes.append(dict(vo=vo, kind=kind, aiff=aiff, dur=dur + 0.35))

# ---------- drawing helpers
def ctext(d, y, s, f, fill=INK, x=W // 2):
    d.text((x, y), s, font=f, fill=fill, anchor="mm")
def wrap(s, f, maxw):
    words, lines, cur = s.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if f.getlength(t) <= maxw: cur = t
        else: lines.append(cur); cur = w
    return lines + [cur]
def ease(t):
    t = max(0.0, min(1.0, t)); return 1 - (1 - t) ** 3
def rr(d, box, r, **kw):
    d.rounded_rectangle(box, r, **kw)

def caption(d, vo, p):
    """karaoke-style: show the 6-word chunk being spoken"""
    words = vo.split(); n = len(words); k = 6
    i = min(int(p * n), n - 1) // k * k
    chunk = " ".join(words[i:i + k])
    lines = wrap(chunk, F["cap"], W - 160)
    y0 = 1620 - 36 * (len(lines) - 1)
    for j, ln in enumerate(lines):
        w = F["cap"].getlength(ln)
        rr(d, (W/2 - w/2 - 22, y0 + j*76 - 40, W/2 + w/2 + 22, y0 + j*76 + 38), 14, fill="#000000c0")
        ctext(d, y0 + j * 76, ln, F["cap"], "#ffffff")

def tokens_row(d, n, y, color=DENSE, hot_last=True, xs=None):
    xs = xs or [140 + i * 100 for i in range(n)]
    for i, x in enumerate(xs[:n]):
        c = HOT if hot_last and i == n - 1 else color
        d.ellipse((x - 22, y - 22, x + 22, y + 22), fill=c)
    return xs

def meter(d, y, frac, label, val, color):
    d.text((120, y - 70), label, font=F["s"], fill=MUTE)
    rr(d, (120, y - 22, W - 120, y + 22), 12, fill=LINE)
    if frac > 0: rr(d, (120, y - 22, 120 + max(30, (W - 240) * frac), y + 22), 12, fill=color)
    d.text((W - 120, y - 70), val, font=F["s"], fill=INK, anchor="ra")

def draw_scene(kind, p, t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im, "RGBA")
    if kind == "hook":
        ctext(d, 420, "6 architectures.", F["h1"]); ctext(d, 530, f"1 {'GPU' if 'GPU' in dev else 'laptop'}.", F["h1"], SKY)
        labels = ["Transformer", "Mamba", "MoE", "MoE-Mamba", "Sliding window", "Hybrid"]
        for i, l in enumerate(labels):
            a = ease(p * 3 - i * 0.25)
            if a <= 0: continue
            x, y = (300 if i % 2 == 0 else 780), 760 + (i // 2) * 150
            col = HOT if l in ("MoE-Mamba", "Hybrid") else LINE
            rr(d, (x - 220, y - 52, x + 220, y + 52), 26, fill=col)
            ctext(d, y, l, F["b"], INK if col == LINE else "#1a0d00", x=x)
        ctext(d, 1240, "Which one wins?", F["h2"], MUTE)
    elif kind in ("transformer", "dense"):
        ctext(d, 260, "Transformer", F["h1"]); ctext(d, 360, "GPT · Claude · Llama", F["b"], MUTE)
        n = 2 + int(ease(p) * 7) if kind == "transformer" else 9
        xs = [140 + i * 100 for i in range(9)]
        y = 820
        for j in range(1, n):
            for i in range(j):
                hot = j == n - 1
                x1, x2 = xs[i], xs[j]; r = (x2 - x1) / 2
                d.arc((x1, y - r * 0.9, x2, y + r * 0.9), 180, 360, fill=HOT if hot else LINE, width=5 if hot else 2)
        tokens_row(d, n, y)
        if kind == "transformer":
            meter(d, 1100, n / 9, "Memory (KV cache)", f"{n} words", HOT)
            ctext(d, 1250, "Cost 1: memory grows with context", F["b"], INK)
        else:
            ctext(d, 1050, "Cost 2: every weight, every word", F["b"], INK)
            for k in range(8):
                x = 160 + k * 105
                rr(d, (x - 40, 1130, x + 40, 1290), 12, fill=HOT if (int(t * 6) + k) % 1 == 0 else LINE)
            ctext(d, 1360, "100% of the network runs", F["s"], MUTE)
    elif kind == "mamba":
        ctext(d, 260, "Mamba", F["h1"], SKY); ctext(d, 360, "state-space model", F["b"], MUTE)
        n = 2 + int(ease(p) * 7); xs = [140 + i * 100 for i in range(9)]
        rr(d, (W/2 - 170, 560, W/2 + 170, 700), 24, fill=SKY); ctext(d, 630, "state", F["h2"], "#06233a")
        for i in range(n):
            d.line((xs[i], 870, W/2 + (i - n/2) * 18, 700), fill=HOT if i == n - 1 else SKY, width=5 if i == n - 1 else 3)
        tokens_row(d, n, 892, SKY)
        meter(d, 1100, 0.12, "Memory", "fixed size", SKY)
        ctext(d, 1250, "1 word or 1 million: same memory", F["b"])
    elif kind == "moe":
        ctext(d, 260, "Mixture of Experts", F["h1"]); ctext(d, 360, "Mixtral · DeepSeek · Qwen", F["b"], MUTE)
        cyc = int(t * 1.6)
        pick = {(cyc * 3) % 8, (cyc * 5 + 2) % 8}
        if len(pick) < 2: pick.add((cyc + 1) % 8)
        for k in range(8):
            x = 150 + k * 111
            on = k in pick
            rr(d, (x - 44, 560, x + 44, 720), 14, fill=HOT if on else LINE)
            if on: d.line((W/2, 930, x, 720), fill=HOT, width=6)
        rr(d, (W/2 - 140, 900, W/2 + 140, 990), 20, fill=DENSE); ctext(d, 945, "router", F["b"], BG)
        d.ellipse((W/2 - 30, 1080, W/2 + 30, 1140), fill=HOT); d.line((W/2, 1080, W/2, 990), fill=HOT, width=6)
        ctext(d, 1260, "2 of 8 experts run per word", F["b"])
        ctext(d, 1330, "more knowledge, same compute", F["s"], MUTE)
    elif kind == "combo":
        ctext(d, 240, "MoE + Mamba", F["h1"], HOT); ctext(d, 340, "the hybrid", F["b"], MUTE)
        for i in range(8):
            a = ease(p * 2.2 - i * 0.12)
            if a <= 0: continue
            y = 470 + i * 92; att = i % 4 == 2
            rr(d, (170, y, 170 + 470 * a, y + 72), 14, fill=DENSE if att else SKY)
            rr(d, (670, y, 670 + 240 * a, y + 72), 14, fill=HOT)
            if a > .9:
                ctext(d, y + 36, "attention" if att else "Mamba", F["s"], BG, x=405); ctext(d, y + 36, "MoE", F["s"], "#1a0d00", x=790)
        for j, nm in enumerate(["IBM Granite 4.0", "AI21 Jamba", "NVIDIA Nemotron", "Qwen3-Next"]):
            if p > 0.35 + j * 0.12: ctext(d, 1270 + j * 66, nm, F["b"], INK)
    elif kind == "results":
        ctext(d, 230, "Results", F["h1"]); ctext(d, 330, "bits per byte, lower = better; bars not from zero", F["s"], MUTE)
        order = sorted(R, key=lambda a: R[a]["val_bpb"])
        lo = min(R[a]["val_bpb"] for a in R) * 0.85; hi = max(R[a]["val_bpb"] for a in R) * 1.02
        for i, a in enumerate(order):
            y = 470 + i * 150; v = R[a]["val_bpb"]; g = ease(p * 2.2 - i * 0.15)
            col = HOT if a == best else (SKY if "mamba" in a or a == "hybrid" else DENSE)
            d.text((120, y - 4), NAMES[a], font=F["s"], fill=INK)
            rr(d, (120, y + 50, W - 260, y + 96), 10, fill=LINE)
            if g > 0: rr(d, (120, y + 50, 120 + (W - 380) * (v - lo) / (hi - lo) * g, y + 96), 10, fill=col)
            if g > .8: d.text((W - 120, y + 73), f"{v:.3f}", font=F["b"], fill=INK, anchor="rm")
    elif kind == "memory":
        ctext(d, 230, f"Memory at {CTX_K}K tokens", F["h2"]); ctext(d, 320, "lower = better", F["s"], MUTE)
        rows = [("transformer", DENSE), ("moe_swa", MUTE), ("hybrid", HOT), ("mamba", SKY)]
        top = max(mem_at(a) for a, _ in rows)
        for i, (a, col) in enumerate(rows):
            y = 520 + i * 210; m = mem_at(a); g = ease(p * 2 - i * 0.2)
            frac = max(0.012, m / top) * g
            d.text((120, y), NAMES[a] if a != "mamba" else "Mamba / MoE-Mamba", font=F["b"], fill=INK)
            rr(d, (120, y + 70, 120 + (W - 240) * frac, y + 140), 12, fill=col)
            if g > .6: d.text((W - 120, y), fmt_mb(m), font=F["b"], fill=HOT if a == "mamba" else INK, anchor="ra")
        ctext(d, 1400, f"{mem_at('transformer')/mem_at('mamba'):.0f}× less memory", F["h2"], HOT)
    elif kind == "outro":
        ctext(d, 330, "Not tested yet", F["h1"])
        for j, t in enumerate(wrap("Exact recall over long context. That is the next experiment.", F["b"], W - 200)):
            ctext(d, 480 + j * 66, t, F["b"], MUTE)
        rr(d, (140, 720, W - 140, 1120), 30, outline=HOT, width=5)
        ctext(d, 800, "Best so far:", F["b"], HOT)
        for j, t in enumerate(["mostly Mamba", "+ a few attention layers", "+ MoE everywhere"] if best == "hybrid" else [NAMES[best]]):
            ctext(d, 890 + j * 70, t, F["h2"] if j == 0 else F["b"])
        ctext(d, 1250, "Code + full results: link", F["b"], SKY)
    return im, d

# ---------- render
fdir = f"{tmp}/frames"; os.makedirs(fdir)
fi = 0
for sc in scenes:
    nfr = int(sc["dur"] * FPS)
    for k in range(nfr):
        p = k / max(1, nfr - 1)
        im, d = draw_scene(sc["kind"], p, k / FPS)
        caption(d, sc["vo"], min(0.999, (k / FPS) / (sc["dur"] - 0.35)))
        # progress bar
        d.rectangle((0, H - 10, W * (fi / (sum(int(s['dur'] * FPS) for s in scenes))), H), fill=HOT)
        im.save(f"{fdir}/{fi:05d}.png", compress_level=1); fi += 1

# audio: each clip padded to its scene length, then concatenated
parts = []
for i, sc in enumerate(scenes):
    wav = f"{tmp}/a{i}.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", sc["aiff"], "-af", f"apad=whole_dur={int(sc['dur']*FPS)/FPS}",
                    "-ar", "44100", "-ac", "2", wav], check=True)
    parts.append(wav)
open(f"{tmp}/list.txt", "w").write("".join(f"file '{p}'\n" for p in parts))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{tmp}/list.txt", f"{tmp}/vo.wav"], check=True)

# ---------- sound design: synthesised music bed (ducked under the voice) + whooshes on cuts
import numpy as np, wave
SR = 44100
raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", f"{tmp}/vo.wav", "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"])
voice = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
N = len(voice); tt = np.arange(N) / SR
rng = np.random.default_rng(7)
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
bpm = 100; beat = 60 / bpm; bar = 4 * beat
prog = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]       # Am F C G
music = np.zeros(N, np.float32)
# pad: detuned sines, 2 bars per chord, smooth crossfades
seg = 2 * bar
for ci in range(int(N / SR / seg) + 2):
    a, b = int(ci * seg * SR), int(min(N, (ci + 1) * seg * SR + 0.8 * SR))
    if a >= N: break
    ts = np.arange(b - a) / SR
    env = np.minimum(1, ts / 0.6) * np.minimum(1, (len(ts) / SR - ts) / 0.8)
    for m in prog[ci % 4]:
        f = hz(m)
        music[a:b] += 0.05 * env * (np.sin(2*np.pi*f*ts) + np.sin(2*np.pi*f*1.004*ts) + 0.3*np.sin(2*np.pi*2*f*ts))
    f = hz(prog[ci % 4][0] - 24)                                         # bass on beats 1 and 3
    for k in range(int(seg / (2 * beat))):
        s = a + int(k * 2 * beat * SR); L = min(int(1.0 * SR), N - s)
        if L > 0:
            ts2 = np.arange(L) / SR
            music[s:s + L] += 0.16 * np.sin(2*np.pi*f*ts2) * np.exp(-ts2 * 3)
# soft kick on every beat, hat on off-beats
for k in range(int(N / SR / beat)):
    s = int(k * beat * SR); L = min(int(0.3 * SR), N - s)
    if L <= 0: break
    ts2 = np.arange(L) / SR
    music[s:s + L] += 0.22 * np.sin(2*np.pi*np.cumsum(45 + 80*np.exp(-ts2*30)) / SR) * np.exp(-ts2 * 12)
    s2 = s + int(beat / 2 * SR); L2 = min(int(0.05 * SR), N - s2)
    if L2 > 0:
        n = rng.standard_normal(L2); n = np.diff(n, prepend=0)
        music[s2:s2 + L2] += 0.025 * n * np.exp(-np.arange(L2) / SR * 60)
music[: int(1.5 * SR)] *= np.linspace(0, 1, int(1.5 * SR))
music[-int(2 * SR):] *= np.linspace(1, 0, int(2 * SR))
# duck: music drops ~10 dB while the voice is speaking
env = np.convolve(np.abs(voice), np.ones(int(0.05 * SR)) / int(0.05 * SR), "same")
env = np.convolve((env > 0.01).astype(np.float32), np.ones(int(0.3 * SR)) / int(0.3 * SR), "same")
music *= 1 - 0.68 * np.clip(env, 0, 1)
# whoosh at each scene boundary: noise through a sweeping one-pole low-pass
fx = np.zeros(N, np.float32); pos = 0.0
for sc in scenes[:-1]:
    pos += int(sc["dur"] * FPS) / FPS
    L = int(0.55 * SR); s = int(pos * SR) - int(0.35 * SR)
    if s < 0 or s + L > N: continue
    n = rng.standard_normal(L).astype(np.float32); y = np.zeros(L, np.float32); z = 0.0
    cut = np.concatenate([np.linspace(0.01, 0.35, int(L * .65)), np.linspace(0.35, 0.02, L - int(L * .65))])
    for i in range(L): z += cut[i] * (n[i] - z); y[i] = z
    shape = np.sin(np.linspace(0, np.pi, L)) ** 2
    fx[s:s + L] += 0.18 * y * shape
mix = voice * 1.0 + music * 0.55 + fx
mix = mix / max(1e-6, np.abs(mix).max()) * 0.89
st = np.repeat((mix * 32767).astype(np.int16)[:, None], 2, 1)
with wave.open(f"{tmp}/mix.wav", "wb") as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(st.tobytes())

subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{fdir}/%05d.png", "-i", f"{tmp}/mix.wav",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
                "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
                "-shortest", "-movflags", "+faststart", OUT], check=True)
open(OUT.rsplit(".", 1)[0] + "_script.txt", "w").write("\n\n".join(s["vo"] for s in scenes))
print(f"wrote {OUT}: {fi/FPS:.1f}s, {len(scenes)} scenes")
shutil.rmtree(tmp)
