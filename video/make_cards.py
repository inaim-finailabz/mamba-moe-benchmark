"""Coloured cards: the Mamba family and its trend."""
from PIL import Image, ImageDraw, ImageFont
BG, INK, MUTE, PANEL = "#0b1726", "#eef5fb", "#9fb3c8", "#13243a"
W, H, M, G = 1600, 1400, 60, 24
def F(sz, bold=False): return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", sz, index=1 if bold else 0)
im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
def wrap(t, f, w):
    out, cur = [], ""
    for x in t.split():
        if d.textlength((cur + " " + x).strip(), font=f) <= w: cur = (cur + " " + x).strip()
        else: out.append(cur); cur = x
    return out + [cur]
d.text((M, 50), "The Mamba family: what changed each time", font=F(54, True), fill=INK)
d.text((M, 122), "All keep one idea: a fixed-size memory that does not grow with the text.", font=F(32), fill=MUTE)
C = [("S4", "2021 · the ancestor", "#8fa6bd", ["Fixed note-taking rules", "Long sequences", "State space model", "Not in our tests"]),
     ("Mamba-1", "2023", "#4fb3e8", ["Chooses what to write and wipe", "Same rules for every token", "Selective update, state 16", "Not in our tests"]),
     ("Mamba-2", "2024", "#35c98e", ["Bigger whiteboard, faster pens", "Slow training, small state", "Matrix maths, state 64 to 128", "TESTED: our models, state 64"]),
     ("Mamba-3", "2026", "#ff8a33", ["Richer notes, more hands", "Slow, under-used inference", "Better update, complex state, MIMO", "Next candidate"])]
L = ["IN PLAIN WORDS", "PROBLEM IT TACKLED", "MAIN CHANGE", "OUR STATUS"]
cw = (W - 2 * M - 3 * G) // 4; top, ch = 195, 690
for i, (n, y, c, rows) in enumerate(C):
    x = M + i * (cw + G)
    d.rounded_rectangle((x, top, x + cw, top + ch), 26, fill=PANEL, outline=c, width=4)
    d.rounded_rectangle((x, top, x + cw, top + 130), 26, fill=c); d.rectangle((x, top + 90, x + cw, top + 130), fill=c)
    d.text((x + 24, top + 20), n, font=F(46, True), fill=BG); d.text((x + 24, top + 78), y, font=F(28), fill=BG)
    for k, (lab, t) in enumerate(zip(L, rows)):
        yy = top + 155 + k * 133
        d.text((x + 24, yy), lab, font=F(21, True), fill=c)
        for j, l in enumerate(wrap(t, F(29, k == 3), cw - 48)): d.text((x + 24, yy + 30 + j * 36), l, font=F(29, k == 3), fill=INK)
y0 = top + ch + 40
d.text((M, y0), "The trend", font=F(42, True), fill=INK)
T = ["Remember long sequences", "Choose WHAT to remember", "Remember MORE, train faster", "Same quality with LESS state"]
for i, t in enumerate(T):
    x = M + i * (cw + G); c = C[i][2]; a = 26 if i < 3 else 0
    pts = [(x, y0 + 65), (x + cw - 6, y0 + 65), (x + cw - 6 + a, y0 + 125), (x + cw - 6, y0 + 185), (x, y0 + 185)]
    d.polygon(pts, fill=c)
    ls = wrap(t, F(30, True), cw - 40)
    for j, l in enumerate(ls): d.text((x + cw / 2, y0 + 125 + (j - (len(ls) - 1) / 2) * 38), l, font=F(30, True), fill=BG, anchor="mm")
y1 = y0 + 225
d.rounded_rectangle((M, y1, W - M, y1 + 130), 22, fill=PANEL, outline="#ffd166", width=4)
d.text((M + 28, y1 + 20), "Our question", font=F(28, True), fill="#ffd166")
d.text((M + 28, y1 + 64), "Which design recalls correctly with the smallest inference cache?", font=F(38, True), fill=INK)
d.text((M, H - 70), "Mamba-3: paper reports state 64 matches Mamba-2 at 128 on prediction quality (not recall). arXiv 2603.15569", font=F(24), fill=MUTE)
im.save("mamba_cards.png")
