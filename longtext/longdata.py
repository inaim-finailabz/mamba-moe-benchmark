"""Long-text recall: n facts (key value) hidden in L tokens of filler, then n questions. Answers are hidden from the input.

place: early  = all facts in one block at the start
       middle / late = one block in the middle / just before the questions
       block  = one block at a random place
       spread = every fact at its own random place
Vocab: keys 0..1023, values 1024..1123, filler after that."""
import torch
NK, NV, NF = 1024, 100, 56
VOCAB = NK + NV + NF


def make(B, L, n, dev, g=None, place="spread"):
    rnd = lambda lo, hi, sh: torch.randint(lo, hi, sh, device=dev, generator=g)
    assert L % 2 == 0 and L >= 4 * n and n <= NK
    keys = torch.rand(B, NK, device=dev, generator=g).argsort(1)[:, :n]           # distinct keys
    vals = rnd(NK, NK + NV, (B, n))
    x = rnd(NK + NV, VOCAB, (B, L))                                               # filler
    q0, room = L - 2 * n, L - 4 * n                                               # questions start; free tokens before them
    if place == "spread":                                                         # pair slots: even or odd offset per batch
        off = int(rnd(0, 2, (1,))) if room >= 2 else 0
        at = torch.rand(B, (q0 - off) // 2, device=dev, generator=g).argsort(1)[:, :n] * 2 + off
    else:
        o = {"early": 0, "middle": room // 2, "late": room}.get(place)
        if o is None:
            assert place == "block", place
            o = int(rnd(0, room + 1, (1,)))
        at = (o + 2 * torch.arange(n, device=dev)).expand(B, n)
    x.scatter_(1, at, keys).scatter_(1, at + 1, vals)
    order = torch.rand(B, n, device=dev, generator=g).argsort(1)                  # questions in random order
    ans = vals.gather(1, order)
    x[:, q0::2] = keys.gather(1, order)                                           # answer slots keep random filler
    return x, ans, q0                                                             # predict ans[:, i] at token q0 + 2 i
