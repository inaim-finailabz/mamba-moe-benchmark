"""Recall examples in real text: facts are hidden in unseen-at-test book/wiki passages, then asked for at the end.
Entity names and values are invented, so nothing can be answered from training. Test names never occur in training."""
import numpy as np
SYL = "ba be bi bo bu da de di do du fa fe fi fo ga go ha he hi ka ke ki ko la le li lo lu ma me mi mo mu na ne ni no pa pe po ra re ri ro ru sa se si so ta te ti to tu va ve vi vo wa we za ze zo".split()
WORDS = "river lantern copper meadow thunder violin harbor candle falcon marble orchard winter silver anchor garden shadow mirror timber castle pepper saddle velvet basket hollow beacon cotton desert ember forest glacier hammer island jungle kettle ladder magnet needle oyster pillow quartz ribbon salmon temple umbrella valley walnut yellow zephyr".split()
ATTR = {"number": ["access code", "account number", "locker number", "phone extension"],
        "name": ["doctor", "landlord", "business partner", "tutor"],
        "phrase": ["password", "motto", "boat"]}

class RecallData:
    def __init__(self, tok, split):
        self.tok, self.test = tok, split == "test"
        pool = [a + b + c for a in SYL for b in SYL for c in ("n", "l", "r", "s", "k", "m")]
        pool = sorted(set(pool)); np.random.RandomState(7).shuffle(pool)
        cut = len(pool) // 5
        self.first = [w.capitalize() for w in (pool[:cut] if self.test else pool[cut:])]
        self.a2t = [(a, t) for t, l in ATTR.items() for a in l]

    def person(self, r): return self.first[r.randint(len(self.first))] + " " + self.first[r.randint(len(self.first))]

    def value(self, r, t):
        if t == "number": return str(r.randint(100000, 1000000))
        if t == "name": return self.person(r)
        return " ".join(WORDS[i] for i in r.randint(0, len(WORDS), 3))

    def facts(self, r, n):
        names, seen, out = [self.person(r) for _ in range(max(1, (n + 1) // 2))], set(), []
        while len(out) < n:                                   # about two facts per person: the attribute matters too
            nm, (at, t) = names[r.randint(len(names))], self.a2t[r.randint(len(self.a2t))]
            if (nm, at) in seen: continue
            seen.add((nm, at)); out.append((nm, at, self.value(r, t), t))
        return out

    def row(self, r, src, L, n):
        """-> (tokens of length L, [(start, end, type)] answer spans). Last query needs no token after it."""
        fs = self.facts(r, n)
        enc = lambda ss: [e.ids for e in self.tok.encode_batch(ss)]
        fact = enc([f" The {a} of {p} is {v}." for p, a, v, _ in fs])
        order = r.permutation(n)
        qs = enc([f"\n\nQuestion: What is the {fs[i][1]} of {fs[i][0]}?\nAnswer:" for i in order])
        ans = enc([" " + fs[i][2] for i in order])
        qlen = sum(map(len, qs)) + sum(map(len, ans))
        bg = L - qlen - sum(map(len, fact))
        assert bg >= 0, f"{n} facts do not fit in {L}"
        s = r.randint(0, len(src) - bg - 1); back = src[s:s + bg].astype(np.int64)
        cuts = np.sort(r.randint(0, bg + 1, n)); parts, p = [], 0
        for c, f in zip(cuts, fact): parts += [back[p:c], np.array(f)]; p = c
        parts.append(back[p:]); spans, pos = [], bg + sum(map(len, fact))
        for j, i in enumerate(order):
            parts += [np.array(qs[j]), np.array(ans[j])]
            pos += len(qs[j]); spans.append((pos, pos + len(ans[j]), fs[i][3])); pos += len(ans[j])
        x = np.concatenate(parts).astype(np.int64); assert len(x) == L
        return x, spans
