import numpy as np
from tokenizers import Tokenizer
from textdata import RecallData
t = Tokenizer.from_file("data_text/tok.json"); va = np.memmap("data_text/book_val.bin", dtype=np.uint16, mode="r")
tr, te = RecallData(t, "train"), RecallData(t, "test"); assert not set(tr.first) & set(te.first)
for L, n in ((1024, 16), (2048, 32), (4096, 64)):
    nt = []
    for s in range(60):
        r = np.random.RandomState(s); x, sp = te.row(r, va, L + 1, n); txt = t.decode(x.tolist(), skip_special_tokens=False)
        for a, b, _ in sp:
            ans = t.decode(x[a:b].tolist()); assert ans + "." in txt, ans; nt.append(b - a)
            assert t.decode(x[a-12:a].tolist()).endswith("Answer:")
    print(L, n, "answers found in text; tokens per answer", np.mean(nt), min(nt), max(nt))
r = np.random.RandomState(1); x, sp = te.row(r, va, 513, 4); print(t.decode(x.tolist())[-1500:])
