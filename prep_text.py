"""Download Wikipedia (WikiText-103) and books (PG-19 subset), train a 16k BPE tokenizer, write uint16 token files.
  python prep_text.py data_text [n_book_shards]"""
import os, re, subprocess, sys, json, urllib.request
import numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

out, nsh = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
os.makedirs(out + "/raw", exist_ok=True)
HF = "https://huggingface.co/datasets/"
def tree(repo, path): return [f["path"] for f in json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}?limit=1000")) if f["path"].endswith(".parquet")]
def get(repo, path):
    dst = f"{out}/raw/{repo.split('/')[1]}_{os.path.basename(path)}"
    if not os.path.exists(dst):
        subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "20", "--retry-all-errors", "--retry-delay", "3", "-o", dst + ".part",
                        f"{HF}{repo}/resolve/main/{path}"], check=True)
        os.rename(dst + ".part", dst)
    return dst
W, P = "Salesforce/wikitext", "emozilla/pg19"
wf, pf = tree(W, "wikitext-103-raw-v1"), tree(P, "data")
pick = lambda fs, k, n=99: [f for f in fs if os.path.basename(f).startswith(k)][:n]
wiki = {"train": [get(W, f) for f in pick(wf, "train")], "val": [get(W, f) for f in pick(wf, "validation") + pick(wf, "test")]}
book = {"train": [get(P, f) for f in pick(pf, "train", nsh)], "val": [get(P, f) for f in pick(pf, "test")]}

def wiki_docs(files):                       # rows are lines; a top-level heading starts a new article
    doc = []
    for f in files:
        for s in pq.read_table(f, columns=["text"])["text"].to_pylist():
            if re.match(r"^ = [^=].* = \n$", s) and doc: yield "".join(doc); doc = []
            doc.append(re.sub(r" @(.)@ ", r"\1", s).replace(" ,", ",").replace(" .", "."))
    if doc: yield "".join(doc)
def book_docs(files):
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=16, columns=["text"]):
            for s in b["text"].to_pylist(): yield re.sub(r"(?<!\n)\n(?!\n)", " ", s)   # unwrap hard line breaks

tp = f"{out}/tok.json"
if not os.path.exists(tp):
    def sample():
        n = 0
        for d in wiki_docs(wiki["train"][:1]):
            yield d; n += len(d)
            if n > 1.2e8: break
        n = 0
        for d in book_docs(book["train"][:1]):
            yield d; n += len(d)
            if n > 1.2e8: break
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
    t.train_from_iterator(sample(), trainers.BpeTrainer(vocab_size=16384, special_tokens=["<eot>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    t.save(tp)
tok = Tokenizer.from_file(tp)
def write(name, docs):
    n, buf = 0, []
    with open(f"{out}/{name}.bin", "wb") as fh:
        def flush():
            nonlocal n
            for e in tok.encode_batch(buf):
                a = np.array([0] + e.ids, dtype=np.uint16); fh.write(a.tobytes()); n += len(a)
            buf.clear()
        for d in docs:
            buf.append(d)
            if len(buf) >= 32: flush()
        flush()
    print(name, f"{n/1e6:.1f}M tokens", flush=True)
write("wiki_val", wiki_docs(wiki["val"])); write("book_val", book_docs(book["val"]))
write("wiki_train", wiki_docs(wiki["train"])); write("book_train", book_docs(book["train"]))
print("ALL DONE", tok.get_vocab_size())
