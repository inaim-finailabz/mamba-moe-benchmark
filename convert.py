"""Start a hybrid from a trained Transformer: copy every weight that has a place in the hybrid, and seed
each Gated DeltaNet layer from the attention layer it replaces (query, key, value and output weights).

Embeddings, norms, feed-forward layers and the attention layers the hybrid keeps are copied unchanged.
A DeltaNet layer needs key size = attention head size and width = model width (--d_state 32 --expand 1
for d=128 with 4 heads); a shared key-value head is repeated for every DeltaNet head. Its short
convolution starts as a pass-through. What has no counterpart starts fresh: the output gate, the decay
and write-strength gates, and the convolution attention runs before projecting.
"""
import torch
from models import GatedDeltaNet


def attn_to_hybrid(ck, student):
    """ck: {"cfg": teacher Config as dict, "model": teacher state_dict}. Returns the names copied."""
    t, tc = ck["model"], ck["cfg"]
    s = student.state_dict()
    dh, kh = tc["d"] // tc["n_head"], tc["kv_heads"] or tc["n_head"]
    assert kh < tc["n_head"], "conversion expects separate q and kv projections (--kv_heads below n_head)"
    new = {}
    gdn = {i for i, b in enumerate(student.blocks) if isinstance(b.mixer, GatedDeltaNet)}
    for k, v in t.items():                                    # everything with the same name and shape
        parts = k.split(".")
        if parts[0] == "blocks" and int(parts[1]) in gdn and parts[2] == "mixer":
            continue
        if k in s and s[k].shape == v.shape:
            new[k] = v
    for i in sorted(gdn):
        mx, p = student.blocks[i].mixer, f"blocks.{i}.mixer."
        assert mx.di == tc["d"] and mx.dk == mx.dv == dh, "DeltaNet heads must match attention heads in size"
        rep = mx.nh // kh
        kv = t[p + "kv.weight"]                               # rows: k for each kv head, then v for each
        k_w, v_w = kv[:kh * dh], kv[kh * dh:]
        tile = lambda w: w.view(kh, dh, -1).repeat_interleave(rep, 0).reshape(mx.di, -1)
        W = s[p + "in_proj.weight"].clone()
        W[:mx.di], W[mx.di:2 * mx.di], W[2 * mx.di:3 * mx.di] = t[p + "q.weight"], tile(k_w), tile(v_w)
        new[p + "in_proj.weight"] = W
        cw = torch.zeros_like(s[p + "conv.weight"]); cw[:, 0, -1] = 1  # pass-through
        new[p + "conv.weight"], new[p + "conv.bias"] = cw, torch.zeros_like(s[p + "conv.bias"])
        new[p + "out_proj.weight"] = t[p + "out.weight"]
    student.load_state_dict(new, strict=False)
    return sorted(new)
