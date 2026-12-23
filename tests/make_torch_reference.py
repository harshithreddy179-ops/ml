"""Writes tests/reference-torch.json: what PyTorch and torchvision answer on small examples.

The unit tests in tests/networks.test.mjs hold the site's own JavaScript against these numbers.
Run it again only to change the examples (needs torch and torchvision):  python3 tests/make_torch_reference.py
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import box_iou, nms

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "assets" / "data"
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
flat = lambda t: [round(v, 9) for v in t.detach().flatten().tolist()]
out = {}

# a small network: probability, loss, slopes, and the weights after five steps of AdamW
x, y = torch.randn(6, 2), torch.tensor([0.0, 1, 1, 0, 1, 0])
out["networks"] = {"x": x.round(decimals=6).tolist(), "y": y.tolist(), "cases": []}
x = torch.tensor(out["networks"]["x"])
for act, bend in [("tanh", torch.tanh), ("relu", torch.relu), ("sigmoid", torch.sigmoid)]:
    sizes = [2, 4, 3, 1]
    layers = [(torch.randn(b, a).round(decimals=6), torch.randn(b).round(decimals=6)) for a, b in zip(sizes, sizes[1:])]
    start = [[flat(w), flat(b)] for w, b in layers]
    weights = [t.requires_grad_() for pair in layers for t in pair]

    def predict():
        h = x
        for i in range(3):
            h = F.linear(h, weights[2 * i], weights[2 * i + 1])
            h = bend(h) if i < 2 else torch.sigmoid(h)
        return h[:, 0]

    optimizer = torch.optim.AdamW(weights, lr=0.03, weight_decay=0)
    first = F.binary_cross_entropy(predict(), y)
    first.backward()
    case = {"act": act, "sizes": sizes, "start": start, "chance": flat(predict()), "loss": first.item(), "slopes": [flat(w.grad) for w in weights]}
    for _ in range(5):
        optimizer.zero_grad()
        F.binary_cross_entropy(predict(), y).backward()
        optimizer.step()
    case["after"] = [flat(w) for w in weights]
    out["networks"]["cases"].append(case)

# convolution and pooling
picture, kernel = torch.rand(1, 1, 7, 6).round(decimals=6), torch.randn(1, 1, 3, 3).round(decimals=6)
out["convolution"] = {"picture": flat(picture), "kernel": flat(kernel), "cases": [
    {"stride": s, "pad": p, "answer": flat(F.conv2d(picture, kernel, torch.tensor([0.25]), stride=s, padding=p))} for s in (1, 2) for p in (0, 1)],
    "max": flat(F.max_pool2d(picture[..., :6, :], 2)), "mean": flat(F.avg_pool2d(picture[..., :6, :], 2))}

# attention, with and without the scaling, and with a mask
q, k, v = [torch.randn(3, 8).round(decimals=6), torch.randn(5, 8).round(decimals=6), torch.randn(5, 4).round(decimals=6)]
mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
out["attention"] = {"q": q.tolist(), "k": k.tolist(), "v": v.tolist(), "mask": mask.int().tolist(),
                    "scaled": F.scaled_dot_product_attention(q, k, v).tolist(), "masked": F.scaled_dot_product_attention(q, k, v, attn_mask=mask).tolist(),
                    "plain": ((q @ k.T).softmax(dim=1) @ v).tolist(), "warm": (q[0] / 2.5).softmax(dim=0).tolist()}

# one step of a GRU
cell = nn.GRUCell(3, 5)
a, h = torch.randn(3).round(decimals=6), torch.randn(5).round(decimals=6)
out["gru"] = {"x": flat(a), "h": flat(h), "ih": flat(cell.weight_ih), "bih": flat(cell.bias_ih), "hh": flat(cell.weight_hh), "bhh": flat(cell.bias_hh), "answer": flat(cell(a, h))}

# boxes
corner, size = torch.rand(14, 2) * 60, torch.rand(14, 2) * 40 + 10
boxes, scores = torch.cat([corner, size], 1).round(decimals=4), torch.rand(14).round(decimals=6)
edges = torch.cat([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], 1)
out["boxes"] = {"boxes": boxes.tolist(), "scores": scores.tolist(), "iou": flat(box_iou(edges, edges)), "kept": {str(cut): nms(edges, scores, cut).tolist() for cut in (0.1, 0.3, 0.6)}}

# tensors
t = torch.arange(24.0).reshape(2, 3, 4)
out["tensors"] = {"permute": {"".join(map(str, o)): flat(t.permute(*o)) for o in [(0, 2, 1), (1, 0, 2), (2, 0, 1)]}, "mean": {str(d): flat(t.mean(dim=d)) for d in range(3)}}

# the story writer on the four pages of the laboratory, complete and with parts switched off
book, pages = json.loads((DATA / "stories.json").read_text()), json.loads((DATA / "block.json").read_text())["texts"]
raw, at, w = (DATA / "stories-next.bin").read_bytes(), 0, {}
for name, shape in book["layout"]:
    rows, count = (shape[0] if len(shape) == 2 else 1), int(np.prod(shape))
    scale = np.frombuffer(raw, "<f4", rows, at)[:, None].astype(float)
    w[name] = torch.tensor(np.frombuffer(raw, "i1", count, at + 4 * rows).reshape(rows, -1) * scale).reshape(shape)
    at += 4 * rows + count
    at += -at % 4


def surprise(ids, off=()):
    ids, wide = torch.tensor(ids), book["wide"]
    norm = lambda h, name: F.layer_norm(h, (wide,), w[name + ".weight"], w[name + ".bias"])
    layer = lambda h, name: F.linear(h, w[name + ".weight"], w[name + ".bias"])
    h = w["words.weight"][ids] + (0 if "places" in off else w["places.weight"][:len(ids)])
    for b in range(book["deep"]):
        name = f"blocks.{b}."
        if f"look{b}" not in off:
            parts = [p.unflatten(1, (book["heads"], -1)).transpose(0, 1) for p in layer(norm(h, name + "norm1"), name + "qkv").chunk(3, dim=1)]
            h = h + layer(F.scaled_dot_product_attention(*parts, is_causal=True).transpose(0, 1).flatten(1), name + "join")
        if f"think{b}" not in off:
            h = h + layer(F.relu(layer(norm(h, name + "norm2"), name + "up")), name + "down")
    return F.cross_entropy((norm(h, "norm") @ w["words.weight"].T)[:-1], ids[1:]).item()


later = [f"{part}{b}" for b in (1, 2, 3) for part in ("look", "think")]
out["stories"] = [{"off": off, "loss": [round(surprise(page, off), 6) for page in pages]} for off in ([], ["places"], ["look0"], ["think0"], later)]

(ROOT / "reference-torch.json").write_text(json.dumps(out) + "\n")
print("wrote reference-torch.json", (ROOT / "reference-torch.json").stat().st_size, "bytes")
print(*[(case["off"], case["loss"]) for case in out["stories"]], sep="\n")
