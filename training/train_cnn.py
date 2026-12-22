"""Trains the two digit readers of the laboratory "Inside a small CNN" and writes assets/data/cnn.json.

    python3 training/train_cnn.py <folder with the four MNIST files>

Data: MNIST, Yann LeCun and Corinna Cortes, CC BY-SA 3.0. The files are the ones torchvision downloads
(https://ossci-datasets.s3.amazonaws.com/mnist/). Needs PyTorch.

Two networks of almost the same size learn from the same pictures:
- a CNN: 8 filters, pooling, 16 filters, pooling, 10 scores (5,994 numbers)
- a plain network: 784 inputs, 8 hidden neurons, 10 scores (6,370 numbers)
Every weight is stored as one byte, and the accuracy in the file is measured with those rounded weights.
"""
import base64
import gzip
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data" / "cnn.json"
folder = pathlib.Path(sys.argv[1])


def read(name, start, shape):
    raw = np.frombuffer(gzip.open(folder / name).read(), np.uint8, offset=start)
    return torch.tensor(raw.reshape(shape).copy())


train_x, train_y = read("train-images-idx3-ubyte.gz", 16, (-1, 1, 28, 28)) / 255, read("train-labels-idx1-ubyte.gz", 8, (-1,)).long()
test_x, test_y = read("t10k-images-idx3-ubyte.gz", 16, (-1, 1, 28, 28)) / 255, read("t10k-labels-idx1-ubyte.gz", 8, (-1,)).long()


def bend(x):
    """Turned, slanted, stretched, thinner or bolder copies. No shifts beyond one pixel: the laboratory is about shifts."""
    n = len(x)
    turn, slant = torch.empty(n).uniform_(-0.2, 0.2), torch.empty(n).uniform_(-0.25, 0.25)
    wide, tall = torch.empty(n).uniform_(0.88, 1.12), torch.empty(n).uniform_(0.88, 1.12)
    move = torch.empty(n, 2).uniform_(-1 / 14, 1 / 14)
    theta = torch.stack([torch.stack([wide * turn.cos(), slant - turn.sin(), move[:, 0]], 1), torch.stack([turn.sin(), tall * turn.cos(), move[:, 1]], 1)], 1)
    bent = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    return bent.clamp(0, 1) ** torch.empty(n, 1, 1, 1).uniform_(-0.5, 0.5).exp()


def cnn():
    return nn.Sequential(nn.Conv2d(1, 8, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(256, 10))


def plain():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 8), nn.ReLU(), nn.Linear(8, 10))


def accuracy(model, x):
    model.eval()
    with torch.no_grad():
        return float((model(x).argmax(1) == test_y).float().mean())


def train(model, epochs, seed=0):
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    steps = epochs * (len(train_x) // 128)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 6e-3, total_steps=steps)
    for epoch in range(epochs):
        model.train()
        for rows in torch.randperm(len(train_x))[: len(train_x) // 128 * 128].view(-1, 128):
            loss = F.cross_entropy(model(bend(train_x[rows])), train_y[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            plan.step()
        print(f"epoch {epoch + 1}: test accuracy {accuracy(model, test_x):.4f}", flush=True)
    return model


def rounded(model):
    """Stores each weight table as signed bytes and puts the rounded values back into the model."""
    parts = []
    for p in model.parameters():
        step = float(p.detach().abs().max()) / 127
        whole = (p.detach() / step).round().clamp(-127, 127)
        p.data = whole * step
        parts.append({"shape": list(p.shape), "step": round(step, 8), "bytes": base64.b64encode(whole.to(torch.int8).numpy().tobytes()).decode()})
    return parts


def shifted(x, dx, dy=0):
    out = torch.zeros_like(x)
    out[..., max(0, dy):28 + min(0, dy), max(0, dx):28 + min(0, dx)] = x[..., max(0, -dy):28 - max(0, dy), max(0, -dx):28 - max(0, dx)]
    return out


torch.manual_seed(0)
models = {"cnn": train(cnn(), 8), "plain": train(plain(), 8)}
file = {"about": "Trained by training/train_cnn.py on MNIST (Y. LeCun and C. Cortes, CC BY-SA 3.0)"}
for name, model in models.items():
    parts = rounded(model)
    file[name] = {"parts": parts, "size": sum(p.numel() for p in model.parameters()), "accuracy": round(accuracy(model, test_x), 4),
                  "shifted": [round(np.mean([accuracy(model, shifted(test_x, k)), accuracy(model, shifted(test_x, -k)), accuracy(model, shifted(test_x, 0, k)), accuracy(model, shifted(test_x, 0, -k))]), 4) for k in range(9)]}
    print(name, file[name]["size"], "numbers, accuracy", file[name]["accuracy"], "after shifts of 0 to 8 pixels", file[name]["shifted"])

# Two test pictures of every digit, and four that the CNN gets wrong. One hexadecimal character per pixel.
with torch.no_grad():
    guess = models["cnn"](test_x).argmax(1)
rng = np.random.default_rng(4)
rows = [int(i) for d in range(10) for i in rng.choice(np.flatnonzero((test_y == d).numpy() & (guess == d).numpy()), 2, replace=False)]
rows += [int(i) for i in rng.choice(np.flatnonzero((guess != test_y).numpy()), 4, replace=False)]
file["samples"] = [{"digit": int(test_y[i]), "pixels": "".join("0123456789abcdef"[int(v)] for v in (test_x[i] * 15).round().flatten())} for i in rows]
OUT.write_text(json.dumps(file, separators=(",", ":")) + "\n")
print("wrote", OUT.name, OUT.stat().st_size, "bytes")
