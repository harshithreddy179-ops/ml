"""Trains one small network eight times, seven of them with a mistake, and records the curves for "Training doctor".

    python3 training/record_training.py

Data: 1,797 handwritten digits, 8 by 8 pixels, from scikit-learn (E. Alpaydin and C. Kaynak, UCI, CC BY 4.0).
Writes assets/data/patients.json. Needs PyTorch and scikit-learn.
"""
import json
import pathlib

import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data" / "patients.json"
X, y = load_digits(return_X_y=True)
A, B, a, b = (torch.tensor(v) for v in train_test_split(X, y, test_size=450, random_state=0, stratify=y))
A, B, EPOCHS = A.float() / 16, B.float() / 16, 30


def run(hidden=64, rate=0.05, clear=True, rows=None, mixed=False, twice=False, batch=64, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))
    optimizer = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9)
    x, t = A[:rows], a[:rows]
    if mixed:                                                         # pictures and labels shuffled separately
        x = x[torch.randperm(len(x))]
    cost = (lambda s, t: F.cross_entropy(s.softmax(1), t)) if twice else F.cross_entropy
    curves = {"train": [], "val": [], "right": []}
    for epoch in range(EPOCHS):
        total = 0.0
        for part in torch.randperm(len(x)).split(batch):
            if clear:
                optimizer.zero_grad()
            loss = cost(model(x[part]), t[part])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(part)
        with torch.no_grad():
            scores = model(B)
            curves["train"].append(total / len(x))
            curves["val"].append(cost(scores, b).item())
            curves["right"].append((scores.argmax(1) == b).float().mean().item())
    return {k: [None if v != v or v > 1e6 else float(f"{v:.4g}") for v in c] for k, c in curves.items()}


patients = {"healthy": run(), "hot": run(rate=1.2), "cold": run(rate=0.0002), "nozero": run(clear=False), "overfit": run(hidden=512, rows=80, batch=8, rate=0.08, seed=1),
            "mixed": run(mixed=True), "twice": run(twice=True), "small": run(hidden=2)}
for name, p in patients.items():
    print(name.ljust(8), "train", p["train"][0], p["train"][4], p["train"][-1], " val", p["val"][0], min(v for v in p["val"] if v is not None), p["val"][-1], " right", p["right"][-1])
OUT.write_text(json.dumps({"about": "Recorded by training/record_training.py with PyTorch", "patients": patients}, separators=(",", ":")) + "\n")
print("wrote", OUT.name, OUT.stat().st_size, "bytes")
