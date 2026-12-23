"""Records three real training runs for the laboratory about early stopping.

    python3 training/record_stopping.py

600 handwritten digits from scikit-learn, of which 0%, 15% or 30% carry a careless label. One hidden layer of 128 neurons,
AdamW, 150 epochs. After every epoch: the loss on the training pictures, the loss on 150 correctly labelled pictures that are
used to decide when to stop, and the share of 797 test pictures that are read correctly. Writes assets/data/stopping.json.
Needs PyTorch and scikit-learn. Takes about a minute.
"""
import json
import pathlib

import torch
from sklearn.datasets import load_digits
from torch import nn

torch.set_num_threads(2)
X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
runs = {}
for name, careless in [("clean", 0.0), ("some", 0.15), ("many", 0.3)]:
    torch.manual_seed(4)
    rows = torch.randperm(len(X))
    train, check, test = rows[:600], rows[600:750], rows[1000:]
    labels = y.clone()
    wrong = train[torch.rand(len(train)) < careless]
    labels[wrong] = torch.randint(0, 10, (len(wrong),))
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    record = {"train": [], "check": [], "test": []}
    for epoch in range(150):
        for batch in train[torch.randperm(len(train))].split(32):
            loss = loss_function(model(X[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            record["train"].append(round(loss_function(model(X[train]), labels[train]).item(), 3))
            record["check"].append(round(loss_function(model(X[check]), y[check]).item(), 4))
            record["test"].append(round((model(X[test]).argmax(1) == y[test]).float().mean().item(), 4))
    record["wrong"] = int((labels[train] != y[train]).sum())
    runs[name] = record
    best = min(range(150), key=lambda e: record["check"][e])
    print(name, record["wrong"], "wrong labels; best epoch", best + 1, "test then", record["test"][best], "test at the end", record["test"][-1])

pathlib.Path(__file__).resolve().parent.parent.joinpath("assets/data/stopping.json").write_text(json.dumps(runs, separators=(",", ":")) + "\n")
