"""Trains the little date translator of the laboratory "Looking back while writing". Writes assets/data/dates.json.

    python3 training/train_dates.py

Input: a date the way people write it, one character at a time. Output: the same date as year-month-day.
Encoder: a GRU that reads in both directions. Decoder: a GRU with attention. All dates are made up by this program.
Dates used for testing never appear in training. Every weight is stored as one byte. Needs PyTorch.
"""
import base64
import datetime
import json
import pathlib
import random

import torch
import torch.nn.functional as F
from torch import nn

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data" / "dates.json"
INPUT, OUTPUT = " abcdefghijklmnopqrstuvwxyz0123456789,./-", "0123456789-^"        # space fills up, ^ starts the answer
LONG, HIDE = 32, 32
MONTHS = "january february march april may june july august september october november december".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()


def write(day, r):
    d, y, m = day.day, day.year, MONTHS[day.month - 1]
    short, end = m[:3], "th" if 10 < d < 14 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    name = r.choice([m, m, short])
    text = r.choice([f"{d} {name} {y}", f"{d}{end} {name} {y}", f"{name} {d}, {y}", f"{name} {d} {y}", f"{name} {d}{end}, {y}", f"{d}{end} of {m} {y}", f"{y} {name} {d}", f"{d}.{day.month}.{y}", f"{d}/{day.month}/{y}", f"{d}-{short}-{y}"])
    if r.random() < 0.15 and text[0] != str(y)[0]:
        text = r.choice([DAYS[day.weekday()], DAYS[day.weekday()][:3]]) + r.choice([", ", " "]) + text
    return text


def batch(days, r, size):
    pairs = [(write(d, r), d.isoformat()) for d in r.choices(days, k=size)]
    x = torch.tensor([[INPUT.index(c) for c in a.ljust(LONG)[:LONG]] for a, _ in pairs])
    return x, torch.tensor([[OUTPUT.index(c) for c in "^" + b] for _, b in pairs]), pairs


class Translator(nn.Module):
    def __init__(self):
        super().__init__()
        self.read = nn.Embedding(len(INPUT), 16)
        self.encoder = nn.GRU(16, HIDE, batch_first=True, bidirectional=True)
        self.begin = nn.Linear(2 * HIDE, HIDE)
        self.said = nn.Embedding(len(OUTPUT), 12)
        self.query = nn.Linear(HIDE, 2 * HIDE, bias=False)
        self.decoder = nn.GRUCell(12 + 2 * HIDE, HIDE)
        self.out = nn.Linear(3 * HIDE, len(OUTPUT))

    def forward(self, x, y=None):
        notes, _ = self.encoder(self.read(x))                                  # one note for every character
        state = torch.tanh(self.begin(notes[:, -1]))
        said, scores, looks = torch.full((len(x),), OUTPUT.index("^")), [], []
        for step in range(10):
            weight = (notes @ self.query(state)[:, :, None])[..., 0].softmax(1)    # where to look, decided before writing
            context = (weight[:, None] @ notes)[:, 0]
            state = self.decoder(torch.cat([self.said(said), context], 1), state)
            scores.append(self.out(torch.cat([state, context], 1)))
            looks.append(weight)
            said = y[:, step + 1] if y is not None else scores[-1].argmax(1)
        return torch.stack(scores, 1), torch.stack(looks, 1)


if __name__ == "__main__":
    torch.manual_seed(1)
    r = random.Random(1)
    start = datetime.date(1950, 1, 1)
    days = [start + datetime.timedelta(k) for k in range((datetime.date(2050, 1, 1) - start).days)]
    r.shuffle(days)
    test, train = days[:3000], days[3000:]
    model = Translator()
    steps = 5000
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 6e-3, total_steps=steps)
    for step in range(1, steps + 1):
        x, y, _ = batch(train, r, 128)
        scores, _ = model(x, y)
        loss = F.cross_entropy(scores.flatten(0, 1), y[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        plan.step()
        if step % 1000 == 0:
            print(step, f"loss {loss.item():.4f}", flush=True)
    parts = {}
    for name, p in model.named_parameters():
        unit = float(p.detach().abs().max()) / 127
        whole = (p.detach() / unit).round().clamp(-127, 127)
        p.data = whole * unit
        parts[name] = {"shape": list(p.shape), "step": round(unit, 8), "bytes": base64.b64encode(whole.to(torch.int8).numpy().tobytes()).decode()}
    x, y, pairs = batch(test, random.Random(2), 3000)
    with torch.no_grad():
        guess, look = model(x)
    right = (guess.argmax(2) == y[:, 1:]).all(1)
    print("numbers:", sum(p.numel() for p in model.parameters()), " completely right on dates it has never seen:", round(right.float().mean().item(), 4))
    for i in range(6):
        print(pairs[i][0].ljust(32), "".join(OUTPUT[k] for k in guess[i].argmax(1)), pairs[i][1])
    OUT.write_text(json.dumps({"about": "Trained by training/train_dates.py on made-up dates", "input": INPUT, "output": OUTPUT, "long": LONG, "accuracy": round(right.float().mean().item(), 4), "tested": len(right), "size": sum(p.numel() for p in model.parameters()), "parts": parts}, separators=(",", ":")) + "\n")
    print("wrote", OUT.name, OUT.stat().st_size, "bytes")
