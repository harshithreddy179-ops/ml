"""Packs the picture generator for the page and measures it, for the laboratories "Pictures out of noise" and "Which picture is better?".

    python3 training/measure_noise.py <folder with the four MNIST files> <working folder with painter.pt>

A small network that recognises 16 by 16 digits is the judge. For every setting 1,000 digits are painted (100 of each) and compared
with 4,000 real ones from the held-out part of MNIST: how many does the judge read as the wanted digit, how different are pictures of
the same digit, and how far are both clouds of pictures from each other (the Frechet distance, in the 64 features of the judge)? The
yardstick is a line for 1,000 other real digits, also held out. The held-out digits are shuffled first, because the first half of that
file was written by other people than the second. Also: is a painted digit closer to a training picture than a real new digit is? Writes assets/data/noise.bin, noise.json and painted.bin (the pictures for the votes).
"""
import json
import pathlib
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_noise import DATA, NOBODY, SIDE, WIDTHS, Painter, mnist, pack, paint  # noqa: E402

GUIDES, STEPS = [0, 1, 2, 4, 8], [2, 5, 10, 25, 50]
VOTES = [(1, 25), (2, 25), (8, 25), (2, 5), (2, 2)]                                # guidance and steps of the pictures for the votes


class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        self.see = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 16, 64), nn.ReLU())
        self.say = nn.Linear(64, 10)

    def forward(self, x):
        return self.say(self.see(x))


def root(m):
    value, axes = torch.linalg.eigh(m)
    return axes @ torch.diag(value.clamp_min(0).sqrt()) @ axes.T


def frechet(a, b):
    """Distance between two clouds, each described by its middle and its spread."""
    ma, mb, ca, cb = a.mean(0), b.mean(0), torch.cov(a.T), torch.cov(b.T)
    half = root(ca)
    return (((ma - mb) ** 2).sum() + torch.trace(ca + cb - 2 * root(half @ cb @ half))).item()


def variety(feature, digits):
    """Mean distance between pictures of the same digit."""
    return sum(torch.pdist(feature[digits == d]).mean().item() for d in range(10)) / 10


if __name__ == "__main__":
    work = pathlib.Path(sys.argv[2])
    (x, y), (held_x, held_y) = mnist(sys.argv[1], "train"), mnist(sys.argv[1], "t10k")
    torch.manual_seed(1)
    judge, r = Judge(), torch.Generator().manual_seed(1)
    if (work / "judge.pt").exists():
        judge.load_state_dict(torch.load(work / "judge.pt", weights_only=True))
    else:
        steps = 2500
        optimizer = torch.optim.AdamW(judge.parameters(), lr=3e-3, weight_decay=0.01)
        plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps)
        for _ in range(steps):
            at = torch.randint(len(x), (128,), generator=r)
            loss = F.cross_entropy(judge(x[at]), y[at])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            plan.step()
        torch.save(judge.state_dict(), work / "judge.pt")
    judge.eval()
    with torch.no_grad():
        right = (judge(held_x).argmax(1) == held_y).float().mean().item()
    print("the judge reads", round(100 * right, 2), "% of the held-out digits", flush=True)
    model = Painter().eval()
    model.load_state_dict(torch.load(work / "painter.pt", weights_only=True))
    raw, layout = pack(model)
    (DATA / "noise.bin").write_bytes(raw)
    print("noise.bin", len(raw), "bytes", flush=True)
    digits = torch.arange(10).repeat_interleave(100)
    mixed = torch.randperm(len(held_x), generator=torch.Generator().manual_seed(2))
    some = lambda part, count: torch.cat([held_x[part][held_y[part] == d][:count] for d in range(10)])
    real, rest = some(mixed[5000:], 100), some(mixed[:5000], 400)
    with torch.no_grad():
        real_f, rest_f = judge.see(real), judge.see(rest)
    near = lambda a: torch.cdist(a.flatten(1), x.flatten(1)).amin(1).mean().item()
    out = {"side": SIDE, "widths": WIDTHS, "layout": layout, "nobody": NOBODY, "judge": round(right, 4), "real": {"right": round((judge(real).argmax(1) == digits).float().mean().item(), 3), "variety": round(variety(real_f, digits), 2), "distance": round(frechet(real_f, rest_f), 2), "near": round(near(real), 2)}, "rows": []}
    print("real digits", out["real"], flush=True)
    votes = {}                                                                     # without guidance the digit is what the judge reads, because nobody asked for one
    for guide, steps in dict.fromkeys([(g, 25) for g in GUIDES] + [(2, s) for s in STEPS]):
        made = paint(model, digits, steps, guide, r=torch.Generator().manual_seed(7))
        with torch.no_grad():
            feature = judge.see(made)
            said = judge.say(feature).argmax(1)
        out["rows"].append({"guide": guide, "steps": steps, "right": round((said == digits).float().mean().item(), 3), "variety": round(variety(feature, digits if guide else said), 2), "distance": round(frechet(feature, rest_f), 2), "near": round(near(made), 2)})
        votes[(guide, steps)] = made
        print(out["rows"][-1], flush=True)
    chosen = torch.cat([votes[v].view(10, 100, -1)[:, :6] for v in VOTES] + [real.view(10, 100, -1)[:, :6]])     # settings and digits, six pictures each
    (DATA / "painted.bin").write_bytes(((chosen + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).numpy().tobytes())
    out["votes"] = [list(v) for v in VOTES] + ["real"]
    # one fixed start and what the page must calculate from it, for the test of the JavaScript version
    noise = torch.randn(1, 1, SIDE, SIDE, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        v = model(noise, torch.tensor([0.6]), torch.tensor([7]))
    out["check"] = {"noise": [round(k, 4) for k in noise.flatten().tolist()], "v": [round(k, 4) for k in v.flatten().tolist()]}
    (DATA / "noise.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print("wrote noise.json and painted.bin", (DATA / "painted.bin").stat().st_size)
