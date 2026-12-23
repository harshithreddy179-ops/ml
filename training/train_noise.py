"""Trains the small picture generator of the laboratory "Pictures out of noise" and measures what it can do.

    python3 training/train_noise.py <folder with the four MNIST files> <working folder>

Data: MNIST, Yann LeCun and Corinna Cortes, CC BY-SA 3.0, reduced to 16 by 16 pixels.
A U-Net sees a digit covered in noise, the amount of noise, and which digit is wanted. It learns to say what is noise and what is digit.
For one picture in ten the wanted digit is hidden from it, so that it can also draw without being told what (classifier-free guidance).
Writes assets/data/noise.json and noise.bin (one byte per weight). Needs PyTorch. Takes about half an hour on four processor cores.
"""
import base64
import gzip
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DATA = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"
SIDE, WIDTHS, COND, WAVES, NOBODY = 16, (24, 48, 64), 64, 16, 10


def mnist(folder, part):
    read = lambda name, skip: np.frombuffer(gzip.open(pathlib.Path(folder) / name).read(), np.uint8)[skip:]
    x = torch.tensor(read(f"{part}-images-idx3-ubyte.gz", 16).reshape(-1, 1, 28, 28).copy()).float() / 255
    small = F.avg_pool2d(F.pad(x, (2, 2, 2, 2)), 2)                      # 28 pixels plus a border make 32, and half of that is 16
    return (small * 1.15).clamp(0, 1) * 2 - 1, torch.tensor(read(f"{part}-labels-idx1-ubyte.gz", 8).astype(np.int64))


def keep(t):
    """How much of the picture is left at time t, and how much noise there is. The squares add up to 1."""
    a = (t + 0.008) / 1.008 * math.pi / 2
    return torch.cos(a), torch.sin(a)


class Res(nn.Module):
    """Two convolutions with a shortcut. Time and digit turn each map up or down."""

    def __init__(self, a, b):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, a), nn.Conv2d(a, b, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, b), nn.Conv2d(b, b, 3, padding=1)
        self.dial = nn.Linear(COND, 2 * b)
        self.short = nn.Conv2d(a, b, 1) if a != b else None

    def forward(self, x, c):
        h = self.conv1(F.silu(self.norm1(x)))
        gain, shift = self.dial(c)[:, :, None, None].chunk(2, 1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + gain) + shift))
        return h + (self.short(x) if self.short else x)


class Painter(nn.Module):
    def __init__(self):
        super().__init__()
        a, b, c = WIDTHS
        self.time, self.digit, self.mix = nn.Linear(2 * WAVES, COND), nn.Embedding(11, COND), nn.Linear(COND, COND)
        self.start = nn.Conv2d(1, a, 3, padding=1)
        self.down1, self.down2, self.deep = Res(a, a), Res(a, b), Res(b, c)
        self.up2, self.up1 = Res(c + b, b), Res(b + a, a)
        self.norm, self.end = nn.GroupNorm(8, a), nn.Conv2d(a, 1, 3, padding=1)

    def forward(self, x, t, digit):
        waves = t[:, None] * (2.0 ** torch.linspace(0, 8, WAVES))[None] * math.pi / 2
        c = F.silu(self.time(torch.cat([torch.sin(waves), torch.cos(waves)], 1)) + self.digit(digit))
        c = F.silu(self.mix(c))
        one = self.down1(self.start(x), c)
        two = self.down2(F.avg_pool2d(one, 2), c)
        low = self.deep(F.avg_pool2d(two, 2), c)
        h = self.up2(torch.cat([F.interpolate(low, scale_factor=2), two], 1), c)
        h = self.up1(torch.cat([F.interpolate(h, scale_factor=2), one], 1), c)
        return self.end(F.silu(self.norm(h)))


def loss_of(model, x, y, r):
    """The target is a mixture of noise and picture (called v). Picture and noise can both be calculated from it, and it behaves well at every time."""
    t, noise = torch.rand(len(x), generator=r), torch.randn(x.shape, generator=r)
    a, b = (v[:, None, None, None] for v in keep(t))
    y = torch.where(torch.rand(len(x), generator=r) < 0.1, NOBODY, y)
    return F.mse_loss(model(a * x + b * noise, t, y), a * noise - b * x)


@torch.no_grad()
def paint(model, digits, steps=25, guide=2.0, noise=None, r=None, path=False):
    """From pure noise to a picture (DDIM). At each step: guess the finished picture, then go back to a little less noise."""
    x = torch.randn(len(digits), 1, SIDE, SIDE, generator=r) if noise is None else noise
    seen, times = [], torch.linspace(1, 0, steps + 1)
    for now, then in zip(times[:-1], times[1:]):
        t = now.expand(len(x))
        v = model(x, t, digits)
        if guide != 1:
            v = (1 - guide) * model(x, t, torch.full_like(digits, NOBODY)) + guide * v
        a, b = keep(now)
        clean, dirt = (a * x - b * v).clamp(-1, 1), None
        dirt = (x - a * clean) / b
        a, b = keep(then)
        x = a * clean + b * dirt
        seen.append(clean)
    return (clean, seen) if path else clean


def pack(model):
    """One byte per weight, one scale per row."""
    out, layout = bytearray(), []
    for name, p in model.named_parameters():
        table = p.detach().reshape(p.shape[0], -1) if p.dim() > 1 else p.detach().view(1, -1)
        scale = table.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
        whole = (table / scale).round()
        p.data = (whole * scale).view_as(p)
        layout.append([name, list(table.shape)])
        out += scale.to(torch.float32).numpy().tobytes() + whole.to(torch.int8).numpy().tobytes()
        out += b"\0" * (-len(out) % 4)
    return bytes(out), layout


if __name__ == "__main__":
    work = pathlib.Path(sys.argv[2])
    x, y = mnist(sys.argv[1], "train")
    held_x, held_y = mnist(sys.argv[1], "t10k")
    torch.manual_seed(0)
    model, r = Painter(), torch.Generator().manual_seed(0)
    print("numbers to learn:", sum(p.numel() for p in model.parameters()), flush=True)
    steps, start = 14000, time.time()
    slow = {k: v.clone() for k, v in model.state_dict().items()}         # a slow average of the weights paints cleaner pictures
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps, pct_start=0.05)
    for step in range(1, steps + 1):
        at = torch.randint(len(x), (128,), generator=r)
        loss = loss_of(model, x[at], y[at], r)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        plan.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                slow[k].lerp_(v, 0.004 if step > 1000 else 0.05)
        if step % 1000 == 0:
            now = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(slow)
            with torch.no_grad():
                held = loss_of(model, held_x[:4000], held_y[:4000], torch.Generator().manual_seed(5)).item()
            torch.save(slow, work / "painter.pt")
            model.load_state_dict(now)
            print(step, f"loss {loss.item():.4f}, held-out {held:.4f}, {time.time() - start:.0f} s", flush=True)
