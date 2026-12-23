"""Teaches the story writer five new voices without changing any of its numbers: LoRA, written from scratch.

    python3 training/train_voices.py <folder with the NLTK Gutenberg texts> <next.pt, the exact weights>

Voices, all in the public domain (Project Gutenberg, from the NLTK corpora): William Shakespeare (Hamlet, Macbeth, Julius Caesar),
the King James Bible, Moby-Dick by Herman Melville, Leaves of Grass by Walt Whitman, and Emma, Persuasion and Sense and Sensibility
by Jane Austen. Every table W of the four blocks gets a narrow detour: W x + B (A x), with A of size 4 x in and B of size out x 4.
Only A and B learn. Then Shakespeare again with other widths, and with all numbers free to change, for comparison.
Writes assets/data/voices.json and voices.bin (one byte for each number). Needs PyTorch. Takes about 40 minutes on four processor cores.
"""
import json
import pathlib
import re
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from record_block import file, pieces, vocab  # noqa: E402
from train_stories import DATA, LONG, Mini, clean, held_loss, loss_of  # noqa: E402

VOICES = {"Shakespeare": ["shakespeare-hamlet", "shakespeare-macbeth", "shakespeare-caesar"], "The Bible": ["bible-kjv"], "Moby-Dick": ["melville-moby_dick"], "Walt Whitman": ["whitman-leaves"], "Jane Austen": ["austen-emma", "austen-persuasion", "austen-sense"]}
HOME = ["carroll-alice", "bryant-stories", "burgess-busterbrown", "edgeworth-parents"]
TABLES, WIDTH, STEPS = ("qkv", "join", "up", "down"), 4, 1200


class Detour(nn.Module):
    """A linear layer that stays as it is, plus a narrow path beside it that starts at zero."""

    def __init__(self, layer, width):
        super().__init__()
        self.layer = layer
        self.a = nn.Parameter(torch.randn(width, layer.in_features) / layer.in_features ** 0.5)
        self.b = nn.Parameter(torch.zeros(layer.out_features, width))

    def forward(self, x):
        return self.layer(x) + (x @ self.a.T) @ self.b.T


def read(books, limit=None):
    texts = [clean((raw := (pathlib.Path(sys.argv[1]) / f"{b}.txt").read_text(encoding="latin-1"))[raw.index("\n"):]) for b in books]
    text = "¶".join(texts)[:limit]
    ids = torch.tensor([i for w in re.findall(r" ?[a-z0-9']+| ?[^a-z0-9' ]| ", text) for i in pieces(w)])
    pages = ids[: len(ids) // LONG * LONG].view(-1, LONG)
    test = torch.arange(len(pages)) % 40 // 2 == 7
    return pages[~test].flatten(), pages[test][:150].flatten()


def fresh(width):
    model = Mini(vocab, True, drop=0.0)
    model.load_state_dict(exact)
    if width:                                                        # everything is frozen; only the detours learn
        for p in model.parameters():
            p.requires_grad = False
        for block in model.blocks:
            for name in TABLES:
                setattr(block, name, Detour(getattr(block, name), width))
    return model


def teach(model, data, rate):
    torch.manual_seed(0)
    r, free = torch.Generator().manual_seed(0), [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(free, lr=rate, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=STEPS, pct_start=0.05)
    for _ in range(STEPS):
        loss = loss_of(model, data, torch.randint(0, len(data) - LONG - 1, (48,), generator=r), True, vocab - 1, r)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(free, 1.0)
        optimizer.step()
        plan.step()
    return sum(p.numel() for p in free)


def small(table):
    """One byte for each number, with one scale for every row."""
    scale = table.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
    whole = (table / scale).round()
    return whole * scale, scale.to(torch.float32).numpy().tobytes() + whole.to(torch.int8).numpy().tobytes()


if __name__ == "__main__":
    exact = torch.load(sys.argv[2], weights_only=True)
    home, texts = read(HOME)[1], {name: read(books, 900_000) for name, books in VOICES.items()}
    places = {"Children's books": home} | {name: held for name, (_, held) in texts.items()}
    row = lambda model: [round(held_loss(model, held, True, vocab - 1), 3) for held in places.values()]
    out = {"about": "Trained by training/train_voices.py", "width": WIDTH, "tables": TABLES, "texts": list(places), "voices": [], "losses": {"none": row(fresh(0))}, "widths": [], "all": {}}
    print("before", out["losses"]["none"], flush=True)
    raw = bytearray()
    for name, (data, _) in texts.items():
        model = fresh(WIDTH)
        count = teach(model, data, 4e-3)
        for block in model.blocks:
            for table in TABLES:
                part = getattr(block, table)
                part.a.data, one = small(part.a.detach())
                turned, two = small(part.b.detach().T)
                part.b.data = turned.T
                raw += one + two
        out["voices"].append({"name": name, "read": len(data)})
        out["losses"][name] = row(model)
        print(name, count, "numbers", out["losses"][name], flush=True)
    (DATA / "voices.bin").write_bytes(bytes(raw))
    write = lambda: (DATA / "voices.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    write()
    print("wrote voices.bin", len(raw), "bytes", flush=True)
    # one voice again with all numbers free to change, and with narrower and wider detours
    out["widths"].append([WIDTH, count, out["losses"]["Shakespeare"][1]])
    model = fresh(0)
    out["all"] = {"numbers": teach(model, texts["Shakespeare"][0], 1e-3), "losses": row(model)}
    print("all numbers free:", out["all"], flush=True)
    for width in (1, 2, 8, 16):
        model = fresh(width)
        count = teach(model, texts["Shakespeare"][0], 4e-3)
        out["widths"] = sorted(out["widths"] + [[width, count, round(held_loss(model, places["Shakespeare"], True, vocab - 1), 3)]])
        print("width", width, out["widths"], flush=True)
    write()
