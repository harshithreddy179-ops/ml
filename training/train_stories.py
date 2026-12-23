"""Trains the two mini-transformers of the site on four children's books.

    python3 training/train_stories.py <folder with the NLTK Gutenberg texts> [folder for the exact weights]

Books, all in the public domain (Project Gutenberg, from the NLTK corpora): Alice's Adventures in Wonderland (Lewis Carroll, 1865),
Stories to Tell to Children (Sara Cone Bryant, 1918), The Adventures of Buster Bear (Thornton W. Burgess, 1920),
The Parent's Assistant (Maria Edgeworth, 1796).

- "next": reads only what stands to the left, and learns to say what comes next (like GPT).
- "gap": reads both sides, and learns to fill in hidden words (like BERT). It begins with the weights of the first one: on its own,
  a model this small spends most of its time only learning how often each token occurs.
Same books, same tokens, same size. Writes assets/data/stories.json (tokens and settings), stories-next.bin and stories-gap.bin
(weights, one byte each). Needs PyTorch. Takes about an hour on four processor cores.
"""
import collections
import json
import math
import pathlib
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DATA = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"
BOOKS = ["carroll-alice", "bryant-stories", "burgess-busterbrown", "edgeworth-parents"]
VOCAB, LONG, WIDE, HEADS, DEEP = 1536, 96, 128, 4, 4


def clean(text):
    text = re.sub(r"\r", "", text).lower()
    text = re.sub(r"[“”\"]|``|''", '"', text).replace("_", "").replace("*", "").replace("--", " - ")
    text = re.sub(r"\n\s*\n+", "¶", text)                                    # a new paragraph
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[^a-z0-9 .,;:!?'\"¶-]", "", text).replace("¶ ", "¶")


def learn_merges(text, size):
    """Byte pair encoding: join the most frequent pair of neighbours, again and again."""
    words = collections.Counter(re.findall(r" ?[a-z0-9']+| ?[^a-z0-9' ]| ", text))
    parts = {w: list(w) for w in words}
    tokens, merges = sorted({c for w in words for c in w}), []
    while len(tokens) < size:
        pairs = collections.Counter()
        for w, p in parts.items():
            for pair in zip(p, p[1:]):
                pairs[pair] += words[w]
        (a, b), _ = pairs.most_common(1)[0]
        merges.append((a, b))
        tokens.append(a + b)
        for p in parts.values():
            i = 0
            while i < len(p) - 1:
                if p[i] == a and p[i + 1] == b:
                    p[i:i + 2] = [a + b]
                i += 1
    return tokens, merges, parts


class Block(nn.Module):
    def __init__(self, causal, drop):
        super().__init__()
        self.causal, self.drop = causal, drop
        self.norm1, self.norm2 = nn.LayerNorm(WIDE), nn.LayerNorm(WIDE)
        self.qkv, self.join = nn.Linear(WIDE, 3 * WIDE), nn.Linear(WIDE, WIDE)
        self.up, self.down = nn.Linear(WIDE, 4 * WIDE), nn.Linear(4 * WIDE, WIDE)

    def forward(self, x):
        n, t, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, t, 3, HEADS, WIDE // HEADS).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, dropout_p=self.drop if self.training else 0.0)
        x = x + F.dropout(self.join(y.transpose(1, 2).reshape(n, t, WIDE)), self.drop, self.training)
        return x + F.dropout(self.down(F.relu(self.up(self.norm2(x)))), self.drop, self.training)


class Mini(nn.Module):
    def __init__(self, vocab, causal, drop=0.15):
        super().__init__()
        self.words, self.places = nn.Embedding(vocab, WIDE), nn.Embedding(LONG, WIDE)
        self.blocks, self.norm = nn.ModuleList(Block(causal, drop) for _ in range(DEEP)), nn.LayerNorm(WIDE)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * DEEP) if name.endswith(("join.weight", "down.weight")) else 0.02)

    def forward(self, ids):
        x = self.words(ids) + self.places(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.words.weight.T


def hide(rows, mask, r):
    """Hides one token in seven, as BERT does: mostly behind a mask, sometimes behind a random token, sometimes not at all."""
    chosen, dice = torch.rand(rows.shape, generator=r) < 0.15, torch.rand(rows.shape, generator=r)
    seen = torch.where(chosen & (dice < 0.8), mask, rows)
    seen = torch.where(chosen & (dice > 0.9), torch.randint(0, mask, rows.shape, generator=r), seen)
    return seen, torch.where(chosen, rows, -100)


def loss_of(model, data, starts, causal, mask, r):
    rows = data[starts[:, None] + torch.arange(LONG + 1)]
    if causal:
        return F.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten())
    seen, want = hide(rows[:, :-1], mask, r)
    return F.cross_entropy(model(seen)[:, :-1].flatten(0, 1), want[:, 1:].flatten())    # the answer for a gap is read one place earlier, as in the first model


def train(data, held, vocab, causal, steps, rate, seed=0, begin=None):
    torch.manual_seed(seed)
    model, r = Mini(vocab, causal), torch.Generator().manual_seed(seed)
    if begin:
        model.load_state_dict(begin)
    print("numbers:", sum(p.numel() for p in model.parameters()))
    big, rest = [p for p in model.parameters() if p.dim() == 2], [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": big, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0}], lr=rate, betas=(0.9, 0.98))
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.05)
    best, kept = 9e9, None
    for step in range(1, steps + 1):
        loss = loss_of(model, data, torch.randint(0, len(data) - LONG - 1, (48,), generator=r), causal, vocab - 1, r)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        plan.step()
        if step % 500 == 0:
            now = held_loss(model, held, causal, vocab - 1)
            print(step, f"training loss {loss.item():.3f}, on held-out pages {now:.3f}", flush=True)
            if now < best:
                best, kept = now, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(kept)
    return model, best


def held_loss(model, held, causal, mask):
    model.eval()
    with torch.no_grad():
        value = loss_of(model, held, torch.arange(0, len(held) - LONG - 1, LONG), causal, mask, torch.Generator().manual_seed(9)).item()
    model.train()
    return value


def pack(model, path):
    """One byte per weight, with one scale per row of each table. Puts the rounded weights back into the model."""
    out, layout = bytearray(), []
    for name, p in model.named_parameters():
        table = p.detach().view(p.shape[0], -1) if p.dim() == 2 else p.detach().view(1, -1)
        scale = table.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
        whole = (table / scale).round()
        p.data = (whole * scale).view_as(p)
        layout.append([name, list(p.shape)])
        out += scale.to(torch.float32).numpy().tobytes() + whole.to(torch.int8).numpy().tobytes()
        out += b"\0" * (-len(out) % 4)
    path.write_bytes(bytes(out))
    print("wrote", path.name, len(out), "bytes")
    return layout


if __name__ == "__main__":
    texts = []
    for book in BOOKS:
        raw = (pathlib.Path(sys.argv[1]) / f"{book}.txt").read_text(encoding="latin-1")
        texts.append(clean(raw[raw.index("\n"):]))
    everything = "¶".join(texts)
    tokens, merges, parts = learn_merges(everything, VOCAB - 1)
    number = {t: i for i, t in enumerate(tokens)}
    ids = torch.tensor([number[t] for w in re.findall(r" ?[a-z0-9']+| ?[^a-z0-9' ]| ", everything) for t in parts[w]])
    vocab = len(tokens) + 1                                                        # the last one is the mask
    print(len(everything), "characters,", len(ids), "tokens,", len(tokens), "kinds of token")
    pages = ids[: len(ids) // LONG * LONG].view(-1, LONG)
    test = torch.arange(len(pages)) % 40 // 2 == 7                                # two pages in forty are held out
    data, held = pages[~test].flatten(), pages[test].flatten()
    file = {"about": "Trained by training/train_stories.py on four children's books in the public domain", "tokens": tokens, "merges": ["\t".join(m) for m in merges], "long": LONG, "wide": WIDE, "heads": HEADS, "deep": DEEP, "read": len(ids)}
    begin = None
    for name, causal, steps, rate in [("next", True, 6000, 3e-3), ("gap", False, 3000, 1.2e-3)]:
        saved = pathlib.Path(sys.argv[2]) / f"{name}.pt" if len(sys.argv) > 2 else None    # a folder for the exact weights, to go on after a pause
        if saved and saved.exists():
            model = Mini(vocab, causal)
            model.load_state_dict(torch.load(saved, weights_only=True))
            loss = held_loss(model, held, causal, vocab - 1)
        else:
            model, loss = train(data, held, vocab, causal, steps, rate, begin=begin)
            if saved:
                torch.save(model.state_dict(), saved)
        begin = {k: v.clone() for k, v in model.state_dict().items()}
        file["layout"] = pack(model, DATA / f"stories-{name}.bin")
        after = held_loss(model, held, causal, vocab - 1)
        file[name] = {"loss": round(after, 3), "size": sum(p.numel() for p in model.parameters())}
        print(name, f"loss on held-out pages {loss:.3f}, with rounded weights {after:.3f}")
        model.eval()
        if causal:
            for prompt in ["once upon a time there was a little", '"what is the matter?" said the']:
                line = [number[t] for w in re.findall(r" ?[a-z0-9']+| ?[^a-z0-9' ]| ", prompt) for t in parts.get(w, list(w))]
                for _ in range(60):
                    with torch.no_grad():
                        p = (model(torch.tensor([line[-LONG:]]))[0, -1] / 0.7).softmax(0)
                    line.append(int(torch.multinomial(p, 1)))
                print("  ", "".join(tokens[i] if i < len(tokens) else "?" for i in line))
    (DATA / "stories.json").write_text(json.dumps(file, ensure_ascii=False, separators=(",", ":")) + "\n")
