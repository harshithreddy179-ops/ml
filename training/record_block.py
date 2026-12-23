"""Measures the story writer with every combination of its parts switched off. For the laboratory "Take a transformer apart".

    python3 training/record_block.py <folder with the NLTK Gutenberg texts> [--pages]

Nine switches: the places, and in each of the four blocks "look around" (attention) and "think" (the feed-forward part). That makes
512 models. Each one reads the same held-out pages, which the model never saw in training, and guesses every next piece.
Writes assets/data/block.json: the average surprise (loss) of all 512, two simple rivals, and the pages that the laboratory shows.
Needs PyTorch, and stories.json with stories-next.bin from training/train_stories.py. Takes a few minutes.
"""
import json
import pathlib
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_stories import BOOKS, DATA, LONG, Mini, clean  # noqa: E402

file = json.loads((DATA / "stories.json").read_text())
tokens, rank, vocab = file["tokens"], {m: i for i, m in enumerate(file["merges"])}, len(file["tokens"]) + 1
number = {t: i for i, t in enumerate(tokens)}


def pieces(word, known={}):
    if word not in known:
        parts = list(word)
        while len(parts) > 1:
            order = [rank.get(f"{a}\t{b}", 10 ** 9) for a, b in zip(parts, parts[1:])]
            i = int(np.argmin(order))
            if order[i] == 10 ** 9:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        known[word] = [number[p] for p in parts]
    return known[word]


def weights(name, layout):
    raw, at, parts = (DATA / f"stories-{name}.bin").read_bytes(), 0, {}
    for key, shape in layout:
        rows, size = shape[0] if len(shape) == 2 else 1, int(np.prod(shape))
        scale = np.frombuffer(raw, "<f4", rows, at)[:, None]
        parts[key] = torch.tensor((np.frombuffer(raw, "i1", size, at + 4 * rows).reshape(rows, -1) * scale).reshape(shape), dtype=torch.float32)
        at += 4 * rows + size
        at += -at % 4
    return parts


@torch.no_grad()
def scores(model, ids, off):
    """The normal way through the model, except that the parts in `off` add nothing."""
    x = model.words(ids)
    if 0 not in off:
        x = x + model.places(torch.arange(ids.shape[1]))
    for i, block in enumerate(model.blocks):
        n, t, wide = x.shape
        if 1 + 2 * i not in off:
            q, k, v = block.qkv(block.norm1(x)).view(n, t, 3, file["heads"], -1).permute(2, 0, 3, 1, 4)
            x = x + block.join(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(n, t, wide))
        if 2 + 2 * i not in off:
            x = x + block.down(F.relu(block.up(block.norm2(x))))
    return model.norm(x) @ model.words.weight.T


if __name__ == "__main__":
    texts = [clean((raw := (pathlib.Path(sys.argv[1]) / f"{book}.txt").read_text(encoding="latin-1"))[raw.index("\n"):]) for book in BOOKS]
    ids = torch.tensor([i for w in re.findall(r" ?[a-z0-9']+| ?[^a-z0-9' ]| ", "¶".join(texts)) for i in pieces(w)])
    assert len(ids) == file["read"], "these are not the books of the training"
    pages = ids[: len(ids) // LONG * LONG].view(-1, LONG)
    test = torch.arange(len(pages)) % 40 // 2 == 7                                # the same held-out pages as in the training
    held, seen = pages[test], pages[~test].flatten()
    model = Mini(vocab, True).eval()
    model.load_state_dict(weights("next", file["layout"]))
    want = held[:, 1:].flatten()

    def loss(off):
        return F.cross_entropy(scores(model, held[:, :-1], off).flatten(0, 1), want).item()

    print("complete model on", len(held), "held-out pages:", round(loss(set()), 4))
    count = torch.bincount(seen, minlength=vocab) + 0.1
    usual = -(count / count.sum()).log()[want].mean().item()
    pair = torch.zeros(vocab, vocab).index_put_((seen[:-1], seen[1:]), torch.ones(len(seen) - 1), accumulate=True)
    after = (pair + 20 * count / count.sum()) / (pair.sum(1, keepdim=True) + 20)
    last = -after[held[:, :-1].flatten(), want].log().mean().item()
    print("only how often each piece occurs:", round(usual, 3), " only the piece before:", round(last, 3))
    old = DATA / "block.json"
    table = json.loads(old.read_text())["loss"] if "--pages" in sys.argv else []   # --pages: only choose the pages again
    for code in range(len(table), 512):
        table.append(round(loss({p for p in range(9) if code >> p & 1}), 3))
        if code % 64 == 63:
            print(code + 1, "of 512", flush=True)
    # Pages for the screen: they begin with a sentence, belong to different stories, and are about as hard as the average.
    shown, twins = [], pages[test].view(-1, 2 * LONG)                            # held-out pages come in pairs of neighbours
    for name in ("alice", "buster", "jackal|fairy|princess|tailor|fox", "mother"):
        found = []
        for row in twins:
            for at in range(1, LONG):
                page = row[at:at + LONG]
                words = "".join(tokens[i] for i in page)
                if tokens[row[at - 1]] == "¶" and re.search(name, words) and not any(set(page.tolist()) == set(s) for s in shown):
                    found.append((abs(F.cross_entropy(scores(model, page[None, :-1], set())[0], page[1:]).item() - table[0]), page.tolist()))
        if found:
            shown.append(min(found)[1])
    out = {"about": "Recorded by training/record_block.py", "pages": len(held), "loss": table, "usual": round(usual, 3), "last": round(last, 3), "texts": shown}
    (DATA / "block.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    single = {p: table[1 << p] for p in range(9)}
    print("one part off:", single)
    trios = sorted((table[511 ^ sum(1 << p for p in keep)], keep) for keep in __import__("itertools").combinations(range(9), 3))
    print("best three parts:", trios[:4], " nothing at all:", table[511])
    for page in shown:
        print("page:", "".join(tokens[i] for i in page))
