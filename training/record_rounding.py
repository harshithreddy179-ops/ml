"""How coarse may the numbers of a language model be? For the laboratory about quantization.

    python3 training/record_rounding.py <folder with the NLTK Gutenberg texts> <next.pt, the exact weights>

Rounds every table of the story writer to 8, 7, ... 2 bits, with one scale for a whole table, for every row, or for every 32 numbers,
and lets each version read the held-out pages. Writes assets/data/rounding.json. The laboratory does the same rounding on the device.
Needs PyTorch, and stories.json with stories-next.bin from training/train_stories.py.
"""
import json
import pathlib
import re
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from record_block import file, pieces, scores, vocab, weights  # noqa: E402
from train_stories import BOOKS, DATA, LONG, Mini, clean  # noqa: E402

GROUP = 32


def rounded(table, bits, unit):
    """The nearest of the allowed values. The scale is chosen so that the largest number of each unit is hit exactly."""
    top = 2 ** (bits - 1) - 1
    rows, cols = table.shape
    if unit == "group":
        wide = F.pad(table, (0, -cols % GROUP)).view(rows, -1, GROUP)
        scale = wide.abs().amax(2, keepdim=True).clamp_min(1e-9) / top
        return ((wide / scale).round() * scale).view(rows, -1)[:, :cols]
    scale = (table.abs().amax(1, keepdim=True) if unit == "row" else table.abs().max()).clamp_min(1e-9) / top
    return (table / scale).round() * scale


def kilobytes(tables, bits, unit):
    count = {"table": lambda r, c: 1, "row": lambda r, c: r, "group": lambda r, c: r * -(-c // GROUP)}[unit]
    return sum((t.numel() * bits / 8 + 4 * count(*t.shape)) if t.dim() == 2 else t.numel() * 4 for t in tables) / 1000


if __name__ == "__main__":
    texts = [clean((raw := (pathlib.Path(sys.argv[1]) / f"{book}.txt").read_text(encoding="latin-1"))[raw.index("\n"):]) for book in BOOKS]
    ids = torch.tensor([i for w in re.findall(r" ?[a-z0-9']+| ?[^a-z0-9' ]| ", "¶".join(texts)) for i in pieces(w)])
    assert len(ids) == file["read"], "these are not the books of the training"
    pages = ids[: len(ids) // LONG * LONG].view(-1, LONG)
    held = pages[torch.arange(len(pages)) % 40 // 2 == 7]
    want, model = held[:, 1:].flatten(), Mini(vocab, True).eval()

    def test(state):
        model.load_state_dict(state)
        with torch.no_grad():
            out = scores(model, held[:, :-1], []).flatten(0, 1)
        return round(F.cross_entropy(out, want).item(), 4), out.argmax(1)

    exact = torch.load(sys.argv[2], weights_only=True)
    exact = exact.get("model", exact)
    loss, first = test(exact)
    stored, rows = weights("next", file["layout"]), []
    print("32 bits", loss, round(sum(t.numel() for t in stored.values()) * 4 / 1000), "KB")
    for unit in ("table", "row", "group"):
        for bits in range(8, 1, -1):
            value, choice = test({k: rounded(t, bits, unit) if t.dim() == 2 else t for k, t in stored.items()})
            rows.append({"unit": unit, "bits": bits, "loss": value, "same": round((choice == first).float().mean().item(), 3), "kb": round(kilobytes(stored.values(), bits, unit))})
            print(rows[-1])
    out = {"pages": len(held), "loss": loss, "kb": round(sum(t.numel() for t in stored.values()) * 4 / 1000), "group": GROUP, "rows": rows}
    (DATA / "rounding.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
