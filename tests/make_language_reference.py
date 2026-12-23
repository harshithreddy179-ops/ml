"""Writes tests/reference-language.json: what well-known Python libraries answer on small examples.

The unit tests in tests/language.test.mjs hold the site's own JavaScript against these numbers.
Run it again only to change the examples (needs torch, transformers and scikit-learn):
python3 tests/make_language_reference.py
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from transformers import AutoTokenizer, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

ROOT = Path(__file__).resolve().parent
torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(0)
flat = lambda t: [round(v, 9) for v in torch.as_tensor(t).flatten().tolist()]
out = {}

# the tokenizer of GPT-2
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
texts = ["Hello world", "The strawberry isn't ripe; we'll wait 12,345 days.", "  two  spaces\nand a line", "नमस्ते दुनिया",
         "Grüße aus Köln 🙂🙂", "def f(x):\n    return x**2  # square", "antidisestablishmentarianism", "a\t\tb", "I'VE  ", "日本語のテキスト"]
out["tokens"] = [[text, tok(text).input_ids] for text in texts]

# the loss of CLIP for a table of cosines
cos = torch.tensor(rng.uniform(-1, 1, (5, 5)).round(4))
logits, right = 12 * cos, torch.arange(5)
out["contrast"] = {"cos": cos.tolist(), "scale": 12, "loss": round(((F.cross_entropy(logits, right) + F.cross_entropy(logits.T, right)) / 2).item(), 9)}

# choosing a token: temperature, then top-k, then top-p, as in the transformers library
scores = torch.tensor(np.sort(rng.normal(0, 2, 40))[::-1].copy().round(4))[None]
cases = []
for heat, k, p in [(1, None, None), (0.7, None, None), (1.5, 8, None), (1, None, 0.6), (0.8, None, 0.9), (1.3, 5, 0.999)]:
    s = TemperatureLogitsWarper(float(heat))(None, scores) if heat != 1 else scores
    s = TopKLogitsWarper(k)(None, s) if k else s
    s = TopPLogitsWarper(p)(None, s) if p else s
    cases.append({"heat": heat, "k": k, "p": p, "chance": flat(s.softmax(-1))})
out["dice"] = {"scores": scores[0].tolist(), "cases": cases}

# agreement beyond luck
a, b = rng.integers(0, 2, 30).tolist(), rng.integers(0, 2, 30).tolist()
out["kappa"] = {"a": a, "b": b, "kappa": round(cohen_kappa_score(a, b), 9)}

# rounding with one ruler for each group of 32
values = torch.tensor(rng.normal(0, 1, (3, 70)).round(4))
rows = []
for row in values:
    for part in row.split(32):
        step = part.abs().max() / 7
        rows += (torch.round(part / step) * step).tolist()
out["rounding"] = {"values": flat(values), "cols": 70, "bits": 4, "group": [round(v, 9) for v in rows]}

(ROOT / "reference-language.json").write_text(json.dumps(out, ensure_ascii=False) + "\n")
print("wrote reference-language.json", (ROOT / "reference-language.json").stat().st_size, "bytes", [len(t) for _, t in out["tokens"]])
