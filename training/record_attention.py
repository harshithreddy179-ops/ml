"""Records what every attention head of a real transformer looks at. Writes assets/data/heads.json for the laboratory "144 heads at work".

    python3 training/record_attention.py <en_core_web_trf model folder> <bryant-stories.txt>

Model: RoBERTa-base (Liu and others, 2019) as fine-tuned by Explosion for spaCy's English pipeline en_core_web_trf 3.8.0,
MIT licence. 12 layers with 12 heads each. Needs spacy, spacy-curated-transformers and torch.
Text for the measurements: Stories to Tell to Children, S. C. Bryant, 1918, public domain (Project Gutenberg, from the NLTK corpora).

Attention between word pieces is turned into attention between words: added up over the pieces that are
looked at, averaged over the pieces that look. <s> and </s>, the marks for start and end, are kept as "words".
"""
import base64
import json
import pathlib
import re
import sys
import warnings

import numpy as np
import spacy
import torch

warnings.filterwarnings("ignore")
OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data" / "heads.json"
nlp = spacy.load(sys.argv[1])
pipe = nlp.get_pipe("transformer")
network = next(n.shims[0]._model for n in pipe.model.walk() if n.shims)
seen = []


from curated_transformers.models import attention as layer  # noqa: E402

real = layer.ScaledDotProductAttention.forward


def watched(self, k, q, v, attn_mask):
    seen.append((q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5).softmax(-1).detach()[0].numpy())  # one sentence, no padding
    return real(self, k, q, v, attn_mask)


layer.ScaledDotProductAttention.forward = watched


def look(sentence):
    """Words with their marks, and attention[layer, head, looking word, looked-at word]."""
    seen.clear()
    doc = nlp(sentence)
    maps = np.stack(seen)                                                  # layers, heads, pieces, pieces
    owner, sizes = [0], np.asarray(doc._.trf_data.last_hidden_layer_state.lengths)
    for word, size in enumerate(sizes):
        owner += [word + 1] * int(size)
    owner = np.array(owner + [len(sizes) + 1])
    assert len(owner) == maps.shape[-1], (len(owner), maps.shape)
    join = np.eye(len(sizes) + 2)[owner]                                   # pieces, words
    return doc, np.einsum("lhpq,pw,qv->lhwv", maps, join / join.sum(0), join)


SENTENCES = [
    "The trophy did not fit into the suitcase because it was too big.",
    "She gave her brother a small red book.",
    "The children ate bread and honey in the garden.",
    "He opened the old door with a rusty key.",
    "My teacher was very proud of our work.",
    "The dog that chased the cats was tired.",
]
# Grammatical relations, in plain words. The first word looks at the second.
RELATIONS = {
    "det": "from “the” or “a” to its noun",
    "dobj": "from an object to its verb",
    "nsubj": "from a subject to its verb",
    "amod": "from an adjective to its noun",
    "pobj": "from a noun back to its preposition",
    "aux": "from a helping verb to the main verb",
    "poss": "from “my”, “her” or “our” to its noun",
    "conj": "from the second of a pair to the first",
    "acomp": "from the adjective after “was” to “was”",
}


def survey(sentences):
    """What each head does with its attention, measured over many sentences."""
    share = {k: np.zeros((12, 12)) for k in ("before", "after", "marks")}
    hits, count, offsets, words = {r: np.zeros((12, 12)) for r in RELATIONS}, dict.fromkeys(RELATIONS, 0), {r: {} for r in RELATIONS}, 0
    for sentence in sentences:
        doc, maps = look(sentence)
        n, at = len(doc), np.arange(len(doc))
        inner = maps[:, :, 1:-1]
        words += n
        share["marks"] += (inner[..., 0] + inner[..., -1]).sum(-1)
        share["after"] += inner[:, :, at[:-1], at[:-1] + 2].sum(-1)
        share["before"] += inner[:, :, at[1:], at[1:]].sum(-1)
        others = inner[..., 1:-1].copy()
        others[:, :, at, at] = 0
        favourite = others.argmax(-1)
        for word in doc:
            if word.dep_ in hits and word.head.i != word.i:
                hits[word.dep_] += favourite[:, :, word.i] == word.head.i
                count[word.dep_] += 1
                step = word.head.i - word.i
                offsets[word.dep_][step] = offsets[word.dep_].get(step, 0) + 1
    # The simplest rival: always look the same number of words to the left or right
    rival = {r: max(offsets[r].values()) / count[r] for r in RELATIONS}
    return {k: v / words for k, v in share.items()}, {r: hits[r] / count[r] for r in RELATIONS}, rival, count


if __name__ == "__main__":
    text = re.sub(r"\s+", " ", pathlib.Path(sys.argv[2]).read_text(encoding="latin-1")[3000:])
    stories = [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z"])', text)]
    stories = [s for s in stories if 6 <= len(s.split()) <= 22 and "--" not in s and s.count('"') % 2 == 0][:700]
    share, found, rival, count = survey(stories)
    heads = []
    for l in range(12):
        for h in range(12):
            best = max(RELATIONS, key=lambda r: found[r][l, h] - rival[r])
            entry = {k: round(float(v[l, h]), 2) for k, v in share.items()}
            if found[best][l, h] >= 0.6 and found[best][l, h] - rival[best] >= 0.15:
                entry |= {"job": best, "right": round(float(found[best][l, h]), 2), "rival": round(rival[best], 2)}
            heads.append(entry)
    sentences = []
    for sentence in SENTENCES:
        doc, maps = look(sentence)
        level = np.sqrt(maps).clip(0, 1) * 63                              # square root: small values stay visible
        sentences.append({"words": [w.text for w in doc], "maps": "".join(chr(48 + int(v)) for v in level.round().ravel())})
    OUT.write_text(json.dumps({"about": "RoBERTa-base in spaCy en_core_web_trf 3.8.0 (Explosion, MIT). Recorded by training/record_attention.py", "stories": len(stories), "jobs": {r: [RELATIONS[r], count[r]] for r in RELATIONS}, "heads": heads, "sentences": sentences}, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("wrote", OUT.name, OUT.stat().st_size, "bytes;", sum("job" in h for h in heads), "of 144 heads follow grammar better than a fixed step does")
