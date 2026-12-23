"""Records searching, answering from a text, and grading. For the laboratories about search, retrieval and evaluation.

    node -e "import('./js/data/glossary.js').then((m) => console.log(JSON.stringify(m.GLOSSARY)))" > glossary.json
    python3 training/record_answers.py arrows <glossary.json> <folder with the NLTK Gutenberg texts>
    python3 training/record_answers.py finder <glossary.json>
    python3 training/record_answers.py chunks
    python3 training/record_answers.py grades

arrows  one fixed arrow for each of about 8,000 words, made by the large model and shrunk to 80 bytes, so that the page can search by meaning
finder  forty everyday questions to the glossary of this site, with the cosine between every question and every entry
chunks  sixteen questions to an invented handbook: which pieces are found for different sizes, and what the model answers with them
grades  sixteen answers with four automatic grades each

Models: GTR-T5-base (J. Ni and others, Google, 2021) turns a sentence into 768 numbers, Flan-T5-large (H. W. Chung and others, Google,
2022, 783 million numbers) answers. Both have the Apache 2.0 licence and come from the Hugging Face hub.
Questions, handbook and answers were written for this site. Writes assets/data/meaning.json, meaning.bin, finder.json, finder.bin, chunks.json and grades.json.
Needs PyTorch, transformers and sentence-transformers.
"""
import collections
import json
import math
import pathlib
import re
import sys

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DATA = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"
READER, WRITER = "sentence-transformers/gtr-t5-base", "google/flan-t5-large"

# question | the entries that answer it, best first
QUESTIONS = """my model memorised the examples and fails on new ones | overfitting generalization
the two classes are very unequal in size | imbalanced-data class-weight
how far do the numbers spread around their middle | standard-deviation variance
stop training at the right moment | early-stopping
how surprised was the model by the right answer | log-loss cross-entropy perplexity
draw hits against false alarms for every limit | roc-curve auc
how big should each step downhill be | learning-rate
start from a network that somebody else has already trained | transfer-learning fine-tuning pretraining
randomly switch off some neurons while learning | dropout
let many trees vote | random-forest bagging
turn a word into a list of numbers | embedding
put zeros around the edge of a picture | padding
the answer slipped into the inputs | data-leakage
how alike are two arrows if only their direction counts | cosine-similarity
compare a new page with the old one on real visitors | ab-test
recommend a film to somebody who has never rated one | cold-start
find groups without knowing them in advance | clustering unsupervised-learning k-means
half of the people earn less and half earn more | median
sales are always higher in december | seasonality
what share of the alarms was justified | precision
how many of the sick people did we find | recall
mirror and shift the photographs to get more of them | data-augmentation
the signal gets weaker and weaker on its way back through the layers | vanishing-gradient
a value far away from all the others | outlier anomaly-detection
the result turns round when you look at each group alone | simpsons-paradox
which words look at which other words | self-attention attention
punish large weights | regularization ridge lasso
pretend it is last year and forecast the following weeks | backtesting
how reliable is an average from a small sample | standard-error confidence-interval
squeeze many columns into two so that I can draw them | pca tsne umap
what is MASE | mase
formula of NDCG | ndcg
k-means | k-means
what does SGD stand for | sgd
Brier score | brier-score
explain the kernel of an SVM | kernel svm
ResNet | resnet skip-connection
Shapley | shapley-value
one-hot | one-hot
what is an f-string | f-string"""


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """The classic keyword score: rare words count more, repetition counts less and less, long texts get a small penalty."""

    def __init__(self, texts, k=1.2, b=0.75):
        self.docs = [collections.Counter(words(t)) for t in texts]
        self.long = [sum(d.values()) for d in self.docs]
        self.mean, self.k, self.b = sum(self.long) / len(texts), k, b
        in_how_many = collections.Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for w, n in in_how_many.items()}

    def scores(self, query):
        return [sum(self.idf[w] * d[w] * (self.k + 1) / (d[w] + self.k * (1 - self.b + self.b * n / self.mean)) for w in set(words(query)) if w in d) for d, n in zip(self.docs, self.long)]


def ranked(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


SIZE = 160


def arrows(glossary, books):
    """Static embeddings: the large model reads every word once, alone. Then the 768 numbers are reduced to the 160 directions
    in which words differ most (PCA, each divided by the root of its spread) and rounded to 4 bits."""
    root = DATA.parent.parent
    plain = lambda path: re.sub(r"```.*?```|\$\$.*?\$\$|\$.*?\$", " ", path.read_text(encoding="utf-8"), flags=re.S)
    site = collections.Counter(w for path in (root / "content").glob("*/*.md") for w in words(plain(path)))
    entries = json.loads(pathlib.Path(glossary).read_text())
    own = [w for e in entries for w in words(f"{e['term']} {e['plain']} {e['example'] or ''}")] + words(QUESTIONS)
    old = collections.Counter(w for path in pathlib.Path(books).glob("*.txt") for w in words(path.read_text(encoding="latin-1")))
    daily = [w.lower() for w in json.loads((DATA / "vectors.json").read_text())["words"].split()]
    known = [w for w in dict.fromkeys(own + [w for w, n in site.most_common() if n > 1] + daily + [w for w, _ in old.most_common(4000)]) if len(w) < 16]
    v = SentenceTransformer(READER, device="cpu").encode(known, convert_to_tensor=True, normalize_embeddings=True, batch_size=256)
    v = v - v.mean(0)
    _, spread, axes = torch.linalg.svd(v, full_matrices=False)
    v = v @ axes[:SIZE].T / spread[:SIZE].sqrt()
    v = (v / v.abs().amax(1, keepdim=True) * 7).round().to(torch.int8) + 8                 # 1 to 15, two numbers in one byte
    (DATA / "meaning.bin").write_bytes((v[:, 0::2] * 16 + v[:, 1::2]).to(torch.uint8).numpy().tobytes())
    (DATA / "meaning.json").write_text(json.dumps({"about": "One arrow for each word, made with GTR-T5-base by training/record_answers.py", "size": SIZE, "words": " ".join(known)}, separators=(",", ":")) + "\n")
    print(len(known), "words,", (DATA / "meaning.bin").stat().st_size, "bytes")


def finder(glossary):
    entries = json.loads(pathlib.Path(glossary).read_text())
    texts, ids = [f"{e['term']}: {e['plain']}" for e in entries], [e["id"] for e in entries]
    asked = [(q.strip(), [ids.index(i) for i in a.split()]) for q, a in (line.split("|") for line in QUESTIONS.splitlines())]
    model = SentenceTransformer(READER, device="cpu")
    docs, questions = (model.encode(x, convert_to_tensor=True, normalize_embeddings=True) for x in (texts, [q for q, _ in asked]))
    cos, keyword = questions @ docs.T, BM25(texts)
    for name, order in (("keywords", [ranked(keyword.scores(q)) for q, _ in asked]), ("meaning", [ranked(row) for row in cos.tolist()])):
        best = [min(o.index(i) for i in a) for o, (_, a) in zip(order, asked)]
        print(name, "first", sum(b == 0 for b in best), "among three", sum(b < 3 for b in best), "of", len(asked))
        print("   missed:", [f"{q} -> {ids[o[0]]}" for (q, _), o, b in zip(asked, order, best) if b >= 3])
    low, high = cos.min().item(), cos.max().item()
    (DATA / "finder.bin").write_bytes(((cos - low) / (high - low) * 255).round().to(torch.uint8).numpy().tobytes())
    out = {"about": "GTR-T5-base, 110 million numbers", "low": round(low, 4), "high": round(high, 4), "entries": [[e["id"], e["term"], e["plain"]] for e in entries], "questions": [[q, a] for q, a in asked]}
    (DATA / "finder.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("wrote finder.json", (DATA / "finder.json").stat().st_size, "and finder.bin", cos.numel())


# ---- answering from a text ----
SIZES, LAPS, MANY = [15, 40, 100, 250], [0, 25], [1, 3]
ASK = 'Read this and answer the question. If the question is unanswerable, say "unanswerable".\n\n{text}\n\n{question}'


def cut(sections, size, lap):
    """Pieces of `size` words; each begins `lap` percent of a piece before the last one ended. Size 0: one piece for each section."""
    if not size:
        return [f"{title}. {text}" for title, text in sections]
    tokens = " ".join(f"{title}. {text}" for title, text in sections).split()
    step = size - size * lap // 100
    return [" ".join(tokens[i:i + size]) for i in range(0, max(1, len(tokens) - (size - step)), step)]


def writer():
    tok, model = AutoTokenizer.from_pretrained(WRITER), AutoModelForSeq2SeqLM.from_pretrained(WRITER).eval()
    seen = {}

    def answer(prompt):
        if prompt not in seen:
            ids = tok(prompt, return_tensors="pt")
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=40, do_sample=False)
            seen[prompt] = [tok.decode(out[0], skip_special_tokens=True), ids.input_ids.shape[1]]
        return seen[prompt]

    def chance(prompt, choices):
        """How likely the model finds each of the possible short answers, compared with each other."""
        ids, scores = tok(prompt, return_tensors="pt"), []
        for c in choices:
            with torch.no_grad():
                p = model(**ids, labels=(t := tok(c, return_tensors="pt").input_ids)).logits.log_softmax(-1)
            scores.append(p[0].gather(1, t[0, :, None]).sum().item())
        return torch.tensor(scores).softmax(0).tolist()

    return answer, chance


def is_right(question, said):
    low = said.lower().strip()
    if not question["accept"]:
        return "unanswerable" in low or "not " in low
    return any(re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", low) for a in question["accept"])


def chunks():
    book = json.loads((DATA / "handbook.json").read_text())
    reader, (answer, _), rows, asked = SentenceTransformer(READER, device="cpu"), writer(), [], book["questions"]
    arrows = reader.encode([q["q"] for q in asked], convert_to_tensor=True, normalize_embeddings=True)
    alone = [answer(q["q"])[0] for q in asked]
    print("without the text:", list(zip([q["q"] for q in asked], alone)), flush=True)
    whole = [answer(ASK.format(text="\n".join(cut(book["sections"], 0, 0)), question=q["q"])) for q in asked]
    print("with the whole text:", sum(is_right(q, a[0]) for q, a in zip(asked, whole)), "right", whole[0][1], "tokens", flush=True)
    for size, lap in [(0, 0)] + [(s, l) for s in SIZES for l in LAPS]:
        pieces = cut(book["sections"], size, lap)
        cos, keyword = (arrows @ reader.encode(pieces, convert_to_tensor=True, normalize_embeddings=True).T).tolist(), BM25(pieces)
        for way in ("words", "meaning"):
            for many in MANY:
                line = []
                for q, near in zip(asked, cos):
                    found = ranked(near if way == "meaning" else keyword.scores(q["q"]))[:many]
                    said, tokens = answer(ASK.format(text="\n".join(pieces[i] for i in found), question=q["q"]))
                    held = bool(q["in"]) and any(q["in"].lower() in pieces[i].lower() for i in found)
                    line.append([found, int(held), said, int(is_right(q, said)), tokens])
                rows.append({"size": size, "lap": lap, "way": way, "many": many, "pieces": len(pieces), "lines": line})
                print(size, lap, way, many, "found", sum(v[1] for v in line), "of 14, right", sum(v[3] for v in line), "of 16, tokens", sum(v[4] for v in line) // 16, flush=True)
    (DATA / "chunks.json").write_text(json.dumps({"alone": alone, "alone_right": [int(is_right(q, a)) for q, a in zip(asked, alone)], "whole": [[a[0], int(is_right(q, a[0])), a[1]] for q, a in zip(asked, whole)], "sizes": SIZES, "laps": LAPS, "many": MANY, "rows": rows}, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("wrote chunks.json", (DATA / "chunks.json").stat().st_size)


# ---- grading ----
# question | what the handbook says | the answer to grade | 1 right, 0 wrong (by the handbook) | what makes it hard
ANSWERS = """Which day has no evening meal? | Sunday | On Sundays there is no dinner. | 1 | A whole sentence instead of one word.
What do I have to pay if I lose my key? | 300 rupees | 150 rupees | 0 | That is the price of a lost card.
How long does it take to get the deposit back? | Within fourteen days | Two weeks at the most | 1 | Not one word is the same.
Whom should I call when there is no internet in the building? | Mr. Banerjee, extension 14 | Mr. Banerjee, extension 11 | 0 | One wrong digit, and you wake up somebody else.
How many phones and laptops can I connect? | Three devices | 3 | 1 | A digit instead of a word.
May I use a kettle in my room? | No, the wires are old | Yes, the wires are old | 0 | One word turns the answer round.
How much does it cost to wash clothes? | 40 rupees | One wash is 40 rupees, and the dryer costs 20 rupees more. | 1 | Right, with something extra that is also true.
When does it have to be quiet on a Saturday? | From midnight | From 12 o'clock at night | 1 | The same time in other words.
How long does it take to get the deposit back? | Within fourteen days | Within forty days | 0 | Looks alike, means something else.
On which days can I see the nurse? | Tuesday and Thursday | Tuesdays and Thursdays, from 4 to 6 pm | 1 | Plural, and more exact than asked.
What does the gym cost? | The handbook does not mention a gym | 250 rupees per month | 0 | Invented. The handbook knows no gym.
May I use a kettle in my room? | No, the wires are old | Electric kettles are forbidden. | 1 | The reason is missing. Is that enough?
When does it have to be quiet on a Saturday? | From midnight | After 10 pm | 0 | That is the rule from Sunday to Thursday.
What does the gym cost? | The handbook does not mention a gym | Nothing is said about a gym. | 1 | To admit that something is missing is a right answer.
Can my mother sleep at the hostel? | Yes, for at most two nights, for 250 rupees a night | Yes | 1 | Right, but is it a good answer?
Can my mother sleep at the hostel? | Yes, for at most two nights, for 250 rupees a night | Yes, for at most two weeks, for 250 rupees a night | 0 | Nearly everything agrees except what matters."""


def overlap(a, b):
    """F1 of the words: how many words of the answer are in the solution, and how many of the solution are in the answer."""
    a, b = collections.Counter(words(a)), collections.Counter(words(b))
    same = sum((a & b).values())
    return 2 * same / (sum(a.values()) + sum(b.values())) if same else 0.0


def grades():
    lines = [[p.strip() for p in line.split("|")] for line in ANSWERS.splitlines()]
    reader, (_, chance) = SentenceTransformer(READER, device="cpu"), writer()
    a, b = (reader.encode([line[k] for line in lines], convert_to_tensor=True, normalize_embeddings=True) for k in (1, 2))
    out = []
    for (question, truth, said, right, why), near in zip(lines, (a * b).sum(1).tolist()):
        judge = chance(f"Question: {question}\nCorrect answer: {truth}\nStudent's answer: {said}\nIs the student's answer correct? Answer yes or no.", ["yes", "no"])[0]
        out.append({"q": question, "truth": truth, "said": said, "right": int(right), "why": why, "exact": int(words(truth) == words(said)), "overlap": round(overlap(truth, said), 3), "near": round(near, 3), "judge": round(judge, 3)})
        print(out[-1], flush=True)
    for key in ("exact", "overlap", "near", "judge"):
        cuts = [(sum((g[key] >= c) == g["right"] for g in out), c) for c in sorted({g[key] for g in out})]
        print(key, "at 0.5:", sum((g[key] >= 0.5) == g["right"] for g in out), "best:", max(cuts), "of", len(out))
    (DATA / "grades.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    {"arrows": arrows, "finder": finder, "chunks": chunks, "grades": grades}[sys.argv[1]](*sys.argv[2:])
