## The problem

A trekking company answers the same questions every day. How heavy may my bag be? Where do we meet? All answers stand somewhere in twelve documents. But some documents are old, and two of them say the opposite of each other.

You build an assistant that reads these documents and answers. It must do three things that a plain language model does not do: show the sentence that proves its answer, say “I cannot find this” when nothing fits, and believe the newest document. Then you let it read your own files.

## What you need

[Search by words and by meaning](#/learn/semantic-search) and [Answers from your own documents](#/learn/retrieval-augmented-generation). About four hours. The model is Flan-T5 Base. The first run downloads about 1 GB, after that everything works without internet and without a graphics card.

## The data

[trek.json](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/trek.json), written for this project. The company, the trek and the villages are invented, so no language model can know them.

- **12 documents**, each with a title, a date and a text. There are price lists from 2025 and 2026, a route, rules, and a short news item from May 2026.
- **36 questions**, each with the words that a right answer contains. In 5 of them, an older document gives a wrong answer. For 9 of them, the answer stands nowhere.
- 24 questions are for you to try things out. 12 are *sealed*: measure them, but do not look at them while you improve your program.

## What you will have at the end

An assistant that answers like this, and a table that shows which part of it is worth how much:

```text A real answer
Where do we meet?
   school gate
   “Until the end of the season we meet at the school gate, also at eight in the morning.”
   (News: another meeting point, 2026-05-04)
   Before that: old bus stand in Lumdara (How to get to the start, 2026-02-03)
```

## Step by step

1. **Build the poorest version first.** Search with BM25, take the first document, let the model answer. Measure it on the 24 questions. We got 12 right.
2. **Look twice.** Take six documents instead of one. Ask the model for each of them: does this passage answer the question? Take the one with the clearest yes.
3. **Allow it to refuse.** If even the best document gets a clear no, the answer is not there. Where exactly to draw the line? Print the values for questions with and without an answer.
4. **Quote.** Search the document for the sentence that shares most words with the answer. Copy it, letter by letter. A quote that a program has copied cannot be invented.
5. **Believe the newest.** Two documents may both answer the question. If their sentences speak about the same subject, the newer one wins. But tell the reader about the older one.
6. **Cut long documents.** Ours are short. Yours will not be. Cut at the end of sentences, and let neighbours share one sentence.
7. **Open the sealed questions**, once, at the very end.
8. **Your own files.** Replace the documents by a folder of text files, and write ten questions about them *before* you try.

```text Read a folder of text files
from datetime import date
from pathlib import Path

documents = [{"title": path.stem, "text": path.read_text(),
              "date": date.fromtimestamp(path.stat().st_mtime).isoformat()}
             for path in Path("my_texts").glob("*.txt")]
```

::: check After step 1, half of the answers are wrong. Is the language model too weak?
Look at each wrong answer before you decide. In most cases, the model never saw the right document, because the search had put another one in first place. A better language model would not help at all. Always find out *which link* of the chain breaks.
:::

## The mathematics

Your assistant is a chain. It is right only if every link holds:

$$
P(\text{right}) = P(\text{found}) \cdot P(\text{chosen} \mid \text{found}) \cdot P(\text{read} \mid \text{chosen})
$$

::: symbols
$P(\text{found})$ | | the right document is among the six candidates
$P(\text{chosen} \mid \text{found})$ | chosen, given found | the second look puts it first
$P(\text{read} \mid \text{chosen})$ | read, given chosen | the model takes the right words out of it
:::

If each link holds in 95% of the cases, $0.95^3 = 86\%$ of the answers are right. So one answer in seven is wrong, although every part looks good on its own.

**How sure is the second look?** The model gives a score to its two possible first words. We take the difference:

$$
\text{trust} = s_{\text{yes}} - s_{\text{no}}
$$

::: symbols
$s_{\text{yes}}, s_{\text{no}}$ | s yes, s no | the scores of the words “yes” and “no”, before softmax
$\text{trust}$ | | 0 means undecided, $+2$ means that “yes” is $e^2 \approx 7$ times as likely as “no”
:::

## Starter code

The two questions to the model, `judge` and `read`, are finished. `@cache` remembers their answers, so that the same question is calculated only once.

```starter
import json
import re
from collections import Counter
from functools import cache
from math import log
from urllib.request import urlopen

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/trek.json"
BOX = json.load(urlopen(URL))
NAME = "google/flan-t5-base"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(NAME).eval()
SMALL = set("a an and are as at be by can do does for from has have how i in is it its me my "
            "no not of on or our so that the their there they this to we what when where "
            "which who will with you your much many must".split())

def words(text):
    return re.findall(r"\d[\d,]*\d|[a-z0-9]+", text.lower())

def content(text):
    return set(words(text)) - SMALL

def sentences(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())

@cache
def judge(question, texts):
    """For each text: how much more does the model lean to “yes, it answers” than to “no”?"""
    x = tok([f"Passage: {text}\n\nQuestion: {question}\n\nDoes the passage answer the "
             "question? Answer yes or no." for text in texts], return_tensors="pt", padding=True)
    yes, no = (tok(word).input_ids[0] for word in ("yes", "no"))
    with torch.no_grad():
        first = model(**x, decoder_input_ids=torch.zeros(len(texts), 1, dtype=torch.long)).logits[:, 0]
    return (first[:, yes] - first[:, no]).tolist()

@cache
def read(question, text):
    """The answer of the model, given one text."""
    x = tok("Answer the question with the text. If the text does not contain the answer, "
            f"write: not in the text.\n\nText: {text}\n\nQuestion: {question}\nAnswer:",
            return_tensors="pt")
    out = model.generate(**x, max_new_tokens=30, do_sample=False)
    return tok.decode(out[0], skip_special_tokens=True)

def cut(text, limit=90):
    """Pieces of whole sentences, with at most so many words. Neighbours share one sentence."""
    # your code
    return [text]

class Assistant:
    def __init__(self, documents=()):
        self.pieces = []
        for d in documents:
            self.add(**d)

    def add(self, title, date, text):
        """Cuts a document into pieces and remembers title, date and text of each one."""
        # your code

    def find(self, question, count=6):
        """The pieces that share the most and the rarest words with the question (BM25)."""
        # your code
        return self.pieces[:count]

    def answer(self, question, piece):
        """A dictionary: answer, quote, title, date, older (a list of replaced answers)."""
        # your code: ask the model, then find the sentence that supports its answer
        return {"answer": None, "quote": "", "title": "", "date": "", "older": []}

    def ask(self, question):
        """Search, look twice, refuse if nothing fits, and prefer the newest text."""
        # your code
        return {"answer": None, "quote": "", "title": "", "date": "", "older": []}

def right(question, reply):
    if not question["answer"]:
        return reply["answer"] is None or "not in the text" in reply["answer"]
    return reply["answer"] is not None and any(a in reply["answer"].lower() for a in question["answer"])
```

```tests
helper = Assistant(BOX["documents"])
everything = " ".join(d["text"] for d in BOX["documents"])
pieces = cut(everything, limit=60)
assert len(pieces) > 8 and max(len(p.split()) for p in pieces) <= 60, "at most 60 words each"
assert all(any(s in p for p in pieces) for s in sentences(everything)), "a sentence got lost"
assert sentences(pieces[0])[-1] == sentences(pieces[1])[0], "neighbours share a sentence"
first = helper.find("How heavy may my bag be?")[0]
assert first["title"] == "What to bring", "the search finds the wrong text"

texts = {d["title"]: d["text"] for d in BOX["documents"]}
score = Counter()
for q in BOX["questions"]:
    reply = helper.ask(q["q"])
    if reply["answer"] is not None:
        assert reply["quote"] in texts[reply["title"]], f"invented quote: {reply['quote']}"
    score[q["part"]] += right(q, reply)
    score[q["kind"]] += right(q, reply)
print(f"to try: {score['try']} of 24, sealed: {score['sealed']} of 12")
assert score["missing"] >= 7, f"only {score['missing']} of 9 questions without an answer are refused"
assert score["changed"] >= 3, f"only {score['changed']} of 5 answers come from the newest text"
assert score["try"] >= 19 and score["sealed"] >= 8, "look at the wrong answers one by one"
where = helper.ask("Where do we meet?")
assert where["older"] and "bus stand" in where["older"][0]["answer"], "name the replaced text too"
helper.add("News: sleeping bags", "2026-06-01", "From June on, a sleeping bag costs 650 rupees "
           "extra for the whole trek. We have bought new and warmer ones.")
assert "650" in helper.ask("How much is a sleeping bag?")["answer"], "a new text counts at once"
print("All tests passed")
```

## Hints

::: hint How do I cut without losing anything?
Collect sentences in a list called `now`. Before you add one, count: would the piece get longer than the limit? Then store the piece, and begin the next one with the last sentence of the old one, `now = now[-1:]`.
:::
::: hint Where do I draw the line for refusing?
Print `max(judge(...))` for all 24 questions, once for those with an answer and once for those without. In our run, nearly all questions with an answer were above 0.7, and all without one below $-1.3$. A line at $-1$ separates them well.
:::
::: hint How do I find the sentence that proves the answer?
Give every sentence points: 2 for each important word that it shares with the answer, 1 for each word that it shares with the question. Small words such as “the” do not count. Take the sentence with the most points.
:::
::: hint How do I know that two texts speak about the same subject?
Compare the two sentences that you would quote. “The trek costs 11,500 rupees for each person” and “The trek costs 12,800 rupees for each person” share many important words. “We *start* at four in the morning” and “We *meet* at the old bus stand at eight in the morning” share only one. Three shared words are a good line.
:::
::: solution One solution, once you have tried
```python One solution
import json
import re
from collections import Counter
from functools import cache
from math import log
from urllib.request import urlopen

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/trek.json"
BOX = json.load(urlopen(URL))
NAME = "google/flan-t5-base"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(NAME).eval()
SMALL = set("a an and are as at be by can do does for from has have how i in is it its me my "
            "no not of on or our so that the their there they this to we what when where "
            "which who will with you your much many must".split())

def words(text):
    return re.findall(r"\d[\d,]*\d|[a-z0-9]+", text.lower())

def content(text):
    return set(words(text)) - SMALL

def sentences(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())

@cache
def judge(question, texts):
    """For each text: how much more does the model lean to “yes, it answers” than to “no”?"""
    x = tok([f"Passage: {text}\n\nQuestion: {question}\n\nDoes the passage answer the "
             "question? Answer yes or no." for text in texts], return_tensors="pt", padding=True)
    yes, no = (tok(word).input_ids[0] for word in ("yes", "no"))
    with torch.no_grad():
        first = model(**x, decoder_input_ids=torch.zeros(len(texts), 1, dtype=torch.long)).logits[:, 0]
    return (first[:, yes] - first[:, no]).tolist()

@cache
def read(question, text):
    """The answer of the model, given one text."""
    x = tok("Answer the question with the text. If the text does not contain the answer, "
            f"write: not in the text.\n\nText: {text}\n\nQuestion: {question}\nAnswer:",
            return_tensors="pt")
    out = model.generate(**x, max_new_tokens=30, do_sample=False)
    return tok.decode(out[0], skip_special_tokens=True)

def cut(text, limit=90):
    pieces, now = [], []
    for sentence in sentences(text):
        if now and len(" ".join(now + [sentence]).split()) > limit:
            pieces.append(" ".join(now))
            now = now[-1:]
            if len(" ".join(now + [sentence]).split()) > limit:
                now = []
        now.append(sentence)
    return pieces + [" ".join(now)]

class Assistant:
    def __init__(self, documents=()):
        self.pieces = []
        for d in documents:
            self.add(**d)

    def add(self, title, date, text):
        for part in cut(text):
            self.pieces.append({"title": title, "date": date, "text": part,
                                "bag": Counter(words(f"{title} {part}"))})

    def find(self, question, count=6, k=1.2, b=0.75):
        bags = [p["bag"] for p in self.pieces]
        mean, scores = sum(bag.total() for bag in bags) / len(bags), [0.0] * len(bags)
        for w in set(words(question)):
            n = sum(w in bag for bag in bags)
            rare = log(1 + (len(bags) - n + 0.5) / (n + 0.5))
            for i, bag in enumerate(bags):
                length = 1 - b + b * bag.total() / mean
                scores[i] += rare * bag[w] * (k + 1) / (bag[w] + k * length)
        best = sorted(range(len(bags)), key=lambda i: -scores[i])[:count]
        return [self.pieces[i] for i in best]

    def answer(self, question, piece):
        said = read(question, f"{piece['title']}. {piece['text']}")
        fits = lambda s: 2 * len(content(said) & content(s)) + len(content(question) & content(s))
        return {"answer": said, "quote": max(sentences(piece["text"]), key=fits),
                "title": piece["title"], "date": piece["date"], "older": []}

    def ask(self, question, twice=True, refuse=True, newest=True):
        found = self.find(question)
        if not twice:
            return self.answer(question, found[0])
        trust = judge(question, tuple(f"{p['title']}. {p['text']}" for p in found))
        order = sorted(range(len(found)), key=lambda i: -trust[i])
        if refuse and trust[order[0]] < -1:
            return {"answer": None, "quote": "", "title": "", "date": "", "older": []}
        best = self.answer(question, found[order[0]])
        for i in order[1:] if newest else []:
            if trust[i] > 0 and found[i]["date"] > best["date"]:
                other = self.answer(question, found[i])
                if len(content(best["quote"]) & content(other["quote"])) >= 3:  # the same subject
                    best = other | {"older": best["older"] + [best]}
        return best

def right(question, reply):
    if not question["answer"]:
        return reply["answer"] is None or "not in the text" in reply["answer"]
    return reply["answer"] is not None and any(a in reply["answer"].lower() for a in question["answer"])

helper = Assistant(BOX["documents"])
print("right answers               of 24 to try  of 12 sealed")
for name, ways in [("first hit of the search", dict(twice=False)),
                   ("+ look twice", dict(refuse=False, newest=False)),
                   ("+ allowed to refuse", dict(newest=False)), ("+ newest text wins", {})]:
    score = Counter()
    for q in BOX["questions"]:
        score[q["part"]] += right(q, helper.ask(q["q"], **ways))
    print(f"{name:24}{score['try']:14}{score['sealed']:14}")

for question in ("Where do we meet?", "How heavy may my bag be?",
                 "Do you accept credit cards?", "May I bring my dog?"):
    reply = helper.ask(question)
    print(f"\n{question}")
    if reply["answer"] is None:
        print("   I cannot find this in the documents.")
        continue
    print(f"   {reply['answer']}\n   “{reply['quote']}”\n   ({reply['title']}, {reply['date']})")
    for old in reply["older"]:
        print(f"   Before that: {old['answer']} ({old['title']}, {old['date']})")
```

```output
right answers               of 24 to try  of 12 sealed
first hit of the search             12             8
+ look twice                        18            10
+ allowed to refuse                 20            10
+ newest text wins                  22            10

Where do we meet?
   school gate
   “Until the end of the season we meet at the school gate, also at eight in the morning.”
   (News: another meeting point, 2026-05-04)
   Before that: old bus stand in Lumdara (How to get to the start, 2026-02-03)

How heavy may my bag be?
   nine kilograms
   “Your bag should not weigh more than nine kilograms.”
   (What to bring, 2025-11-20)

Do you accept credit cards?
   I cannot find this in the documents.

May I bring my dog?
   I cannot find this in the documents.
```
:::

The table tells the story. The same model gives 12, 18, 20 and then 22 right answers of 24, only because of what you built around it. On the sealed questions the gain is smaller, from 8 to 10 of 12. That is normal, and it is the more honest number.

And the dog? The document says clearly that dogs cannot come. The assistant still refuses to answer, and with “Is alcohol allowed?” it does the same. Both questions can be answered with yes or no. When we ask “Does the passage answer the question?”, the small model mixes up the two questions and says “no”, meaning: no dogs.

## Common mistakes

- **Letting the model write the quote.** It will sometimes write a beautiful sentence that stands nowhere. Let it answer, and let your program search for the quote.
- **Improving on the sealed questions.** After the third look, they are no longer sealed. Then write new ones.
- **No dates.** In most companies, wrong answers do not come from a weak model but from old documents. A document without a date is a trap.
- **Forgetting who may write documents.** Whoever may add a text decides what your assistant says. A hidden sentence in a file can also give it orders. Read [Keeping an assistant safe](#/learn/llm-security) before you connect it to anything important.

## Take it further

- Repair the yes-or-no questions. Ask the judge in another way for them: “Does the passage say something about dogs?”
- Add arrows from [the search by meaning](#/learn/semantic-search) and join both rankings. Does it help with twelve documents? With twelve hundred?
- Let a question refer to the one before: “And how much for my son?” Your program has to complete it before it searches.
- Build a small page with `http.server` from the standard library: a field for the question, below it the answer, the quote and the date. Pass every text through `html.escape`, because a document could contain HTML.
- With more memory, try a larger open model for `read`. Measure again. Is it worth the waiting time?
