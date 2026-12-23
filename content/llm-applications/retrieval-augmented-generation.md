## What are we learning?

How a language model answers questions about documents it has never read in its training: your contracts, your handbook, this morning’s news.

After this lesson you can:

- build a complete system of this kind: cut, search, look twice, answer, name the source,
- choose the size of the pieces by a measurement,
- tell whether a wrong answer comes from the search or from the model,
- show where such a system still invents things.

## Why does it matter?

A model has not read your documents, and it does not say so. We asked one with 783 million numbers sixteen questions about an invented hostel. Without the handbook, it named a late fee, a price of 45 dollars per month, and “sarah” as the cook. Two of sixteen answers were right, by luck. With the right three passages from the handbook, 13 were right. This method is called [[rag|retrieval-augmented generation]], RAG, and it is probably the most common use of language models in companies.

## The idea in plain words

An exam in which you may use the book. Four steps:

1. **Cut.** Divide the documents into pieces, once, in advance. This is called [[chunking]].
2. **Search.** For each question, find the pieces that fit best, by [words, by meaning, or both](#/learn/semantic-search).
3. **Put them into the prompt.** “Answer the question with this text: … If the text does not contain the answer, say so.”
4. **Answer and name the source**, so that people can check it.

Why not simply put the whole handbook into the prompt? With twelve short sections, you can. But a company has a hundred thousand documents. Also, you pay for every token, and [the more there is in the window, the more is overlooked](#/learn/context-windows).

::: analogy The exam with the book on the table
Whoever has not read the book can still pass, if they can look things up quickly. But it depends on two skills. If you open the wrong page, reading well does not help. If you find the right page and misread it, searching well does not help.
:::

**How large should a piece be?** Small pieces are precise, but they may contain only half the answer. Large ones contain everything, but also much that distracts, and the search finds them less well. Often a little overlap helps, so that nothing gets lost at a cut.

## See it happen

@lab chunks

1. Take pieces of 15 words. Which questions fail because the answer was cut in half?
2. Find a setting that is as good as the whole handbook, with as few tokens as possible.
3. Two questions have no answer in the handbook. What does the model say, and what should it say?

## The mathematics

An answer is right if the passage was found *and* the model reads it correctly, or, more rarely, by luck:

$$
P(\text{right}) = P(\text{found}) \cdot P(\text{right} \mid \text{found}) + P(\text{not found}) \cdot P(\text{right} \mid \text{not found})
$$

::: symbols
$P(\text{found})$ | | how often the search puts the right passage into the prompt. In practice called *recall at k*, for $k$ pieces
$P(\text{right} \mid \text{found})$ | right, given found | how often the model answers correctly if it has the passage in front of it
$P(\text{right} \mid \text{not found})$ | right, given not found | luck, or knowledge from its training
:::

This simple formula is the most useful tool for repairs. Measure both factors separately. The weaker one is where your work pays.

**The number of pieces.** With pieces of $s$ words and an overlap of $o$ words, a new piece begins every $s - o$ words. A text of $W$ words becomes

$$
\left\lceil \frac{W - s}{s - o} \right\rceil + 1
$$

::: symbols
$W$ | W | words in the whole text
$s$ | s | words in one piece
$o$ | o | words that two neighbours share
$\lceil \cdot \rceil$ | rounded up | because a piece that is only half full also counts
:::

::: check Your search finds the right passage in 60% of the cases. You replace the language model by a much better one. How good can the system become?
Not much better than 60%, plus a little luck. No model can read a passage that was not given to it. First improve the search.
:::

## A worked example

A system finds the right passage in 70% of all cases. The model then reads it correctly in 90%. Without the passage, it is still right in 10%.

- Today: $0.7 \cdot 0.9 + 0.3 \cdot 0.1 = 0.63 + 0.03 = 66\%$.
- A better model, reading correctly in 98%: $0.7 \cdot 0.98 + 0.03 = 72\%$.
- A better search, finding 95%: $0.95 \cdot 0.9 + 0.05 \cdot 0.1 = 86\%$.

The better search brings three times as much as the better model.

## Build it from scratch

First only cutting and searching, without any language model. Our handbook has 14 questions with a known passage. How often does this passage arrive, whole, among the first pieces?

```python How large should the pieces be?
import json
import re
from collections import Counter
from math import log
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
book = json.load(urlopen(URL + "handbook.json"))
asked = [q for q in book["questions"] if q["in"]]

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def cut(size, overlap):
    text = " ".join(f"{t}. {body}" for t, body in book["sections"]).split()
    step = size - overlap
    starts = range(0, len(text) - overlap, step)
    return [" ".join(text[i:i + size]) for i in starts]

def search(question, pieces, k=1.2, b=0.75):
    docs = [Counter(words(p)) for p in pieces]
    mean = sum(d.total() for d in docs) / len(docs)
    scores = [0.0] * len(docs)
    for w in set(words(question)):
        n = sum(w in d for d in docs)
        rare = log(1 + (len(docs) - n + 0.5) / (n + 0.5))
        for i, d in enumerate(docs):
            long = 1 - b + b * d.total() / mean
            scores[i] += rare * d[w] * (k + 1) / (d[w] + k * long)
    return sorted(range(len(docs)), key=lambda i: -scores[i])

print("words overlap pieces | whole somewhere  first  in top 3")
for size, overlap in [(15, 0), (15, 4), (40, 0), (40, 10), (100, 25)]:
    pieces = cut(size, overlap)
    hits = []
    for q in asked:
        order = search(q["q"], pieces)
        hits.append([q["in"].lower() in pieces[i].lower() for i in order])
    print(f"{size:5} {overlap:7} {len(pieces):6} |",
          f"{sum(any(h) for h in hits):15}",
          f"{sum(h[0] for h in hits):6}",
          f"{sum(any(h[:3]) for h in hits):9}")
```

```output
words overlap pieces | whole somewhere  first  in top 3
   15       0     47 |               6      1         3
   15       4     63 |              11      3         6
   40       0     18 |              12      5        11
   40      10     23 |              14      6         8
  100      25      9 |              14      6        12
```

::: lines
starts = range(0, len(text) - overlap, step) | A new piece begins every `step` words, so that neighbours share `overlap` words
def search(question, pieces, … key=lambda i: -scores[i]) | BM25 from the last lesson, once more
hits.append([q["in"].lower() in pieces[i].lower() for i in order]) | Is the sentence with the answer completely in this piece? We ask this for all pieces, the best one first
:::

The column “whole somewhere” shows the damage done by cutting: with pieces of 15 words, 8 of 14 answers are cut in two, and nobody can find them any more. With 40 words and a small overlap, all 14 survive. But the first hit is the right one in fewer than half of the cases. The search needs help.

## The same thing with a library

Now the complete system, with three improvements:

- **Cut where the text has its own borders.** With pieces of 40 words, one of them ended with “A lost key costs”. The model answered exactly that: “A lost key costs”. So we take whole sections and keep their titles.
- **Look twice.** The search is fast, but superficial. So it only chooses six candidates. Then the language model reads each one together with the question and says whether it answers it. This is called [[reranking]].
- **A way out.** The prompt allows “not in the text”.

```python Search, look twice, answer, name the source
import json
import re
from collections import Counter
from math import log
from urllib.request import urlopen

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
book = json.load(urlopen(URL + "handbook.json"))
titles = [title for title, _ in book["sections"]]
pieces = [f"{title}. {body}" for title, body in book["sections"]]
tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
yes, no = (tok(word).input_ids[0] for word in ("yes", "no"))

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

docs = [Counter(words(p)) for p in pieces]
mean = sum(d.total() for d in docs) / len(docs)

def score(question, d, k=1.2, b=0.75):
    total = 0
    for w in set(words(question)):
        n = sum(w in other for other in docs)
        rare = log(1 + (len(docs) - n + 0.5) / (n + 0.5))
        total += rare * d[w] * (k + 1) / (d[w] + k * (1 - b + b * d.total() / mean))
    return total

def look_twice(question, found):
    x = tok([f"Passage: {pieces[i]}\n\nQuestion: {question}\n\nDoes the "
             "passage answer the question? Answer yes or no." for i in found],
            return_tensors="pt", padding=True)
    start = torch.zeros(len(found), 1, dtype=torch.long)
    with torch.no_grad():
        first = model(**x, decoder_input_ids=start).logits[:, 0]
    trust = first[:, yes] - first[:, no]
    return [found[i] for i in trust.argsort(descending=True)]

def answer(question, i):
    x = tok("Answer the question with the text. If the text does not contain "
            f"the answer, write: not in the text.\n\nText: {pieces[i]}\n\n"
            f"Question: {question}\nAnswer:", return_tensors="pt")
    out = model.generate(**x, max_new_tokens=30, do_sample=False)
    return tok.decode(out[0], skip_special_tokens=True)

before = after = 0
for q in book["questions"]:
    order = sorted(range(len(docs)), key=lambda i: -score(q["q"], docs[i]))
    best = look_twice(q["q"], order[:6])[0]
    if q["in"]:
        before += q["in"] in pieces[order[0]]
        after += q["in"] in pieces[best]
    print(f"{q['q']}\n   {answer(q['q'], best)}  [{titles[best]}]")
print(f"\nright section first: {before} of 14, after a second look {after}")
```

```output
How much does it cost to wash clothes?
   40 rupees  [Laundry]
What do I have to pay if I lose my key?
   300 rupees  [Arrival]
When does it have to be quiet on a Saturday?
   midnight  [Quiet hours]
Can my mother sleep at the hostel?
   not in the text  [Visitors]
Whom should I call when there is no internet in the building?
   Mr. Banerjee  [Internet]
Which day has no evening meal?
   Sundays  [Meals]
Where do we gather when there is a fire?
   banyan tree  [Health and safety]
How long does it take to get the deposit back?
   14 days  [Moving out]
May I use a kettle in my room?
   not in the rooms  [Rooms]
What happens when I pay the rent too late?
   I am charged 50 rupees for each day  [Payment]
On which days can I see the nurse?
   Tuesdays and Thursdays  [Health and safety]
How do I report a broken lamp?
   call the technician  [Internet]
How many phones and laptops can I connect?
   three  [Internet]
Where can I leave my bike?
   banyan tree  [Health and safety]
What does the gym cost?
   4,500 rupees a month  [Payment]
Who is the cook?
   not in the text  [Meals]

right section first: 8 of 14, after a second look 12
```

::: lines
pieces = [f"{title}. {body}" for title, body in book["sections"]] | One section is one piece, with its title in front
first = model(**x, decoder_input_ids=start).logits[:, 0] | We do not let it write. We only look at the scores for its first token
trust = first[:, yes] - first[:, no] | How much more does it lean towards “yes” than towards “no”?
best = look_twice(q["q"], order[:6])[0] | The slow, careful look, only for six candidates
{titles[best]} | The source belongs to every answer
:::

The second look puts the right section first in 12 of 14 cases instead of 8. This is one of the cheapest improvements there are.

Now read the answers critically, for they show nearly everything that can go wrong:

- “Where can I leave my bike?” fails. The handbook says *bicycles*, and equal words do not match. A search by meaning would help.
- “Can my mother sleep at the hostel?” The passage is right, but it says *parents*. The model prefers the way out. Caution has its price.
- “What does the gym cost?” There is no gym. The model answers with the monthly rent. The number *is* in the text, only it answers a different question.

This last kind is the most dangerous. The source is given, the number is correct, and the answer is still wrong. RAG makes inventions rarer. It does not end them.

**What large systems do in addition.** They search with words and meaning at the same time. They let a model rewrite the question first, for example “and what about Sunday?” into a complete question. And many let the model [search on its own](#/learn/agents): it looks at the hits, tries other words, and stops when it has enough.

## Common mistakes

::: mistake Repairing the prompt when the search is broken
The answer is wrong, so people polish the prompt for days. Look first at the pieces that arrived. If the passage is missing, no prompt helps. Always print the pieces during development.
:::

- **Tables and lists cut in the middle.** A row without its header is a riddle. Keep the title and the header with every piece.
- **Forgetting that documents change.** Whoever updates a document must also update its pieces and arrows. Otherwise the system quotes rules that no longer exist.
- **Showing everybody everything.** The search must only see what this person is allowed to read. The language model cannot keep a secret that stands in its prompt.
- **Trusting documents.** A document from outside can contain [instructions to the model](#/learn/llm-security).

## Try it yourself

```exercise
{"id":"quality","level":1,"q":"The search finds the passage in 80% of the cases. The model then answers correctly in 95%. Without the passage, it is never right. How many percent of the answers are right?","answer":76,"tolerance":0.1,"slips":[{"value":87.5,"say":"That is the average. Both steps must succeed, so multiply."},{"value":75,"say":"You subtracted the errors. That is only roughly right. Multiply."}],"hints":["$0.8 \\times 0.95$"],"solution":["$0.8 \\times 0.95 = 0.76$, so 76%."]}
```

```exercise
{"id":"pieces","level":2,"q":"A text has 10,000 words. You cut pieces of 200 words, and neighbours share 50. How many pieces do you get?","answer":67,"tolerance":0.1,"slips":[{"value":50,"say":"That is without overlap. With 50 shared words, a new piece begins every 150 words."},{"value":66.3,"say":"There is no third of a piece. Round up before you add 1."},{"value":66,"say":"Do not forget the first piece: round up, then add 1."}],"hints":["A new piece begins every $200 - 50 = 150$ words.","$(10{,}000 - 200)/150 = 65.3$"],"solution":["Rounded up that is 66, plus the first piece: $66 + 1 = 67$."]}
```

```exercise
{"id":"cost","level":3,"q":"You send 5 pieces of 300 tokens with every question. Thanks to a second look, 2 pieces are now enough. You get 50,000 questions a month, and 1,000 tokens cost 0.2 rupees. How many rupees do you save each month?","answer":9000,"tolerance":1,"slips":[{"value":15000,"say":"That is the whole price for 5 pieces. How much of it is saved?"},{"value":6000,"say":"That is what the 2 remaining pieces cost."}],"hints":["You save 3 pieces for each question. How many tokens is that?","$3 \\times 300 \\times 50{,}000 = 45$ million tokens"],"solution":["$45{,}000{,}000 / 1{,}000 \\times 0.2 = 9{,}000$ rupees. The second look costs something too, so in reality it is a little less."]}
```

**A larger challenge.** Repair the question about the bike. Replace BM25 by the arrows from `sentence-transformers`, or join both. Does anything else become better or worse?

## Check your understanding

```quiz
[
 {"id":"q1","q":"A RAG system gives a wrong answer. What do you look at first?","options":[
  {"t":"The pieces that the search has put into the prompt","ok":true,"why":"If the right passage is missing, everything after it is lost."},
  {"t":"The temperature of the model","why":"A low temperature is sensible here, but it does not bring a missing passage."},
  {"t":"The size of the language model","why":"Often blamed, rarely guilty. A small model reads a short passage quite well."}]},
 {"id":"q2","q":"Why is the second look not used for all documents?","options":[
  {"t":"It is less accurate than the first search","why":"On the contrary, it is much more accurate."},
  {"t":"It would be far too slow, because the model must read every document for every question","ok":true,"why":"The arrows of the first search are calculated in advance. The second look needs question and passage together."},
  {"t":"It can only compare six passages","why":"Six was our choice. Often 20 to 100 are used."}]},
 {"id":"q3","q":"An answer names its source, and the number in it really stands there. Is the answer right?","options":[
  {"t":"Yes, that is what sources are for","why":"The number of our gym answer was in the text as well. It was the rent."},
  {"t":"Only if the model is large","why":"Large models make this mistake less often, but they make it."},
  {"t":"Not necessarily. The passage may answer a different question","ok":true,"why":"A source makes it possible to check. It does not replace checking."}]}
]
```

## Summary

- RAG is an exam with an open book: cut, search, put into the prompt, answer with the source.
- Quality is search times reading. Measure both, and repair the weaker one.
- Cut at natural borders, with a little overlap, and keep the titles.
- A second look at a few candidates is cheap and helps a lot.
- The model can still answer the wrong question with a right number.

## Further reading

- Lewis and others, [Retrieval-augmented generation for knowledge-intensive NLP tasks](https://arxiv.org/abs/2005.11401) (2020), which gave the method its name
- Nogueira and Cho, [Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085) (2019)
- Gao and others, [Retrieval-augmented generation for large language models: a survey](https://arxiv.org/abs/2312.10997) (2023)
