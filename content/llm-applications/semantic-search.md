## What are we learning?

How a program finds the right text among thousands: by equal words, by equal meaning, and by both together.

After this lesson you can:

- write the most successful keyword search of the last thirty years, [[bm25|BM25]], in fifteen lines,
- turn texts into arrows and search by meaning,
- join two rankings into one that is better than either,
- explain what a [[vector-database|vector database]] does, and from when on you need one.

## Why does it matter?

A language model knows nothing about your documents. If it is to answer from them, somebody first has to find the right passage. In practice, most wrong answers of such systems are not the fault of the model. The right passage simply never reached it.

## The idea in plain words

Somebody searches for “my model memorised the examples and fails on new ones”. The right entry is called *Overfitting*. Not a single important word is the same.

**Search by equal words.** Count how many words of the question occur in each text. Three observations make a good method out of it:

- Rare words say more. “Kernel” in a text is a strong sign, “the” is none.
- The tenth occurrence of a word says less than the first.
- Long texts contain more words by chance alone, so they get a small deduction.

This is BM25. It is fast, needs no training, and finds names, numbers and technical terms reliably. But it does not know that “car” and “vehicle” have anything to do with each other.

**Search by meaning.** A network turns each text into an arrow, a list of several hundred numbers, an [[embedding]]. It was trained so that texts with the same meaning point in nearly the same direction. Now “which text fits?” becomes “which arrow points the same way?”, and that is a simple calculation.

**Both together.** The two methods make different mistakes. So let both make a list, and give each text points for its place in each of them. This is called *hybrid search*, and it is the usual choice today.

::: analogy Two librarians
The first has memorised every word in every book. Ask for “page 7, Brier score”, and you have it in a second. Ask for “something sad with a dog”, and you get silence. The second has read all the books and forgotten the words, but remembers what they were about. You want both at the desk.
:::

## See it happen

@lab finder

1. Choose “how big should each step downhill be”. Which entry do you expect, and which method finds it?
2. Choose “what is MASE”. Why does the search by meaning fail here?
3. Ask a question of your own without a single technical term.

## The mathematics

**BM25.** The score of a text $d$ for a question $q$:

$$
\text{score}(q, d) = \sum_{w \in q} \underbrace{\ln\!\left(1 + \frac{N - n_w + 0.5}{n_w + 0.5}\right)}_{\text{how rare is } w} \cdot \frac{f_w \,(k + 1)}{f_w + k \left(1 - b + b\, \frac{|d|}{\text{average}}\right)}
$$

::: symbols
$N$ | N | the number of texts
$n_w$ | n w | how many of them contain the word $w$
$f_w$ | f w | how often $w$ occurs in this text
$k$ | k | how soon repetitions stop counting, usually 1.2
$b$ | b | how strongly long texts are punished, usually 0.75
$\lvert d \rvert$ | the length of d | the number of words in the text
:::

**Meaning.** All arrows have length 1. Then the [[cosine-similarity|cosine]] of the angle between question and text is simply their dot product: $\cos = q \cdot d$. It is 1 for the same direction.

**Joining two lists.** The scores of the two methods cannot be compared, but the places can. *Reciprocal rank fusion* gives each text

$$
\text{points}(d) = \frac{1}{60 + \text{place}_1(d)} + \frac{1}{60 + \text{place}_2(d)}
$$

**How good is a search?** Take questions with known answers. Look at which place the first right text stands, and average $1/\text{place}$. This is the *mean reciprocal rank*, MRR. It is 1 if the right one always stands at the top, and 0.5 if it is always second.

::: check The word “the” occurs in all 1,000 texts. What does it contribute to the score?
Almost nothing: $\ln(1 + 0.5/1000.5) = 0.0005$. The formula recognises unimportant words on its own.
:::

## A worked example

Three texts: **A** “the cat sat on the mat”, **B** “the dog ate the cat food”, **C** “a red car”. We search for “cat food”.

1. “cat” is in 2 of 3 texts: $\ln(1 + 1.5/2.5) = 0.470$. “food” is in 1 of 3: $\ln(1 + 2.5/1.5) = 0.981$.
2. A and B have 6 words, the average is 5. The bracket is $0.25 + 0.75 \cdot 6/5 = 1.15$. A word that occurs once gets $\frac{1 \cdot 2.2}{1 + 1.2 \cdot 1.15} = 0.924$.
3. A gets $0.470 \cdot 0.924 = 0.43$, for “cat”.
4. B gets $(0.470 + 0.981) \cdot 0.924 = 1.34$, for both words. C gets 0.

B wins clearly, above all because of the rare word.

## Build it from scratch

We search the glossary of this site, 266 entries as of today. For the test there are 40 questions, written down with their right answers *before* the first result was known. For the meaning we use a small table with one arrow for each word. The arrow of a text is the average of its words.

```python Two searches, and both together
import json
import re
from collections import Counter
from math import log
from urllib.request import urlopen

import numpy as np

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
data = json.load(urlopen(URL + "finder.json"))
texts = [f"{term}: {meaning}" for _, term, meaning in data["entries"]]

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

docs = [Counter(words(t)) for t in texts]
sizes = np.array([d.total() for d in docs])
holds = Counter(w for d in docs for w in d)

def equal_words(question, k=1.2, b=0.75):
    scores = np.zeros(len(docs))
    for w in set(words(question)):
        rare = log(1 + (len(docs) - holds[w] + 0.5) / (holds[w] + 0.5))
        count = np.array([d[w] for d in docs])
        long = 1 - b + b * sizes / sizes.mean()
        scores += rare * count * (k + 1) / (count + k * long)
    return scores

vocabulary = json.load(urlopen(URL + "meaning.json"))["words"].split()
raw = np.frombuffer(urlopen(URL + "meaning.bin").read(), "u1")
arrows = np.stack([raw >> 4, raw & 15], axis=1).reshape(-1, 160) - 8.0
arrows /= np.linalg.norm(arrows, axis=1, keepdims=True)
row = {w: i for i, w in enumerate(vocabulary)}

def arrow(text):
    known = [w for w in words(text) if w in row]
    weight = [log(1 + len(docs) / (1 + holds[w])) for w in known]
    mean = np.array(weight) @ arrows[[row[w] for w in known]]
    return mean / np.linalg.norm(mean)

table = np.stack([arrow(t) for t in texts])

def meaning(question):
    return table @ arrow(question)

def both(question):
    points = np.zeros(len(texts))
    for scores in (equal_words(question), meaning(question)):
        order = np.argsort(-scores, kind="stable")
        points[order] += 1 / (61 + np.arange(len(order)))
    return points

def places(search):
    out = []
    for question, right in data["questions"]:
        order = np.argsort(-search(question), kind="stable").tolist()
        out.append(1 + min(order.index(r) for r in right))
    return np.array(out)

print(f"{'40 questions':14} {'first':>5} {'top 3':>6} {'MRR':>5}")
for search in (equal_words, meaning, both):
    p = places(search)
    print(f"{search.__name__:14} {(p == 1).sum():5} {(p <= 3).sum():6}",
          f"{(1 / p).mean():5.2f}")

question = "too good on the examples, bad in real life"
print(f"\n{question}")
for search in (equal_words, meaning):
    best = np.argsort(-search(question))[:3]
    print(f"{search.__name__:12}", *[data["entries"][i][1] + "," for i in best])
```

```output
40 questions   first  top 3   MRR
equal_words       20     22  0.56
meaning           16     26  0.53
both              21     26  0.60

too good on the examples, bad in real life
equal_words  Validation set, Error analysis, Pretraining,
meaning      Overfitting, Generalization, Cold start,
```

::: lines
holds = Counter(w for d in docs for w in d) | In how many texts does each word occur?
rare = log(1 + … (holds[w] + 0.5)) | The first part of the formula: rare words count more
scores += rare * count * (k + 1) / (count + k * long) | The second part: repetitions count less and less, long texts get a deduction
arrows = np.stack( … - 8.0 | To save space, two numbers are packed into each byte. Here they are unpacked again
mean = np.array(weight) @ arrows[ … ] | The average arrow of all words, with more weight for the rare ones
points[order] += 1 / (61 + np.arange(len(order))) | The first place gets 1/61, the second 1/62, and so on
out.append(1 + min(order.index(r) for r in right)) | The place of the first right answer
:::

Equal words win when a technical term is in the question. The arrows win when somebody describes something in their own words. Together, more right answers reach the top three than with equal words alone.

## The same thing with a library

An average over single words does not know that “dog bites man” and “man bites dog” are different. A transformer reads the whole sentence. The library `sentence-transformers` makes one arrow per text with it. (The model needs a download of about 220 MB.)

```python Whole sentences as arrows
import json
from urllib.request import urlopen

import numpy as np
from sentence_transformers import SentenceTransformer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
data = json.load(urlopen(URL + "finder.json"))
texts = [f"{term}: {meaning}" for _, term, meaning in data["entries"]]
model = SentenceTransformer("sentence-transformers/gtr-t5-base")
table = model.encode(texts, normalize_embeddings=True)
print("table:", table.shape)

asked = model.encode([q for q, _ in data["questions"]],
                     normalize_embeddings=True)
order = np.argsort(-asked @ table.T, axis=1).tolist()
place = np.array([1 + min(o.index(r) for r in right)
                  for o, (_, right) in zip(order, data["questions"])])
print(f"first {(place == 1).sum()}, top 3 {(place <= 3).sum()},",
      f"MRR {(1 / place).mean():.2f}")

for question in ["too good on the examples, bad in real life",
                 "how do I bake bread", "asdf qwertz"]:
    cosine = table @ model.encode(question, normalize_embeddings=True)
    best = int(cosine.argmax())
    print(f"{cosine[best]:.2f} {question} -> {data['entries'][best][1]}")
```

```output
table: (266, 768)
first 23, top 3 31, MRR 0.68
0.63 too good on the examples, bad in real life -> Overfitting
0.52 how do I bake bread -> Attention
0.57 asdf qwertz -> Positional encoding
```

::: lines
table = model.encode(texts, normalize_embeddings=True) | One arrow with 768 numbers for each text, all of length 1
order = np.argsort(-asked @ table.T, axis=1).tolist() | All cosines at once with one matrix multiplication
cosine[best] | How similar the best text is
:::

31 of 40 questions have the right entry among the first three. That is the best result of all.

But look at the last two lines. Our glossary says nothing about bread, and “asdf qwertz” is nonsense. The search still returns something, and the nonsense even gets a *higher* cosine than the bread. **A search always finds something. It does not notice when there is nothing to find.**

**When the table gets large.** For each question we compare with every text. For 100,000 texts that is no problem at all: a matrix multiplication takes a few milliseconds. For a hundred million it is. Then you build a **graph**: every arrow gets links to some of its neighbours. The search starts anywhere and always walks on to the neighbour that is closest to the question. In the laboratory [The nearest of thousands](#/playground/nearest) you can watch it walk. We measure it here with the library FAISS and 20,000 made-up arrows.

```python Find near arrows without looking at all of them
import faiss
import numpy as np

faiss.omp_set_num_threads(1)
random = np.random.default_rng(0)
middles = random.normal(size=(500, 64))

def cloud(n):
    x = middles[random.integers(500, size=n)] + 0.6 * random.normal(size=(n, 64))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("float32")

arrows, questions = cloud(20000), cloud(500)
exact = faiss.IndexFlatIP(64)
exact.add(arrows)
truth = exact.search(questions, 10)[1]

graph = faiss.IndexHNSWFlat(64, 16, faiss.METRIC_INNER_PRODUCT)
graph.add(arrows)
print("width  comparisons  found of the true ten")
for width in (10, 20, 40):
    graph.hnsw.efSearch = width
    faiss.cvar.hnsw_stats.reset()
    found = graph.search(questions, 10)[1]
    same = [len(set(a) & set(b)) for a, b in zip(found, truth)]
    looks = faiss.cvar.hnsw_stats.ndis / len(questions)
    print(f"{width:5} {looks:12,.0f} {np.mean(same) / 10:13.1%}")
```

```output
width  comparisons  found of the true ten
   10          201         96.7%
   20          259         99.9%
   40          376        100.0%
```

::: lines
exact = faiss.IndexFlatIP(64) | Compares with all 20,000. This is our truth
graph = faiss.IndexHNSWFlat(64, 16 | A graph with 16 links for each arrow, in several layers. The method is called HNSW
graph.hnsw.efSearch = width | How many candidates the walk keeps in mind. More means slower and more reliable
:::

With about 400 comparisons instead of 20,000, we find practically all true neighbours. A [[vector-database|vector database]] is such an index plus everything that a real program needs: storing, changing and deleting texts, filters such as “only documents from 2026”, and rights for who may see what. Many ordinary databases can do this today as well.

## Common mistakes

::: mistake Trusting the cosine as a measure of truth
“0.63” means nothing by itself. Each model has its own scale. With ours, even nonsense gets 0.57. If you need a limit, look at the scores of good and bad hits in your own data, and set it there.
:::

- **Throwing away the keyword search.** Article numbers, names and abbreviations are where arrows are weakest.
- **Arrows from two different models in one table.** They live in different worlds. When you change the model, you have to calculate all arrows again.
- **Very long texts as one arrow.** One arrow for forty pages points nowhere in particular. Cut them [into pieces](#/learn/retrieval-augmented-generation).
- **Testing with questions copied from the texts.** Then the keyword search looks brilliant. Real people use other words.

## Try it yourself

```exercise
{"id":"fusion","level":1,"q":"A text is in first place in one list and in third place in the other. How many points does it get with $1/(60 + \\text{place})$? Give four decimal places.","answer":0.0323,"tolerance":0.00006,"slips":[{"value":0.0328,"say":"That would be first place in both lists: $2/61$."},{"value":0.0156,"say":"You averaged the places first. Add the two fractions."}],"hints":["$1/61 + 1/63$"],"solution":["$0.01639 + 0.01587 = 0.0323$"]}
```

```exercise
{"id":"rare","level":2,"q":"You have 10,000 texts. A word occurs in 99 of them. How large is its factor “how rare” in BM25?","answer":4.61,"tolerance":0.01,"slips":[{"value":2,"say":"That is the logarithm to base 10. BM25 takes the natural one, ln."},{"value":100.5,"say":"You forgot the logarithm."},{"value":0.0099,"say":"That is the share of the texts. We need the opposite: large for rare words."}],"hints":["$\\ln\\left(1 + \\frac{10000 - 99 + 0.5}{99 + 0.5}\\right)$","The fraction is $9901.5 / 99.5 = 99.51$."],"solution":["$\\ln(100.51) = 4.61$"]}
```

```exercise
{"id":"storage","level":3,"q":"You store 5 million passages. Each arrow has 1,024 numbers, rounded to one byte each. The graph adds 64 links per arrow, at 4 bytes each. How many GB ($10^9$ bytes) does the index need?","answer":6.4,"tolerance":0.02,"slips":[{"value":5.12,"say":"You forgot the links. They need 256 bytes per arrow."},{"value":21.76,"say":"You calculated with 4 bytes per number. They are rounded to one byte."}],"hints":["Bytes per passage: $1{,}024 + 64 \\cdot 4$"],"solution":["$1{,}280$ bytes per passage. $5 \\cdot 10^6 \\times 1{,}280 = 6.4 \\cdot 10^9$ bytes, so 6.4 GB."]}
```

**A larger challenge.** Look at the questions that the search by equal words answers wrongly, and sort the reasons. How many could be repaired by treating “trees” and “tree” as the same word? Write that change, and measure again.

## Check your understanding

```quiz
[
 {"id":"q1","q":"A customer searches for “error E-4711”. Which method is most likely to find the right page?","options":[
  {"t":"Search by meaning, because it understands the problem","why":"A code has hardly any meaning for the network. All codes look alike to it."},
  {"t":"Search by equal words","ok":true,"why":"The code is an extremely rare word, so it gets a very high score."},
  {"t":"Both equally well","why":"The strengths differ. That is why people combine them."}]},
 {"id":"q2","q":"What does the graph of an approximate search give up?","options":[
  {"t":"The guarantee to find the very best neighbours","ok":true,"why":"In return it needs only a small part of the comparisons. With more width it misses hardly any."},
  {"t":"The order of the results","why":"The arrows that were found are sorted exactly."},
  {"t":"The possibility to add new texts","why":"New points can be inserted into the graph at any time."}]},
 {"id":"q3","q":"You ask your search something that no document answers. What do you get?","options":[
  {"t":"An empty list","why":"Some text is always the most similar one, however far away."},
  {"t":"An error message","why":"For the program, everything worked as planned."},
  {"t":"The least unsuitable text, often with a respectable score","ok":true,"why":"So somebody has to check afterwards whether the passage really contains an answer."}]}
]
```

## Summary

- BM25 counts common words, gives rare ones more weight, and is hard to beat for names and terms.
- Embeddings compare meanings. They find what is said in other words, and fail with codes and numbers.
- Reciprocal rank fusion joins both lists by the places alone.
- For large tables, a graph finds the nearest arrows with a tiny part of the comparisons.
- Measure your search with your own questions before you connect a language model to it.

## Further reading

- Robertson and Zaragoza, [The probabilistic relevance framework: BM25 and beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (2009)
- Reimers and Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019)
- Malkov and Yashunin, [Hierarchical navigable small world graphs](https://arxiv.org/abs/1603.09320) (2016)
- [Sentence Transformers documentation](https://sbert.net)
