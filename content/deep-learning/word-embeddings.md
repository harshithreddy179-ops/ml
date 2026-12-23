## What are we learning?

How a word becomes a list of numbers that captures some of its meaning, so that a computer can calculate with it.

After this lesson you can:

- explain why numbering the words is not enough,
- build word [[embedding|vectors]] yourself, only by counting neighbours,
- find similar words and calculate with meanings,
- say what these vectors get wrong, and why they carry prejudices.

## Why does it matter?

Every language model starts here. Before ChatGPT, Claude or a translator does anything with your text, each piece of it is replaced by a list of numbers. If these numbers are good, similar words get similar treatment from the first moment. What the model learns about “cat” then helps it with “kitten” as well.

## The idea in plain words

A network needs numbers. The obvious way is to number the words: apple 1, bank 2, cat 3. But then the bank would be exactly between apple and cat, which means nothing.

The next idea is [[one-hot|one-hot encoding]]: a long list of zeros, with a single 1 at the place of the word. Now no order is invented. But every word is equally far from every other. “Cat” is as different from “kitten” as from “Tuesday”.

What we want is a short list of numbers for each word, in which **similar words have similar numbers**. But who writes them down? Nobody. We use an old observation of the linguist John Firth: *you shall know a word by the company it keeps.*

“We drank a cold glass of **tesgüino** at the party.”

You have probably never heard this word. Still, you know roughly what it is, only from its neighbours. (It is a corn beer from Mexico.) A computer can do the same: count for every word which words stand next to it. Words with similar neighbours get similar numbers.

::: analogy The guest list
You know nobody in a new town. But someone gives you the guest lists of a hundred parties. Soon you see who belongs together: these eight always come to the same parties, and those five never meet them. You have learned a lot about people without knowing a single one.
:::

## See it happen

3,200 words, with 64 numbers for each, made from billions of words of real text. Type in a word and look at its nearest neighbours.

@lab wordmap {"tab":"near","word":"river"}

1. Look up **bank**. Which of its two meanings do you find? What happened to the other one?
2. Open **Calculate** and try *man : king, woman : ?*. Then try *France : Paris, Italy : ?*. Does it always work?
3. On the **Map**, compare *Capitals* with *Themes*.

## The mathematics

**Count.** Let $n_{ab}$ be the number of times that the words $a$ and $b$ stand close together. Large numbers alone say little, because “the” stands next to everything. So we compare with what chance would give. This is the **pointwise mutual information**:

$$
\text{PMI}(a,b) = \log\frac{P(b\mid a)}{P(b)}
$$

::: symbols
$P(b\mid a)$ | P of b, given a | how often $b$ appears among the neighbours of $a$
$P(b)$ | P of b | how often $b$ appears among all neighbours
$\log$ | the logarithm | 0 if $b$ is exactly as frequent as usual. Positive if $b$ likes to stand next to $a$. We set negative values to 0
:::

**Shorten.** Each word now has a row with hundreds of numbers, mostly zeros. The [singular value decomposition](#/learn/eigen-and-svd) squeezes it into 50 to 300 numbers that keep as much as possible.

**Compare.** What counts is the direction of an arrow and not its length. We use the [[cosine-similarity|cosine]]:

$$
\cos(a,b) = \frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}
$$

::: symbols
$a\cdot b$ | a dot b | multiply the two lists number by number and add everything up
$\lVert a\rVert$ | the length of a | the length of the arrow
$\cos(a,b)$ | cosine of a and b | 1 for the same direction, 0 for nothing in common
:::

**Learn instead of count.** Since 2013 a second way has been popular, called **word2vec**. A tiny network gets a word and has to guess the words around it. It never becomes good at that. But its weights, one row for each word, turn out to be excellent word vectors. Behind the scenes it does nearly the same as counting.

::: check Two words never stand next to each other in any text, for example “automobile” and “car”. Can their vectors still be similar?
Yes, very. It does not matter whether they meet. What matters is whether they have the same neighbours: both stand next to *drive*, *park* and *engine*.
:::

## A worked example

In a small text, “cold” appears among 5% of all neighbours. Next to “beer” its share is 20%.

$$
\text{PMI} = \log\frac{0.20}{0.05} = \log 4 = 1.39
$$

“Cold” stands next to “beer” four times as often as chance would give. And “the”? It has a share of 10% everywhere, next to “beer” as well: $\log 1 = 0$. The frequent little words disappear on their own.

## Build it from scratch

4,000 short film reviews, 85,000 words. For a computer that is almost nothing. Is it enough to learn what “funny” means?

```python Word vectors by counting
from collections import Counter
import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/reviews.csv"
rows = [text.split() for text in pd.read_csv(URL)["text"]]
seen = Counter(word for row in rows for word in row)
words = [w for w, n in seen.most_common() if n >= 10 and w.isalpha()]
place = {w: i for i, w in enumerate(words)}

together = np.zeros((len(words), len(words)))
for row in rows:
    for i, word in enumerate(row):
        for other in row[max(0, i - 2):i]:
            if word in place and other in place:
                together[place[word], place[other]] += 1
                together[place[other], place[word]] += 1
print("words:", len(words), " table:", together.shape)

share = together / together.sum(axis=1, keepdims=True)
usual = together.sum(axis=0) ** 0.75
surprise = np.log(np.maximum(share / (usual / usual.sum()), 1))

U, S, _ = np.linalg.svd(surprise)
vectors = U[:, :50] * np.sqrt(S[:50])
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

for word in ["funny", "boring", "actor", "three"]:
    likeness = vectors @ vectors[place[word]]
    best = np.argsort(-likeness)[1:5]
    print(f"{word:7}", ", ".join(words[i] for i in best))
```

```output
words: 839  table: (839, 839)
funny   charming, clever, sweet, smart
boring  contrived, earnest, bland, painfully
actor   actress, girl, idea, ensemble
three   other, days, nearly, recent
```

::: lines
seen = … words = | Keep only the words that appear at least ten times. About the others we know too little
for other in row[max(0, i - 2):i] | The two words before this one are its neighbours. Count in both directions
share = | Among the neighbours of this word: which share does each other word have?
usual = together.sum(axis=0) ** 0.75 | How frequent is each word in general? The power 0.75 is a well-proven trick that keeps rare words from looking too surprising
surprise = | The logarithm of the ratio. `maximum(…, 1)` turns everything below chance into 0
U, S, _ = … vectors = | Squeeze 839 numbers for each word into 50
vectors /= | Give all arrows the length 1. Then the dot product is the cosine
best = np.argsort(-likeness)[1:5] | The nearest words. Place 0 is the word itself
:::

Nobody told the program that “actor” and “actress” belong together, or that “three” is a number. It saw only neighbours. You also see its limits: some neighbours are odd, because 85,000 words are very few.

## The same thing with a library

In practice you take vectors that were made from billions of words. Then you put them into a network as its first layer. In PyTorch this layer is called `Embedding`. It is nothing but a table with one row for each word.

```python Ready vectors, and a layer for them
import json
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/vectors"
words = json.load(urlopen(URL + ".json"))["words"].split()
table = np.frombuffer(urlopen(URL + ".bin").read(), dtype=np.int8)
table = table.reshape(len(words), -1).astype("float32")
table /= np.linalg.norm(table, axis=1, keepdims=True)
place = {w: i for i, w in enumerate(words)}
print("the whole table:", table.shape)

def v(word):
    return table[place[word]]

def nearest(vector, leave_out, count=2):
    order = [words[i] for i in np.argsort(-(table @ vector))]
    return ", ".join([w for w in order if w not in leave_out][:count])

for word in ["happy", "river", "bank"]:
    print(f"{word:6}", nearest(v(word), [word], 4))

for a, b, c in [("man", "king", "woman"), ("walk", "walked", "swim"),
                ("France", "Paris", "Italy")]:
    print(f"{b} - {a} + {c}:", nearest(v(b) - v(a) + v(c), [a, b, c]))

layer = nn.Embedding.from_pretrained(torch.tensor(table), freeze=False)
rows = torch.tensor([place["cat"], place["dog"], place["laptop"]])
cat, dog, laptop = layer(rows)
print("three words in, out comes", tuple(layer(rows).shape))
print(f"cat, dog {cat @ dog:.2f}   cat, laptop {cat @ laptop:.2f}")
```

```output
the whole table: (3200, 64)
happy  glad, hope, thank, loving
river  lake, valley, hills, mountain
bank   banks, mortgage, debt, loan
king - man + woman: queen, princess
walked - walk + swim: swam, watched
Paris - France + Italy: Berlin, Tokyo
three words in, out comes (3, 64)
cat, dog 0.90   cat, laptop 0.18
```

::: lines
words = … table = | The words, and 64 numbers for each. They are stored as small whole numbers to save space
def nearest | Sort all words by their cosine to a vector. Leave out the words we started with
nearest(v(b) - v(a) + v(c) | The step from a to b, started at c
layer = nn.Embedding.from_pretrained | The table becomes a layer. `freeze=False` allows training to improve it
rows = torch.tensor | A sentence enters the network as a list of row numbers
:::

*King* minus *man* plus *woman* leads to *queen*. The third sum fails: the model answers with another capital, but not with Rome. Such sums work often, but not always, and one should not promise more.

## What the vectors do not know

- **One word, one arrow.** “Bank” has a single vector, even though it can be a place for money or the edge of a river. Whoever reads the sentence knows which one is meant. This is exactly the job of [attention](#/learn/self-attention): there the vector of a word changes with its neighbours.
- **Opposites are close.** *Good* and *bad* have nearly the same neighbours. So they lie close together, though they mean the opposite.
- **They copy our prejudices.** In these texts, *nurse* stands closer to *woman*, and *engineer* closer to *man*. A system that sorts job applications with such vectors would do the same. This has been measured often and is no small matter.

## Common mistakes

::: mistake Believing that the single numbers mean something
“The seventh number says how alive something is.” Almost never. Only distances and directions have a meaning. If you turn the whole cloud of words, every number changes and nothing is lost.
:::

- **Mixing vectors from two sources.** The arrow for “cat” in one table has nothing to do with the arrow for “cat” in the other.
- **Forgetting unknown words.** A new product name has no row. Modern models cut words into [pieces](#/learn/bert-and-gpt) so that nothing is ever unknown.
- **Using the plain distance.** Frequent words often have longer arrows. The cosine ignores the length.

## Try it yourself

```exercise
{"id":"table","level":1,"q":"An embedding layer holds 10,000 words with 300 numbers each. How many million numbers does it learn?","answer":3,"tolerance":0.001,"slips":[{"value":3000000,"say":"Right, now give the answer in millions."},{"value":0.0103,"say":"Multiply the two numbers, do not add them."}],"hints":["It is a table with 10,000 rows and 300 columns."],"solution":["$10\\,000\\cdot300 = 3\\,000\\,000$, so 3 million. In small models most of the numbers are often in this table."]}
```

```exercise
{"id":"pmi","level":2,"q":"“Popcorn” is 0.2% of all neighbours. Next to the word “cinema” it is 3%. What is the PMI, with the natural logarithm? Give two decimals.","answer":2.71,"tolerance":0.006,"slips":[{"value":15,"say":"That is the ratio. Now take the logarithm."},{"value":1.18,"say":"This is the logarithm to base 10. Use the natural one."}],"hints":["The ratio is $3/0.2$.","$\\ln 15$"],"solution":["$\\ln(0.03/0.002) = \\ln 15 = 2.71$. “Popcorn” appears next to “cinema” 15 times as often as usual."]}
```

```exercise
{"id":"cosine","level":3,"q":"Three words have the vectors a = (3, 4), b = (6, 8) and c = (4, -3). What is the cosine of a and b, minus the cosine of a and c?","answer":1,"tolerance":0.001,"slips":[{"value":50,"say":"That is the dot product of a and b. Divide by both lengths, 5 and 10."},{"value":0,"say":"Look again: b points in the same direction as a, but c does not."}],"hints":["$a\\cdot b = 18+32 = 50$, and the lengths are 5 and 10.","$a\\cdot c = 12 - 12$"],"solution":["$\\cos(a,b) = 50/(5\\cdot10) = 1$: b is only twice as long.","$\\cos(a,c) = 0/(5\\cdot5) = 0$: a right angle. The difference is 1."]}
```

**A larger challenge.** Change the from-scratch program to a window of 5 words, and then to 1. Look at the neighbours of “actor” and of “three”. A narrow window finds words that can *replace* each other, a wide one finds words of the same *theme*. Can you see it?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why is one-hot encoding a poor start for a language model?","options":[
  {"t":"All words are equally far apart, so nothing learned about one word helps with another","ok":true,"why":"And the lists would be as long as the dictionary."},
  {"t":"It puts the words into a wrong order","why":"That is the problem of plain numbering. One-hot encoding has no order."},
  {"t":"It can only be used for numbers","why":"It is made for categories and words."}]},
 {"id":"q2","q":"In a table of word vectors, “hot” and “cold” are neighbours. What happened?","options":[
  {"t":"The table is broken","why":"This is normal, and found in every such table."},
  {"t":"Both stand in the same kinds of sentences","ok":true,"why":"*The soup is hot. The soup is cold.* The neighbours are the same, and the method sees nothing else."},
  {"t":"The words appear next to each other too rarely","why":"It does not matter whether they meet."}]},
 {"id":"q3","q":"What does an `Embedding` layer calculate when it gets the word number 57?","options":[
  {"t":"It multiplies 57 by its weights","why":"The number is only a name and is never used for calculating."},
  {"t":"It counts how often word 57 appears","why":"Counting was only one way to make such tables."},
  {"t":"It returns row 57 of its table","ok":true,"why":"That is all. During training this row is then changed like any other weight."}]}
]
```

## Summary

- Words with the same neighbours get similar vectors.
- You can count and compress, or let a small network guess neighbours. The results are close.
- The cosine compares two arrows.
- One arrow for each word is not enough for words with several meanings. That is where attention comes in.

## Further reading

- Mikolov and others, [Efficient estimation of word representations in vector space](https://arxiv.org/abs/1301.3781) (2013), the word2vec paper
- Levy and Goldberg, [Neural word embedding as implicit matrix factorization](https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) (2014): why counting and learning do nearly the same
- Bolukbasi and others, [Man is to computer programmer as woman is to homemaker?](https://arxiv.org/abs/1607.06520) (2016), on prejudices in word vectors
- Jurafsky and Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), a free textbook with a chapter on embeddings
