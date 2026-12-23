## What are we learning?

How every word of a sentence looks at all the others and takes from them what it needs to become clear.

After this lesson you can:

- explain query, key and value with your own words,
- calculate [[self-attention]] with a pencil,
- say why the scores are divided by a square root,
- hide the future from a model that has to write.

## Why does it matter?

“She watered the **plant**.” “The workers left the **plant**.” The same word, two worlds. You notice it at once, because you read the words around it. Self-attention gives this ability to a network, and it is the heart of every [transformer](#/learn/transformer-block). When people talk about ChatGPT, Claude or Gemini, they talk about billions of such glances.

## The idea in plain words

In the [last lesson](#/learn/seq2seq-and-attention) the *output* looked back at the *input*. Now we do something bolder: the words of **one** sentence look at each other. There is no reading from left to right and no notebook any more. All words look at the same time.

Each word appears in three roles, and gets a short list of numbers for each:

- **[[query|Query]]**: what am I looking for? “I am *plant*. Is there anybody who says if I am green or have a chimney?”
- **[[key|Key]]**: what do I have to offer? “I am *watered*. I have to do with gardens.”
- **[[value|Value]]**: what do I give to somebody who is interested in me?

Each query is compared with all keys. Where they fit, there is a lot of attention. Then every word takes the mixture of the values, according to these shares. So *plant* becomes a “garden plant” in one sentence and a “factory” in the other.

Where do the three lists come from? From the vector of the word, multiplied by three tables of weights. These tables are what the network learns.

::: analogy A party with name badges
Everybody carries a badge that says what they know about (key), and has a question in mind (query). You look around the room, read all the badges, and listen most to those who fit your question. What they tell you is the value. Everybody does this at the same time, and afterwards everybody is a little wiser.
:::

## See it happen

Real word vectors. Choose who looks around, and compare its nearest words before and after.

@lab attention {"tab":"words"}

1. Try the two sentences with *plant*, and then those with *bank*.
2. Open **By hand** and turn the query until almost all of the attention goes to one word.
3. Open **Why divide?** and make the vectors longer. What happens to the shares without the square root?

## The mathematics

Write the vectors of all words below each other, as the table $X$. Then:

$$
Q = X W_Q,\qquad K = X W_K,\qquad V = X W_V
$$

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

::: symbols
$X$ | X | one row for each word of the sentence
$W_Q,\; W_K,\; W_V$ | the weights for queries, keys, values | three tables of numbers that are learned
$Q K^\top$ | Q times K transposed | every query times every key. A square table: row = who is looking, column = who is looked at
$d_k$ | d k | how many numbers a query and a key have
$\text{softmax}$ | softmax | turns every *row* into shares that add up to 1
:::

**Why the square root?** A score is a sum of $d_k$ products. The more terms, the further such a sum swings up and down, by about $\sqrt{d_k}$. With 64 numbers the scores would be eight times larger than with one. The softmax would then give nearly everything to a single word, and its slope would be almost zero: nothing could be learned any more. Dividing by $\sqrt{d_k}$ takes this swing out again.

**Not looking ahead.** A model that writes text may not see the words that come later, otherwise it would copy instead of learn. So their scores are set to $-\infty$ before the softmax, which gives them a share of exactly 0. This is called a **[[causal-mask|causal mask]]**.

::: check You shuffle the words of a sentence. Does self-attention notice?
No. Every word still finds the same partners with the same shares, only in another order. To self-attention, a sentence is a bag of words. The [next lesson](#/learn/multi-head-and-positions) repairs this.
:::

## A worked example

A query $q = (2, 0)$ and three words with these keys and values:

| Word | Key | $q\cdot k$ | $\div\sqrt2$ | $\exp$ | Share | Value |
|---|---|---|---|---|---|---|
| 1 | (1, 0) | 2 | 1.41 | 4.11 | 0.45 | 10 |
| 2 | (0, 1) | 0 | 0 | 1.00 | 0.11 | 20 |
| 3 | (1, 1) | 2 | 1.41 | 4.11 | 0.45 | 30 |

The result: $0.446\cdot10 + 0.108\cdot20 + 0.446\cdot30 = 20.0$.

## Build it from scratch

The simplest form, without any learned tables: every word is its own query, key and value. We use real [word vectors](#/learn/word-embeddings), let one word look around, and ask what it is close to before and after.

```python A word finds its meaning
import json
from urllib.request import urlopen

import numpy as np

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/vectors"
words = json.load(urlopen(URL + ".json"))["words"].split()
table = np.frombuffer(urlopen(URL + ".bin").read(), dtype=np.int8)
table = table.reshape(len(words), -1) / 127.0
table /= np.linalg.norm(table, axis=1, keepdims=True)
place = {w: i for i, w in enumerate(words)}

def look_around(X):
    scores = 5 * X @ X.T
    np.fill_diagonal(scores, -np.inf)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights, X + weights @ X

def nearest(vector, leave_out):
    order = [words[i] for i in np.argsort(-(table @ vector))]
    return ", ".join([w for w in order if w not in leave_out][:4])

for text, word in [("workers left the plant and the factory", "plant"),
                   ("she watered the plant in the garden", "plant"),
                   ("the bank gave them a loan", "bank"),
                   ("the river bank was green", "bank")]:
    sentence = [w for w in text.split() if w in place]
    X = table[[place[w] for w in sentence]]
    weights, after = look_around(X)
    me = sentence.index(word)
    most = sentence[weights[me].argmax()]
    print(f"{text}\n  looks at {most} ({weights[me].max():.0%})")
    print("  before:", nearest(X[me], sentence))
    print("  after: ", nearest(after[me], sentence))
```

```output
workers left the plant and the factory
  looks at factory (58%)
  before: plants, coal, soil, chemical
  after:  plants, coal, manufacturing, industrial
she watered the plant in the garden
  looks at garden (85%)
  before: plants, coal, soil, chemical
  after:  plants, trees, tree, farm
the bank gave them a loan
  looks at loan (92%)
  before: banks, mortgage, debt, credit
  after:  mortgage, loans, debt, credit
the river bank was green
  looks at river (52%)
  before: banks, mortgage, debt, loan
  after:  banks, capital, valley, lake
```

::: lines
scores = 5 * X @ X.T | Every word with every word. The factor 5 makes the differences clearer, because our vectors have the length 1
np.fill_diagonal(scores, -np.inf) | Nobody looks at themselves here, so that you see the effect of the neighbours. Real models allow it
weights /= weights.sum(axis=1 | The softmax, row by row
return weights, X + weights @ X | The word keeps itself and adds the mixture
sentence = [w for w in text.split() if w in place] | Words that are not in our small book are left out
:::

The same word *plant* moves towards industry in the first sentence and towards trees in the second. The word had one meaning in the table, and gets the right one from its neighbours.

## The same thing with a library

Now with learned tables for query, key and value, and with the mask. PyTorch has a very fast function for it. We check that ours gives the same.

```python Query, key, value and a mask
import torch
import torch.nn.functional as F
from torch import nn

def attention(Q, K, V, causal):
    scores = Q @ K.transpose(-2, -1) / K.shape[-1] ** 0.5
    if causal:
        future = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, -torch.inf)
    weights = scores.softmax(dim=-1)
    return weights, weights @ V

torch.manual_seed(1)
X = torch.randn(2, 5, 16)
to_q, to_k, to_v = [nn.Linear(16, 8, bias=False) for _ in range(3)]
Q, K, V = to_q(X), to_k(X), to_v(X)
weights, ours = attention(Q, K, V, causal=True)
theirs = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
print("shape", tuple(ours.shape), " same as PyTorch:", torch.allclose(ours, theirs, atol=1e-6))
print("who looks at whom, first sentence:")
for row in weights[0].tolist():
    print("  ", " ".join(f"{w:4.0%}" for w in row))

print("largest share among 10 random keys")
print("  size   as it is   divided")
for size in [4, 64, 1024]:
    q, k = torch.randn(1000, 1, size), torch.randn(1000, 10, size)
    scores = (q @ k.transpose(1, 2))[:, 0]
    raw = scores.softmax(1).amax(1).mean()
    scaled = (scores / size ** 0.5).softmax(1).amax(1).mean()
    print(f"  {size:4} {raw:10.0%} {scaled:9.0%}")
```

```output
shape (2, 5, 8)  same as PyTorch: True
who looks at whom, first sentence:
   100%   0%   0%   0%   0%
    43%  57%   0%   0%   0%
    32%  23%  45%   0%   0%
    29%  23%  30%  18%   0%
    19%  23%  16%  23%  20%
largest share among 10 random keys
  size   as it is   divided
     4        50%       31%
    64        86%       32%
  1024        96%       31%
```

::: lines
scores = Q @ K.transpose(-2, -1) | All queries times all keys, divided by the root of their size
future = torch.ones | A triangle above the diagonal: everything that comes later
scores = scores.masked_fill | Minus infinity becomes a share of 0
X = torch.randn(2, 5, 16) | Two sentences of 5 words, with 16 numbers for each word
to_q, to_k, to_v = | The three learned tables. Here still random
theirs = F.scaled_dot_product_attention | The function that is used in practice
raw = … scaled = | How much does the winner get on average, without and with the square root?
:::

The table of shares is a staircase: the first word sees only itself, the last one sees all. Below you see what the square root is good for. Without it, long vectors make the winner take almost everything, and nothing can be learned. With it, the size does not matter.

## What it costs

Every word looks at every word. For $n$ words these are $n^2$ shares. 1,000 words: a million. 100,000 words: ten billion. That is why long texts are expensive for language models, and why so many people work on cheaper forms of attention.

On the other hand all words can be calculated **at the same time**. A [recurrent network](#/learn/recurrent-networks) has to wait for each word until the one before it is finished. This is the real reason for the success: graphics cards love it.

## Common mistakes

::: mistake Forgetting the mask
A model that has to predict the next word, but can see it, reaches a loss close to zero in training. Everybody is delighted, and afterwards it writes nonsense. If a loss looks too good to be true, check the mask first.
:::

- **Applying the softmax over the wrong axis.** The shares of *one looking word* must add up to 1: `dim=-1`.
- **Taking the shares as an explanation.** They show where information flows in one place of the network. In a large model there are thousands of such places.
- **Forgetting the order.** Without positions, “dog bites man” and “man bites dog” are the same.

## Try it yourself

```exercise
{"id":"root","level":1,"q":"Queries and keys have 64 numbers. A query and a key have the dot product 24. What is the score that goes into the softmax?","answer":3,"tolerance":0.001,"slips":[{"value":0.375,"say":"Divide by the square *root* of 64, not by 64."},{"value":24,"say":"Do not forget to divide."}],"hints":["$\\sqrt{64} = 8$"],"solution":["$24/8 = 3$."]}
```

```exercise
{"id":"two","level":2,"q":"A word looks at two words. After dividing, the scores are 1 and 3. What share does the second one get, in percent? Round to a whole number.","answer":88,"tolerance":0.6,"slips":[{"value":75,"say":"3 of 4 would be a plain share. The softmax uses the exponential of the scores."},{"value":12,"say":"That is the share of the first word."}],"hints":["$e^1 = 2.72$ and $e^3 = 20.09$","$20.09/(2.72+20.09)$"],"solution":["$20.09/22.80 = 0.88$, so 88%. Only the difference of 2 counts: scores of 11 and 13 would give the same."]}
```

```exercise
{"id":"stairs","level":3,"q":"A sentence has 12 words, and the model may not look ahead. Every word may look at itself and at all words before it. How many of the 144 shares are allowed to be larger than zero?","answer":78,"tolerance":0.5,"slips":[{"value":72,"say":"The diagonal belongs to it: every word may look at itself."},{"value":66,"say":"That is without the diagonal. Every word may look at itself as well."}],"hints":["The first word has 1, the second 2, and so on.","$1+2+\\ldots+12$"],"solution":["$1+2+\\ldots+12 = 12\\cdot13/2 = 78$. A little more than half of the table."]}
```

**A larger challenge.** In the first program, let the words look around *twice*: use the result of the first round as the input of the second. Which words come close to *plant* now? What happens after ten rounds, and why do real networks need something besides attention?

## Check your understanding

```quiz
[
 {"id":"q1","q":"In “She watered the plant”, *plant* looks at *watered*. Which role does *watered* play here?","options":[
  {"t":"It is the query","why":"The one who looks asks the question. That is *plant*."},
  {"t":"It gives its key and its value","ok":true,"why":"Its key fits the question of *plant*, and then its value goes into the mixture."},
  {"t":"It is the mask","why":"The mask only hides words that must not be seen."}]},
 {"id":"q2","q":"Why are the scores divided by the square root of the size?","options":[
  {"t":"So that the shares do not all go to one word when the vectors are long","ok":true,"why":"Large scores make the softmax extreme, and then it has almost no slope."},
  {"t":"So that the shares add up to 1","why":"The softmax takes care of that."},
  {"t":"To save memory","why":"The number of scores stays the same."}]},
 {"id":"q3","q":"What does a transformer do faster than a recurrent network?","options":[
  {"t":"It needs fewer calculations for long texts","why":"For very long texts it needs more: every word with every word."},
  {"t":"It needs less training data","why":"Rather the opposite."},
  {"t":"It can work on all words at the same time","ok":true,"why":"Nobody has to wait for the word before. This suits graphics cards perfectly."}]}
]
```

## Summary

- Query: what I look for. Key: what I offer. Value: what I give.
- Compare, divide by $\sqrt{d_k}$, softmax, mix the values.
- A mask hides the future from models that write.
- All words at the same time, but every word with every word.

## Further reading

- Vaswani and others, [Attention is all you need](https://arxiv.org/abs/1706.03762) (2017)
- Alammar, [The illustrated transformer](https://jalammar.github.io/illustrated-transformer/), step by step in pictures
- 3Blue1Brown, [Attention in transformers, step by step](https://www.3blue1brown.com/lessons/attention), a film
- [PyTorch: scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
