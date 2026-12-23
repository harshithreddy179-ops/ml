## What are we learning?

Why a transformer looks at a sentence through many pairs of eyes at once, and how it knows the order of the words.

After this lesson you can:

- explain what an [[attention-head|attention head]] is, and why there are several,
- split a vector into heads and put it together again without mixing anything up,
- say why attention does not know any order by itself,
- compare three ways to tell it the places of the words.

## Why does it matter?

A sentence has many threads at the same time. To which noun does this adjective belong? What does “it” refer to? Is this a question? One single glance cannot follow all threads. And without a sense of order, “the dog bites the man” and “the man bites the dog” would be the same. Both gaps are closed in this lesson. Then only one step is missing to the complete [transformer](#/learn/transformer-block).

## The idea in plain words

**Many heads.** In the [last lesson](#/learn/self-attention) each word spread its attention once. If it needs two things, for example its verb *and* its adjective, the two mix into a pulp. So we give it several **heads**. Each head has its own queries, keys and values, looks where it wants, and works with a smaller piece of the vector. At the end, the results are put side by side and mixed once.

Nobody tells the heads what to do. But if you look at them after training, some have found remarkable jobs. In the model of our laboratory, one head finds the verb that belongs to an object in 94% of the cases. The best simple rule, such as “always take the word before”, reaches only 40%.

**Places.** Attention compares everybody with everybody. It does not matter who stands where. So the place has to be written *into* the words. There are three common ways:

- **Learned places.** Each place, first, second, third, gets its own vector, which is added to the word. Simple, but there is no vector for place 1,001 if you trained with 1,000.
- **Waves.** Each place gets a pattern of sine waves, some fast and some slow, like the hands of a clock. There is a pattern for every place.
- **Turning.** Queries and keys are *turned* by an angle that grows with their place. When two of them are compared, only the difference of the angles counts, and thus only their **distance**. This is called rotary, or RoPE. Many of today’s large language models use it.

::: analogy Detectives and a clock
A good detective team divides the work: one follows the money, one checks the alibis, one reads the letters. In the evening everybody reports, and one of them writes it all into a single file. These are the heads. And the places? Every witness statement carries the time from the clock on the wall. Without it, nobody could say what came first.
:::

## See it happen

First the heads: 144 of them, from a real language model (RoBERTa). Each cell is one head.

@lab heads {"layer":5,"head":3,"sentence":1}

1. Click through the blue heads. What does each of them follow?
2. Many heads look mainly at the start and end marks. What could this mean?

Then the places:

@lab positions {"tab":"waves"}

3. Move the position. Which hand turns fast, and which one slowly?
4. Open the rotary view and move *both* words by the same amount. What stays the same?

## The mathematics

With $H$ heads, a vector with $d$ numbers is cut into $H$ pieces of $d/H$ numbers:

$$
\text{head}_h = \text{Attention}(X W_Q^h,\; X W_K^h,\; X W_V^h)
$$

$$
\text{output} = [\,\text{head}_1,\ \ldots,\ \text{head}_H\,]\; W_O
$$

::: symbols
$H$ | H | the number of heads
$W_Q^h,\; W_K^h,\; W_V^h$ | the weights of head h | each head has its own small tables
$[\ldots]$ | side by side | the results of all heads are joined into one long vector again
$W_O$ | the output weights | one last table that mixes what the heads have found
:::

**Waves.** The number $k$ of place $p$ comes from a wave with its own speed:

$$
\sin(p\,\omega_k)\ \text{and}\ \cos(p\,\omega_k),\qquad \omega_k = \frac{1}{10000^{2k/d}}
$$

::: symbols
$p$ | p | the place of the word: 0, 1, 2, …
$\omega_k$ | omega k | the speed of pair $k$: fast for the first pairs, very slow for the last
:::

**Turning.** RoPE takes the numbers in pairs and turns each pair by the angle $p\,\omega_k$. If a query at place $p$ meets a key at place $r$, their dot product depends only on $(p - r)\,\omega_k$. The absolute place has disappeared, and the distance remains.

::: check A model uses 12 heads instead of 1, with the same vector size. Does it have twelve times as many weights?
No, the same number. Each head works only on a twelfth of the vector, so its tables are smaller. More heads mean more different glances, not more weights.
:::

## A worked example

A vector of 8 numbers and 2 heads. The word has the queries

$$
(1, 0, 2, 0 \mid 0, 1, 0, 1)
$$

The first four numbers belong to head 1, the last four to head 2. A second word has the keys

$$
(1, 1, 1, 0 \mid 0, 0, 3, 0)
$$

- Head 1: $1\cdot1 + 0\cdot1 + 2\cdot1 + 0\cdot0 = 3$, divided by $\sqrt4$: **1.5**
- Head 2: $0\cdot0 + 1\cdot0 + 0\cdot3 + 1\cdot0 = 0$: **0**

The first head finds the word interesting, the second one does not. With a single head only the sum would be left.

## Build it from scratch

Both ways to describe a place, with nothing but sine and cosine. We compare two pairs of words that have the same distance, once at the start of a text and once 400 places later.

```python Waves and turning
import numpy as np

def speeds(size):
    return 1 / 10000 ** (np.arange(0, size, 2) / size)

def waves(place, size=64):
    angle = place * speeds(size)
    return np.concatenate([np.sin(angle), np.cos(angle)])

def turn(vector, place):
    angle = place * speeds(len(vector))
    left, right = vector[::2], vector[1::2]
    first = left * np.cos(angle) - right * np.sin(angle)
    second = left * np.sin(angle) + right * np.cos(angle)
    return np.stack([first, second], axis=1).ravel()

for place in range(3):
    print("place", place, waves(place, 8).round(2))

rng = np.random.default_rng(0)
q, k = rng.normal(size=(2, 64))
print("  places     waves   turned")
for i, j in [(3, 5), (403, 405), (3, 9), (403, 409)]:
    alike = waves(i) @ waves(j)
    score = turn(q, i) @ turn(k, j)
    print(f"{i:4},{j:4} {alike:8.2f} {score:8.2f}")
```

```output
place 0 [0. 0. 0. 0. 1. 1. 1. 1.]
place 1 [0.84 0.1  0.01 0.   0.54 1.   1.   1.  ]
place 2 [ 0.91  0.2   0.02  0.   -0.42  0.98  1.    1.  ]
  places     waves   turned
   3,   5    28.30   -12.64
 403, 405    28.30   -12.64
   3,   9    23.56    -8.11
 403, 409    23.56    -8.11
```

::: lines
def speeds(size) | The speeds of the hands: 1 for the first pair, then slower and slower
def waves … return np.concatenate | The pattern of a place. It is *added* to the word
def turn … return np.stack | Take the numbers in pairs and turn each pair by its angle. This is done with queries and keys
q, k = rng.normal | Any query and any key
for i, j in | Distance 2, twice, and then distance 6, twice
alike = … score = | How alike are the two patterns? And what score do the turned query and key give?
:::

Look at the lines in pairs: places 3 and 5 give the same as 403 and 405. Both methods let the model see how far apart two words are, wherever they stand.

## The same thing with a library

First we split a vector into heads ourselves and compare with PyTorch. Then an experiment: a small network has to say twelve letters backwards, once without places and once with them.

```python Heads, and a test of order
import torch
import torch.nn.functional as F
from torch import nn

class ManyHeads(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(size, 3 * size)
        self.join = nn.Linear(size, size)

    def forward(self, x):
        count, length, size = x.shape
        q, k, v = [part.view(count, length, self.heads, -1).transpose(1, 2)
                   for part in self.qkv(x).chunk(3, dim=2)]
        mixed = F.scaled_dot_product_attention(q, k, v)
        return self.join(mixed.transpose(1, 2).reshape(count, length, size))

torch.manual_seed(0)
theirs = nn.MultiheadAttention(64, 4, batch_first=True)
ours = ManyHeads(64, 4)
ours.qkv.weight.data = theirs.in_proj_weight.data
ours.qkv.bias.data = theirs.in_proj_bias.data
ours.join = theirs.out_proj
x = torch.randn(2, 10, 64)
print("same as PyTorch:", torch.allclose(ours(x), theirs(x, x, x)[0], atol=1e-6))

LETTERS, LENGTH = 20, 12

class Backwards(nn.Module):
    def __init__(self, places):
        super().__init__()
        self.letters = nn.Embedding(LETTERS, 64)
        self.places = nn.Embedding(LENGTH, 64) if places else None
        self.look = ManyHeads(64, 4)
        self.answer = nn.Linear(64, LETTERS)

    def forward(self, x):
        h = self.letters(x)
        if self.places:
            h = h + self.places(torch.arange(LENGTH))
        return self.answer(h + self.look(h))

for places in [False, True]:
    torch.manual_seed(0)
    model = Backwards(places)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for step in range(600):
        x = torch.randint(LETTERS, (128, LENGTH))
        loss = F.cross_entropy(model(x).flatten(0, 1), x.flip(1).flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x = torch.randint(LETTERS, (1000, LENGTH))
    right = (model(x).argmax(dim=2) == x.flip(1)).float().mean()
    print("with places:   " if places else "without places:", f"{right:.0%}")
```

```output
same as PyTorch: True
without places: 20%
with places:    100%
```

::: lines
self.qkv = nn.Linear(size, 3 * size) | One large table for queries, keys and values of all heads. That is faster than many small ones
part.view(count, length, self.heads, -1).transpose(1, 2) | Cut the last axis into heads, and then move the heads in front of the words, so that each head calculates on its own
mixed.transpose(1, 2).reshape | The same way back: words in front again, and heads side by side
theirs = … ours.join = | PyTorch’s layer, and its weights copied into ours
h = h + self.places | The only difference between the two networks: a learned vector for each place
right = | How many letters are correct, on new examples
:::

Without places the network knows *which* letters there are, but not where. It can only guess one of them. With places it finds every letter.

## What do real heads do?

Researchers looked into such models after training. In the RoBERTa model of our laboratory, tested on sentences from a children’s book:

| Head | What it does | Right | Best simple rule |
|---|---|---|---|
| Layer 6, head 4 | from “the” to its noun | 93% | 65% |
| Layer 9, head 8 | from an object to its verb | 94% | 40% |
| Layer 6, head 6 | from the second word of a pair to the first, as in “cats and dogs” | 70% | 21% |
| Layer 1, head 12 | to the word just before | 92% of its attention | |

Two warnings belong to it. Most heads do *not* have such a clear job. And many can be removed after training without much harm. Looking at heads gives hints, not proofs.

## Common mistakes

::: mistake Using reshape where transpose is needed
`x.view(count, heads, length, …)` runs without an error and gives the right shape, but mixes the words of a sentence among the heads. First cut the last axis, then swap the axes. If your model learns badly for no reason, look here first.
:::

- **A size that cannot be divided.** 64 numbers cannot be split among 5 heads.
- **Forgetting the places.** The network trains without complaint and stays strangely stupid.
- **Going past the learned places.** A model with 1,024 learned places crashes, or gives nonsense, at word 1,025.

## Try it yourself

```exercise
{"id":"split","level":1,"q":"A model has vectors with 768 numbers and 12 heads. How many numbers does each head work with?","answer":64,"tolerance":0.1,"slips":[{"value":9216,"say":"The vector is divided among the heads, not multiplied."}],"hints":["$768/12$"],"solution":["$768/12 = 64$."]}
```

```exercise
{"id":"tables","level":2,"q":"A layer with vectors of 512 numbers has four tables, for query, key, value and output, each with 512 rows and 512 columns, and no biases. How many weights does it have in total, with 8 heads?","answer":1048576,"tolerance":1,"slips":[{"value":8388608,"say":"The number of heads does not matter. Each head gets only a piece of the tables."},{"value":262144,"say":"That is one table. There are four."}],"hints":["One table: $512\\cdot512 = 262\\,144$","Four of them"],"solution":["$4\\cdot512^2 = 1\\,048\\,576$. With 1, 8 or 64 heads it is always the same."]}
```

```exercise
{"id":"angle","level":3,"q":"Rotary places turn a pair of numbers by 0.1 per place (in radians). The query stands at place 107, the key at place 112. By which angle are they turned against each other?","answer":0.5,"tolerance":0.001,"slips":[{"value":11.2,"say":"That is the angle of the key alone. We want the difference."},{"value":21.9,"say":"The angles are subtracted and not added."}],"hints":["Query: $107\\cdot0.1 = 10.7$. Key: $112\\cdot0.1 = 11.2$."],"solution":["$11.2 - 10.7 = 0.5$. At the places 7 and 12 it would also be 0.5. Only the distance of 5 counts."]}
```

**A larger challenge.** Build rotary places into `ManyHeads`: turn `q` and `k` with the function from the first program before they are compared (written in PyTorch). Remove the learned places. Does the network still say the letters backwards? And if you train with 12 letters and test with 14?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What is the advantage of 8 heads over 1, at the same vector size?","options":[
  {"t":"Eight times as many weights","why":"The number of weights stays the same."},
  {"t":"A word can follow several threads at the same time without mixing them up","ok":true,"why":"Each head has its own shares."},
  {"t":"It calculates eight times faster","why":"The amount of work is about the same."}]},
 {"id":"q2","q":"Someone forgets the places in a network that sorts reviews into good and bad. It still works quite well. Why?","options":[
  {"t":"Attention knows the order anyway","why":"It does not. Shuffled words give the same result."},
  {"t":"The network has learned the places by itself","why":"It cannot. The information is simply not there."},
  {"t":"For this task it matters more which words appear than where","ok":true,"why":"“Wonderful” and “boring” say a lot in any place. For translation it would fail."}]},
 {"id":"q3","q":"What is special about rotary places?","options":[
  {"t":"The score of two words depends on their distance, not on where in the text they stand","ok":true,"why":"Turning both by the same angle changes nothing."},
  {"t":"They need a learned vector for each place","why":"These are the learned places. Rotary places are calculated."},
  {"t":"They make the mask unnecessary","why":"The mask hides the future. That has nothing to do with places."}]}
]
```

## Summary

- Heads: several glances at the same time, each on a piece of the vector.
- The number of weights does not depend on the number of heads.
- Attention knows no order. The places must be added, as learned vectors, waves or turns.
- Rotary places make the distance count.

## Further reading

- Vaswani and others, [Attention is all you need](https://arxiv.org/abs/1706.03762) (2017): heads and waves
- Su and others, [RoFormer: rotary position embedding](https://arxiv.org/abs/2104.09864) (2021)
- Clark and others, [What does BERT look at?](https://arxiv.org/abs/1906.04341) (2019)
- Michel, Levy and Neubig, [Are sixteen heads really better than one?](https://arxiv.org/abs/1905.10650) (2019)
