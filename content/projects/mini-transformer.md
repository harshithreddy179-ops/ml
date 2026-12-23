## The problem

A language model does only one thing: it says what comes next. In this project you build one from the first line to the last. It sees nothing but letters, no words and no rules. After about a minute of training on three children’s books it writes words, commas and quotation marks, and most of the words are real English.

It will not tell a sensible story. With 112,000 numbers that is impossible. But it is the same machine as the large ones, small enough to see every part.

## What you need

[Self-attention](#/learn/self-attention), [heads and places](#/learn/multi-head-and-positions), [the transformer block](#/learn/transformer-block) and [BERT and GPT](#/learn/bert-and-gpt). About four hours. Training takes about a minute on an ordinary laptop, without a graphics card.

In the laboratory [Two small readers](#/playground/stories) you can play with a larger sister of this model. It has a million numbers and reads pieces of words instead of letters.

## The data

[stories.txt](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/stories.txt), 465,000 characters from three books that belong to everybody today: *Stories to Tell to Children* (Bryant, 1918), *The Adventures of Buster Bear* (Burgess, 1920) and *Alice’s Adventures in Wonderland* (Carroll, 1865). Only 65 different characters occur, among them the space and the line break.

The last tenth of each book stands at the end of the file. Learn from the first 90% and test on the rest.

## What you will have at the end

A complete transformer of about 80 lines, a table that shows how it gets better, and a program that continues any beginning that you type.

## Step by step

1. **Numbers for letters.** List all different characters and give each a number. Turn the whole text into one long row of numbers.
2. **Batches.** Cut out 32 pieces of 64 letters at random places. The question at each place is: which letter comes next? So the answers are the same piece, moved by one.
3. **Two baselines.** A pure guess among 65 characters has a loss of $\ln 65 = 4.17$. Counting which letter follows which gives 2.39. That is the mark to beat.
4. **The block.** Look, then think, each with a skip connection and a layer normalization. Do not forget the mask: no letter may see the ones after it.
5. **The writer.** Vectors for letters, plus vectors for places, then two blocks, then a score for each character.
6. **Test before you train.** Change the last letter of a text: the scores for all earlier places must stay the same. And the loss must start near 4.17.
7. **Train** 1,500 steps with a rate that first rises and then falls. Measure the loss on the held-out part, never on the learned one alone.
8. **Write.** Feed in a beginning, draw the next letter by chance, add it, and repeat. How many of the invented words exist?

::: check Your loss falls to 0.02 within two hundred steps, far below everything that others report. What is the most likely reason?
The mask is missing, or the answers are not moved by one letter. The model then sees the letter that it should guess and copies it. When a result is too good, search for the leak first.
:::

## The mathematics

At each place $t$ the model gives a probability to every character. The loss is the mean surprise about the character that really came:

$$
\mathcal{L} = -\frac{1}{n}\sum_{t=1}^{n} \ln P(x_{t+1} \mid x_1, \dots, x_t)
$$

::: symbols
$x_1, \dots, x_t$ | x one to x t | the characters read so far
$P(x_{t+1} \mid \dots)$ | probability of the next, given the ones before | how likely the model held the character that really came
$-\ln P$ | minus the logarithm | the surprise: 0 if it was sure and right, large if it had ruled this character out
$n$ | n | the number of places
:::

The number $e^{\mathcal{L}}$, the **perplexity**, is easier to picture. A loss of 1.62 means $e^{1.62} \approx 5$: the model hesitates as if it had to choose among 5 characters each time, instead of 65.

The mask sets the scores of all later places to $-\infty$ before softmax, so that their share becomes 0:

$$
s_{ij} = \begin{cases} \dfrac{q_i \cdot k_j}{\sqrt{d}} & j \le i \\ -\infty & j > i \end{cases}
$$

::: symbols
$s_{ij}$ | s i j | how well the key of place j fits the question of place i
$d$ | d | the length of one question: 64 numbers in 4 heads make 16
$j > i$ | j after i | the places that are not written yet
:::

## Starter code

```starter
import math
import re
import textwrap
from urllib.request import urlopen

import torch
import torch.nn.functional as F
from torch import nn

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/stories.txt"
TEXT = urlopen(URL).read().decode()
LETTERS = sorted(set(TEXT))
NUMBER = {letter: i for i, letter in enumerate(LETTERS)}
LENGTH, SIZE, HEADS, BLOCKS = 64, 64, 4, 2

def batch(data, count):
    """Random pieces of 64 letters, and the same pieces moved by one letter."""
    # your code
    return torch.zeros(count, LENGTH).long(), torch.zeros(count, LENGTH).long()

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        # your code: two normalizations, the tables for attention, the thinking part

    def forward(self, x):
        # your code: look, then think, each added to the old value
        return x

class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.letters = nn.Embedding(len(LETTERS), SIZE)
        # your code: places, blocks, and the end
        self.end = nn.Linear(SIZE, len(LETTERS))

    def forward(self, x):
        """x has the shape (texts, letters). The answer has (texts, letters, 65)."""
        # your code
        return self.end(self.letters(x))

def surprise(model, data):
    """The mean loss over all of the data."""
    rows = data[:(len(data) - 1) // LENGTH * LENGTH + 1]
    with torch.no_grad():
        scores = model(rows[:-1].view(-1, LENGTH))
    return F.cross_entropy(scores.flatten(0, 1), rows[1:]).item()

def train(model, data, steps=1500, rate=0.005):
    # your code
    pass

def write(model, start, count, temperature=0.7):
    """Continues the text by so many letters."""
    # your code
    return start

def real_words(text):
    """The share of the words with three or more letters that occur in the books."""
    known = set(re.findall(r"[a-z]{3,}", TEXT.lower()))
    words = re.findall(r"[a-z]{3,}", text.lower())
    return sum(word in known for word in words) / max(1, len(words))
```

```tests
data = torch.tensor([NUMBER[letter] for letter in TEXT])
cut = len(data) * 9 // 10
torch.manual_seed(0)
x, y = batch(data[:cut], 8)
assert x.shape == y.shape == (8, LENGTH), "batch gives two tables with 64 columns"
assert torch.equal(x[:, 1:], y[:, :-1]) and x.max() > 0, "the answers are the questions, moved by one letter"
model = Writer()
size = sum(w.numel() for w in model.parameters())
assert model(x).shape == (8, LENGTH, len(LETTERS)), "one score for each character at each place"
other = x.clone()
other[:, 40:] = 5
same = (model(x)[:, :40] - model(other)[:, :40]).abs().max().item()
assert same < 1e-4, "a letter sees what comes after it: check the mask"
other = x.clone()
other[:, 0], other[:, 1] = x[:, 3], x[:, 2]
assert (model(x)[:, 40] - model(other)[:, 40]).abs().max() > 1e-5, "place 40 does not notice a change at the start"
before = surprise(model, data[cut:])
assert 4 < before < 5.2, f"an untrained model should start near 4.17, not at {before:.2f}"
train(model, data[:cut])
after = surprise(model, data[cut:])
assert after < 1.8, f"the loss on the held-out part is {after:.2f}. Counting pairs of letters gives 2.39"
text = write(model, "Once upon a time ", 600)
assert text.startswith("Once upon a time ") and len(text) == 617, "check write"
assert real_words(text) > 0.75, f"only {real_words(text):.0%} of the words exist"
print(f"All tests passed. {size:,} numbers, held-out loss {before:.2f} before and {after:.2f} after")
print(f"{real_words(text):.0%} of the words with three or more letters are real:")
print(textwrap.fill(text[:300], 60))
```

## Hints

::: hint How do I cut pieces at random places?
`at = torch.randint(len(data) - LENGTH, (count,))` draws the starts. Stack `data[i:i + LENGTH + 1]` for each of them. The questions are all columns but the last, the answers all but the first.
:::
::: hint How do I split into heads?
One linear layer gives questions, keys and values together, three times 64 numbers. `chunk(3, dim=2)` separates them. `unflatten(2, (HEADS, -1)).transpose(1, 2)` turns (texts, letters, 64) into (texts, heads, letters, 16). At the end, `transpose(1, 2).flatten(2)` puts the heads together again.
:::
::: hint How do I build the mask?
`torch.ones(n, n, dtype=torch.bool).triu(1)` is true everywhere above the diagonal, which means for all later places. Then `scores.masked_fill(later, float("-inf"))` before softmax. Use the length `n` of the text that came in, because it is shorter than 64 at the beginning of `write`.
:::
::: hint My loss stops near 3.
Then the model has learned only how frequent each letter is. Often the learning rate is wrong, or `optimizer.zero_grad()` is missing. Try `AdamW` with 0.005 and `OneCycleLR`, and cut off extreme steps with `nn.utils.clip_grad_norm_(model.parameters(), 1.0)`.
:::
::: hint What if the text is longer than 64 letters?
The model has vectors for only 64 places. In `write`, always give it the last 64 letters: `ids[-LENGTH:]`.
:::
::: solution One solution, once you have tried
```python One solution
import math
import re
import textwrap
from urllib.request import urlopen

import torch
import torch.nn.functional as F
from torch import nn

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/stories.txt"
TEXT = urlopen(URL).read().decode()
LETTERS = sorted(set(TEXT))
NUMBER = {letter: i for i, letter in enumerate(LETTERS)}
LENGTH, SIZE, HEADS, BLOCKS = 64, 64, 4, 2

def batch(data, count):
    at = torch.randint(len(data) - LENGTH, (count,))
    rows = torch.stack([data[i:i + LENGTH + 1] for i in at])
    return rows[:, :-1], rows[:, 1:]

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(SIZE), nn.LayerNorm(SIZE)
        self.qkv, self.join = nn.Linear(SIZE, 3 * SIZE), nn.Linear(SIZE, SIZE)
        self.think = nn.Sequential(
            nn.Linear(SIZE, 4 * SIZE), nn.GELU(), nn.Linear(4 * SIZE, SIZE))

    def look(self, x):
        n = x.shape[1]
        q, k, v = [part.unflatten(2, (HEADS, -1)).transpose(1, 2)
                   for part in self.qkv(x).chunk(3, dim=2)]
        scores = q @ k.transpose(2, 3) / math.sqrt(SIZE / HEADS)
        later = torch.ones(n, n, dtype=torch.bool).triu(1)
        shares = scores.masked_fill(later, float("-inf")).softmax(dim=3)
        return self.join((shares @ v).transpose(1, 2).flatten(2))

    def forward(self, x):
        x = x + self.look(self.norm1(x))
        return x + self.think(self.norm2(x))

class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.letters, self.places = nn.Embedding(len(LETTERS), SIZE), nn.Embedding(LENGTH, SIZE)
        self.blocks = nn.Sequential(*[Block() for _ in range(BLOCKS)])
        self.end = nn.Sequential(nn.LayerNorm(SIZE), nn.Linear(SIZE, len(LETTERS)))

    def forward(self, x):
        h = self.letters(x) + self.places(torch.arange(x.shape[1]))
        return self.end(self.blocks(h))

def surprise(model, data):
    rows = data[:(len(data) - 1) // LENGTH * LENGTH + 1]
    with torch.no_grad():
        scores = model(rows[:-1].view(-1, LENGTH))
    return F.cross_entropy(scores.flatten(0, 1), rows[1:]).item()

def train(model, data, steps=1500, rate=0.005, watch=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    for step in range(steps):
        if watch:
            watch(step)
        x, y = batch(data, 32)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()

def write(model, start, count, temperature=0.7):
    ids = [NUMBER[letter] for letter in start]
    with torch.no_grad():
        for _ in range(count):
            scores = model(torch.tensor([ids[-LENGTH:]]))[0, -1]
            chance = (scores / temperature).softmax(dim=0)
            ids.append(torch.multinomial(chance, 1).item())
    return "".join(LETTERS[i] for i in ids)

def real_words(text):
    known = set(re.findall(r"[a-z]{3,}", TEXT.lower()))
    words = re.findall(r"[a-z]{3,}", text.lower())
    return sum(word in known for word in words) / max(1, len(words))

data = torch.tensor([NUMBER[letter] for letter in TEXT])
cut = len(data) * 9 // 10
kinds = len(LETTERS)
pairs = torch.bincount(data[:cut - 1] * kinds + data[1:cut], minlength=kinds ** 2).view(kinds, kinds) + 1.0
chance = pairs / pairs.sum(dim=1, keepdim=True)
print(f"guess: {math.log(kinds):.2f}   count pairs: {-chance[data[cut:-1], data[cut + 1:]].log().mean():.2f}\n")

torch.manual_seed(0)
model = Writer()
print("step   loss  real words   what it writes")

def report(step):
    if step in (0, 50, 200, 500, 1500):
        text = write(model, "Once upon a time ", 600)
        print(f"{step:4} {surprise(model, data[cut:]):6.2f} {real_words(text):10.0%}   {text[17:49]!r}")

train(model, data[:cut], watch=report)
report(1500)
print()
print(textwrap.fill(write(model, "The little bear ", 280), 60))
```

```output
guess: 4.17   count pairs: 2.39

step   loss  real words   what it writes
   0   4.35         6%   "e(:wLyzv-AKW;soXF.; W zXq('yP\n'F"
  50   2.94        11%   'tl  e tengr aat t i.o aerd on e '
 200   2.24        38%   'the cow mor ot the here ithow th'
 500   1.88        77%   "it to sees. He not's begale over"
1500   1.62        89%   'to she had so the must way a cri'

The little bear an who little Chattere to pretty so stuping
her make it self. I have the to heep, and said to the began
and one one the with wife was he wricklew the sat the
Electine little Fir Catcher ween to he came wime a very on
so for and the sight at I see was some until his a me! It
she a
```
:::

## Common mistakes

- **No mask, or the answers not moved.** The loss falls to almost nothing, and the text that it writes is rubbish, because while writing there is no future to copy from.
- **Measuring only on the learned text.** A larger model can learn three books by heart. Its loss there says nothing about new sentences.
- **Expecting sense.** This model has never seen the world, only 420,000 letters. That it learns to spell at all, without a single rule, is the remarkable part.
- **Temperature 0.** Dividing by zero fails. For the most likely letter each time, use `scores.argmax()`. The text then soon runs in circles.

## Take it further

- Take out one part at a time: the places, the thinking part, one of the blocks. Measure each time. Compare with the laboratory [Take a transformer apart](#/playground/block).
- Train it on your own language, or on your own messages. How many different characters do you need now?
- Give the model pieces of words instead of letters. What gets better, and what does it cost?
- Double the size or the number of steps. Which of the two helps more for the same time?
- Print the attention shares of one head for a sentence. Can you find a head that always looks at the letter before?
