## What are we learning?

Two ways to make a large model small: round its numbers, or let it teach a smaller model.

After this lesson you can:

- store a model in a quarter or an eighth of its memory,
- explain why many small scales work better than a single one,
- train a small network with the judgments of a large one,
- decide which of the two ways fits your problem.

## Why does it matter?

A model with 30 billion numbers, 2 bytes each, needs 60 GB. Hardly anybody has that at home. With 4 bits for each number, it is 15 GB, and a good laptop is enough. It also becomes faster, because a computer that writes text spends most of its time fetching numbers from memory. Nearly every model that runs on a phone or a laptop today was made smaller in one of these two ways, or in both.

## The idea in plain words

**[[quantization|Quantization]]** means rounding. With 4 bits you can write only 16 different values. So we take a small group of numbers, look for the largest, and choose a step that just reaches it. Then every number is stored as “how many steps”. We need the step itself only once for the whole group.

**[[distillation|Distillation]]** means teaching. A large, slow *teacher* looks at examples. A small *student* learns to give the same judgments. The trick: the student does not only hear “this is an 8”. It hears “8: 90%, 3: 8%, 5: 1%”. These small numbers say what the teacher knows about similar things.

::: analogy The master and the apprentice
A master tastes the soup of an apprentice. “Wrong!” helps little. “Nearly right. A little too sour, in the direction of the soup from last Tuesday” helps a lot. The apprentice learns something about *two* soups from one spoon. That is what the small percentages do.
:::

## See it happen

This is our story writer, rounded live on your device.

@lab rounding

1. Go down from 8 bits to 4. At which step do you first notice something in the text?
2. Stay at 4 bits and change the scale from “the whole table” to “each row”. Why does that help so much?
3. Find a model of at most 560 KB that still makes the same choice as the original in 7 of 10 cases.

## The mathematics

Rounding a group of numbers to $b$ bits:

$$
s = \frac{\max |w|}{2^{\,b-1} - 1} \qquad q = \text{round}\!\left(\frac{w}{s}\right) \qquad \hat w = s \cdot q
$$

::: symbols
$w$ | w | an exact number of the group
$b$ | b | the number of bits
$s$ | s | the step, also called *scale*. One for the whole group
$q$ | q | the whole number that is stored
$\hat w$ | w hat | the value the model calculates with from now on
:::

With 4 bits, $2^{3} - 1 = 7$, so $q$ runs from −7 to 7. The error is never larger than half a step.

For distillation, the teacher speaks with a [temperature](#/learn/sampling) $T$ of 2 to 10, so that its small percentages become visible:

$$
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

::: symbols
$z_i$ | z i | the score the teacher gives to class $i$
$T$ | T | the temperature. The higher, the more even the percentages
$p_i$ | p i | the percentage that the student should copy
:::

::: check A group has 31 small numbers and one very large one. What happens to the small ones?
The large one sets the step. The small ones are all rounded to 0, and their information is gone. Small groups limit the damage to 31 neighbours.
:::

## A worked example

**Rounding.** The numbers are 0.31, −0.08, 0.77 and −0.45, and we have 4 bits. The step is $0.77 / 7 = 0.11$.

| Exact | Divided by the step | Stored | Used |
|---|---|---|---|
| 0.31 | 2.82 | 3 | 0.33 |
| −0.08 | −0.73 | −1 | −0.11 |
| 0.77 | 7 | 7 | 0.77 |
| −0.45 | −4.09 | −4 | −0.44 |

**Teaching.** A teacher gives the scores 2, 6 and 4 to the classes “3”, “8” and “5”.

| Class | $T = 1$ | $T = 4$ |
|---|---|---|
| 3 | 2% | 19% |
| 8 | 87% | 50% |
| 5 | 12% | 31% |

With $T = 4$, the student hears clearly: an 8, but more like a 5 than like a 3.

## Build it from scratch

First we round the story writer. We compare one step for a whole table with one step for every 32 numbers.

```python Rounding a language model
import io
import zipfile
from urllib.request import urlopen

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
box.extractall("storyteller")
tok = AutoTokenizer.from_pretrained("storyteller")
text = urlopen(URL + "stories.txt").read().decode()
ids = torch.tensor(tok(text)["input_ids"])
pages = ids[-64 * 96 :].view(64, 96)

def rounded(table, bits, group):
    top = 2 ** (bits - 1) - 1
    parts = table.reshape(-1, group)
    step = parts.abs().amax(1, keepdim=True) / top
    whole = (parts / step).round()
    return (whole * step).view_as(table)

def test(bits, group=None):
    model = AutoModelForCausalLM.from_pretrained("storyteller").eval()
    size = 0
    for p in model.parameters():
        if p.dim() == 2 and bits < 32:
            n = group or p.numel()
            p.data = rounded(p.data, bits, n)
            size += p.numel() * bits / 8 + p.numel() / n * 4
        else:
            size += p.numel() * 4
    with torch.no_grad():
        return size / 1000, model(pages, labels=pages).loss.item()

numbers = torch.tensor([0.31, -0.08, 0.77, -0.45])
for bits in (4, 3, 2):
    print(bits, "bits:", [f"{v:.2f}" for v in rounded(numbers, bits, 4)])

print("\n      one step a table   one for 32")
print("bits    KB  surprise    KB  surprise")
print("  32 {:5.0f}{:10.2f}".format(*test(32)))
for bits in (8, 6, 5, 4, 3, 2):
    a, b = test(bits), test(bits, 32)
    print(f"{bits:4}{a[0]:6.0f}{a[1]:10.2f}{b[0]:6.0f}{b[1]:10.2f}")
```

```output
4 bits: ['0.33', '-0.11', '0.77', '-0.44']
3 bits: ['0.26', '-0.00', '0.77', '-0.51']
2 bits: ['0.00', '-0.00', '0.77', '-0.77']

      one step a table   one for 32
bits    KB  surprise    KB  surprise
  32  4009      2.81
   8  1023      2.82  1147      2.81
   6   774      2.95   899      2.82
   5   650      3.38   774      2.84
   4   525      4.34   650      2.94
   3   401      7.35   525      3.54
   2   277      7.65   401      7.19
```

::: lines
parts = table.reshape(-1, group) | Cuts the table into groups, one in each row
step = parts.abs().amax(1, keepdim=True) / top | The step of each group. Its largest number becomes exactly 7 (with 4 bits)
if p.dim() == 2 and bits < 32: | We round only tables. The short lists beside them are few and sensitive, so they stay exact
size += p.numel() * bits / 8 + p.numel() / n * 4 | The bytes for the numbers, plus 4 bytes for every step
:::

With 8 bits, nothing happens. With 4 bits, one step for the whole table ruins the model, while small groups hardly hurt it. Compare also the two models of 525 KB: rather 3 bits with good steps than 4 bits with bad ones.

Now the teaching. A large network learns all ten digits. Then a small one learns from it, and we hide **every single 3** from the student. Can it still recognize one?

```python A digit the student has never seen
import io
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
data = np.load(io.BytesIO(urlopen(URL + "digits28.npz").read()))
x = torch.tensor(data["train"]).float().flatten(1) / 255
y = torch.tensor(data["train_label"]).long()
test_x = torch.tensor(data["test"]).float().flatten(1) / 255
test_y = torch.tensor(data["test_label"]).long()

def shifted(x):
    move = tuple(torch.randint(-2, 3, (2,)).tolist())
    return x.view(-1, 28, 28).roll(move, (1, 2)).flatten(1)

def train(model, x, target, steps, rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    for _ in range(steps):
        i = torch.randint(len(x), (100,))
        pictures = shifted(x[i])
        loss = F.cross_entropy(model(pictures), target(pictures, i))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()

def report(name, model, bonus=0.0):
    with torch.no_grad():
        scores = model(test_x)
    scores[:, 3] += bonus
    hit = scores.argmax(1) == test_y
    numbers = sum(p.numel() for p in model.parameters())
    print(f"{name:17}{numbers:>10,}{hit.float().mean():6.0%}"
          f"{hit[test_y == 3].float().mean():7.0%}")

def small():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(784, 30), nn.ReLU(), nn.Linear(30, 10))

print(f"{'':17}{'numbers':>10}{'right':>6}{'the 3s':>7}")
torch.manual_seed(0)
teacher = nn.Sequential(
    nn.Linear(784, 800), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(800, 800), nn.ReLU(), nn.Dropout(0.5), nn.Linear(800, 10))
train(teacher, x, lambda pictures, i: y[i], 1500, 0.001)
report("teacher", teacher)

seen, seen_y = x[y != 3], y[y != 3]
alone = train(small(), seen, lambda pictures, i: seen_y[i], 4000, 0.002)
report("student, alone", alone)

T = 4
def judgment(pictures, i):
    with torch.no_grad():
        return (teacher(pictures) / T).softmax(1)

class Warm(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = small()

    def forward(self, x):
        return self.net(x) / T

taught = train(Warm(), seen, judgment, 4000, 0.002).net
report("student, taught", taught)
report("  with a bonus", taught, bonus=2)
```

```output
                    numbers right the 3s
teacher           1,276,810   96%    89%
student, alone       23,860   85%     0%
student, taught      23,860   84%    14%
  with a bonus       23,860   88%    50%
```

::: lines
seen, seen_y = x[y != 3], y[y != 3] | Every 3 is removed. Neither student ever sees one
return (teacher(pictures) / T).softmax(1) | The teacher marks the pictures with percentages. For a sloppy 8 it may say “a little like a 3”
return self.net(x) / T | The student speaks with the same temperature while it learns
report("  with a bonus", taught, bonus=2) | The student has learned that “3” never wins, so it is too shy. We add 2 points to its score for the 3
:::

The student that learned alone finds no 3 at all. How could it? The taught student recognizes nearly half of them, and with a small correction two thirds, although it has never seen a single one. It heard often enough how much an 8 or a 5 *looked like* a 3. Geoffrey Hinton, who published this experiment in 2015 with two colleagues, called it *dark knowledge*.

## The same thing with a library

`torchao` is the library of PyTorch for smaller numbers. We round the judge from the lesson on [grading answers](#/learn/evaluating-answers) and ask: does it still give the same verdicts?

```python Rounding a real model to 8 bits
import io
import json
from urllib.request import urlopen

import pandas as pd
import torch
from torchao.quantization import Int8WeightOnlyConfig, quantize_
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
book = dict(json.load(urlopen(URL + "handbook.json"))["sections"])
claims = pd.read_csv(URL + "claims.csv")
tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
ask = ("Premise: {}\n\nHypothesis: {}\n\n"
       "Does the premise entail the hypothesis?\n\n"
       "OPTIONS:\n- yes\n- it is not possible to tell\n- no")
x = tok([ask.format(book[s], c)
         for s, c in zip(claims["section"], claims["claim"])],
        return_tensors="pt", padding=True)
words = [tok(word).input_ids[0] for word in ("yes", "it", "no")]

def judge(model):
    start = torch.zeros(len(claims), 1, dtype=torch.long)
    with torch.no_grad():
        scores = model(**x, decoder_input_ids=start).logits[:, 0]
    return scores[:, words].softmax(1)[:, 0]

def megabytes(model):
    file = io.BytesIO()
    torch.save(model.state_dict(), file)
    return file.tell() / 1e6

before, size = judge(model), megabytes(model)
quantize_(model, Int8WeightOnlyConfig())
after = judge(model)
print(f"size: {size:.0f} -> {megabytes(model):.0f} MB")
same = ((before > 0.5) == (after > 0.5)).sum()
print(f"same verdict on {same} of {len(claims)} claims")
print(f"largest change of a percentage: {(before - after).abs().max():.0%}")
```

```output
size: 990 -> 323 MB
same verdict on 32 of 32 claims
largest change of a percentage: 4%
```

::: lines
quantize_(model, Int8WeightOnlyConfig()) | Rounds every normal layer of the model. The name ends with `_` because it changes the model itself
megabytes(model) | It is more than a quarter of the old size, because the table of the word arrows stays exact
:::

You rarely have to do this yourself. Most open models can be downloaded already rounded. The file name tells you how: “Q4” stands for 4 bits. Better methods such as GPTQ and AWQ do not simply take the nearest value. They look at which numbers matter for the output.

Distillation is just as common. The small versions of many model families of 2025 and 2026 learned from their big sisters: DeepSeek, Qwen and Gemma describe it in their reports.

## Common mistakes

::: mistake “The average got only 1% worse, so everything is fine”
Rounding does not hurt everything equally. Frequent, easy things survive. Rare languages, long sums and long texts suffer first, and they hardly show in an average. Test the rounded model on *your* task, with your golden set.
:::

- **Fewer bits, but not faster.** Your program and your chip must be able to calculate with the small numbers. Otherwise they are first converted back.
- **Training with rounded numbers.** The steps of learning are smaller than a rounding step, so nothing moves. That is why QLoRA trains an exact detour.
- **A bad teacher.** The student copies the mistakes and prejudices too.
- **Using the answers of a paid service as a teacher.** Many providers forbid it in their terms. Read them first.

## Try it yourself

```exercise
{"id":"four-bits","level":1,"q":"A model has 7 billion numbers. How many GB does it need with 4 bits for each number?","answer":3.5,"tolerance":0.05,"slips":[{"value":28,"say":"That is with 4 *bytes*. A byte has 8 bits."},{"value":7,"say":"That is with 8 bits, one byte for each number."}],"hints":["4 bits are half a byte."],"solution":["$7 \\times 0.5 = 3.5$ GB"]}
```

```exercise
{"id":"round-one","level":2,"q":"The largest number of a group is 1.4. You have 4 bits, so the whole numbers run from −7 to 7. Which value does the model use instead of 0.53?","answer":0.6,"tolerance":0.001,"slips":[{"value":3,"say":"That is the stored whole number. Multiply it by the step."},{"value":0.4,"say":"$0.53 / 0.2 = 2.65$ is rounded up to 3, not down."},{"value":0.5,"say":"The step is not 0.1. It is $1.4 / 7$."}],"hints":["The step is $1.4 / 7 = 0.2$.","$0.53 / 0.2 = 2.65$, which is rounded to 3."],"solution":["$3 \\times 0.2 = 0.6$"]}
```

```exercise
{"id":"overhead","level":3,"q":"30 billion numbers are stored with 4 bits each. Every group of 32 numbers also needs one step with 16 bits. How many GB is that together? One decimal place.","answer":16.9,"tolerance":0.06,"slips":[{"value":15,"say":"You forgot the steps."},{"value":75,"say":"The 16 bits are shared by 32 numbers."}],"hints":["The step adds $16 / 32 = 0.5$ bits to each number.","So each number needs 4.5 bits."],"solution":["$30 \\times 4.5 / 8 = 16.875$, so $16.9$ GB."]}
```

**A larger challenge.** Round only one table of the story writer at a time to 3 bits, and leave all others exact. Which table is the most sensitive? Then build a mixture: more bits for the sensitive ones, fewer for the others. Can you beat the 525 KB model from above?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why is a separate step for every 32 numbers better than one for the whole table?","options":[
  {"t":"Because more steps need less memory","why":"They need more. That is the price, but it is a small one."},
  {"t":"Because one unusually large number then spoils only its own group","ok":true,"why":"Everywhere else the step stays small, and the rounding fine."},
  {"t":"Because 32 numbers fit into 4 bits","why":"Every number has its own 4 bits."}]},
 {"id":"q2","q":"What does the student learn from “8: 90%, 3: 8%” that it does not learn from “8”?","options":[
  {"t":"How similar this picture is to a 3","ok":true,"why":"From many such hints, it learned to recognize a digit that it had never seen."},
  {"t":"That the teacher is not certain and should be ignored","why":"The uncertainty is exactly the valuable part."},
  {"t":"That the label is probably wrong","why":"The 8 is still by far the most likely class."}]},
 {"id":"q3","q":"You have a good model, but it is a little too large for your laptop. You have no training data. What do you do?","options":[
  {"t":"Distillation","why":"For that you need many examples, time and a second network."},
  {"t":"Train a new, smaller model from nothing","why":"That needs even more of everything."},
  {"t":"Load it with 4 bits","ok":true,"why":"Rounding needs no training and takes minutes. Then test it on your task."}]}
]
```

## Summary

- Quantization stores each number as a few steps. 8 bits cost almost nothing, 4 bits usually little.
- One step for each small group keeps outliers from spoiling the rest.
- Distillation lets a small network learn the judgments of a large one, including the small percentages.
- After both, test on your own task.

## Further reading

- Hinton, Vinyals and Dean, [Distilling the knowledge in a neural network](https://arxiv.org/abs/1503.02531) (2015): with the experiment of the missing 3
- Frantar and others, [GPTQ](https://arxiv.org/abs/2210.17323) (2022): how to round cleverly
- [torchao](https://docs.pytorch.org/ao/stable/): the library with all its settings
