## What are we learning?

How a finished model answers thousands of people quickly, and what decides the speed.

After this lesson you can:

- estimate whether a model fits into a machine, and how fast it can be at best,
- explain why a server lets many people share each step,
- compare two ways of filling the places of a batch,
- use a small model to make a large one faster, without changing a word.

## Why does it matter?

Training happens once. Answering happens millions of times. For a product that people like, answering soon costs more than the training did. A model that needs half the time costs half the money, and nobody waits in front of an empty screen. The nice thing: the main ideas are simple, and you can estimate everything on a piece of paper.

## The idea in plain words

To write one token, the machine has to read **all numbers of the model** from memory. Calculating is quick. Fetching is slow. So the speed limit is: how many times per second can the memory be read? From this follow four tricks:

1. **Keep notes.** The [KV cache](#/learn/context-windows) remembers what was already calculated for the text so far.
2. **Share the trip.** If 30 people ask at the same time, the machine fetches the numbers once and uses them for all 30. This is a batch.
3. **Fetch less.** Smaller numbers ([quantization](#/learn/quantization-and-distillation)), or a [[mixture-of-experts|mixture of experts]]: a model that uses only a small part of its numbers for each token.
4. **Guess ahead.** A tiny model guesses the next few words. The large one checks all of them in one single trip. This is called [[speculative-decoding|speculative decoding]].

::: analogy The ferry
A ferry needs ten minutes to cross the river, with one passenger or with fifty. So it is wasteful to go for a single one. But if it waits until all fifty have finished their coffee on the other side, everybody gets angry. The best ferry crosses all the time. At every crossing, those who are ready get off, and those who are waiting get on.
:::

## See it happen

First the memory: which model fits into which machine?

@lab fits

1. Find the largest model that fits into a laptop with 16 GB. What did you have to give up?
2. Let 64 people talk to the model at the same time. Which part of the memory grows?
3. Compare Nemotron Cascade 3 with Nanbeige 4.3. Both have about 30 billion numbers. Why is one of them ten times faster?

And now the ferry. Two servers get the same requests.

@lab batching

1. Watch it run. Which answer keeps the upper plan waiting?
2. Make all answers equally long. What is left of the difference?
3. Find requests for which refilling needs at most half the time.

## The mathematics

In one step, the machine reads the numbers of the model once, and the notes of each of the $n$ people. Then everybody gets one token. So the highest possible speed is

$$
\text{tokens per second} \le \frac{n \cdot v}{M + n \cdot C}
$$

::: symbols
$n$ | n | how many people are served in the same step
$v$ | v | how many GB the memory can deliver in a second
$M$ | M | the size of the numbers that are used for one token, in GB
$C$ | C | the size of the notes (the cache) of one conversation, in GB
:::

With few people, $M$ dominates. Then twice as many people get nearly twice as many tokens. With many people, the notes dominate, and it pays less and less. For a single person, the speed is $v / (M + nC)$: every further guest makes it a little slower.

::: check A mixture of experts has 30 billion numbers but uses only 3 billion for each token. What does it save?
Time, not memory. $M$ becomes ten times smaller, but all 30 billion must be there, because the next token may need others.
:::

## A worked example

A model with 8 billion numbers at 4.5 bits needs $8 \times 4.5 / 8 = 4.5$ GB. A conversation has notes of 0.5 GB. The graphics card delivers 1,000 GB per second.

| People | Read in one step | Steps per second | Tokens for each | Tokens for all |
|---|---|---|---|---|
| 1 | 5 GB | 200 | 200 | 200 |
| 4 | 6.5 GB | 154 | 154 | 615 |
| 16 | 12.5 GB | 80 | 80 | 1,280 |
| 64 | 36.5 GB | 27 | 27 | 1,753 |

From 1 to 16 people, the same card does six times the work. From 16 to 64, everybody waits three times as long, for only a third more. A person reads about 5 words per second. So 80 tokens per second are more than enough, and even 27 are comfortable.

## Build it from scratch

First the ferry in 25 lines. Fourteen requests, four places.

```python Waiting for the longest, or refilling at once
import random

random.seed(3)
jobs = [(i * 4, max(3, round(random.expovariate(1 / 24))))
        for i in range(14)]
PLACES = 4

def together(jobs):
    now, starts, queue = 0, [], list(jobs)
    while queue:
        now = max(now, queue[0][0])
        ready = [j for j in queue if j[0] <= now][:PLACES]
        queue = queue[len(ready):]
        starts += [(now, j) for j in ready]
        now += max(tokens for _, tokens in ready)
    return starts

def refilling(jobs):
    free, starts = [0] * PLACES, []
    for arrives, tokens in jobs:
        place = free.index(min(free))
        begin = max(free[place], arrives)
        starts.append((begin, (arrives, tokens)))
        free[place] = begin + tokens
    return starts

print("lengths:", [tokens for _, tokens in jobs])
for name, plan in (("all together", together), ("refilling", refilling)):
    starts = plan(jobs)
    end = max(begin + tokens for begin, (_, tokens) in starts)
    wait = sum(begin - came for begin, (came, _) in starts) / len(starts)
    busy = sum(tokens for _, tokens in jobs) / (end * PLACES)
    print(f"{name:13} steps {end:4}  average wait {wait:5.1f}  "
          f"places in use {busy:.0%}")
```

```output
lengths: [7, 19, 11, 22, 24, 3, 3, 44, 7, 6, 130, 15, 43, 16]
all together  steps  224  average wait  23.1  places in use 39%
refilling     steps  170  average wait   0.5  places in use 51%
```

::: lines
jobs = [(i * 4, max(3, round(random.expovariate(1 / 24)))) | A new request every 4 steps. Most answers are short, a few are very long
now += max(tokens for _, tokens in ready) | The whole group waits for its slowest member
place = free.index(min(free)) | The place that is free first gets the next request. This is *continuous batching*, and every modern server does it
:::

Now guessing ahead. Our helper is not even a network. It is a table: which token followed most often after these two? The large model checks the guesses. It keeps those that it would have written itself, and corrects the first wrong one.

```python Guessing ahead with a table
import collections
import io
import zipfile
from urllib.request import urlopen

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
box.extractall("storyteller")
tok = AutoTokenizer.from_pretrained("storyteller")
model = AutoModelForCausalLM.from_pretrained("storyteller")
ids = tok(urlopen(URL + "stories.txt").read().decode())["input_ids"]

table = collections.defaultdict(collections.Counter)
for a, b, c in zip(ids, ids[1:], ids[2:]):
    table[a, b][c] += 1

def guess(text, k):
    new = []
    for _ in range(k):
        seen = table.get(tuple((text + new)[-2:]))
        if seen:
            new.append(seen.most_common(1)[0][0])
    return new

def write(text, length, k):
    text, end, trips = list(text), len(text) + length, 0
    while len(text) < end:
        plan = guess(text, k)
        with torch.no_grad():
            scores = model(torch.tensor([(text + plan)[-96:]])).logits[0]
        said = scores[-len(plan) - 1 :].argmax(1).tolist()
        trips += 1
        right = 0
        while right < len(plan) and plan[right] == said[right]:
            right += 1
        text += plan[:right] + [said[right]]
    return text[:end], trips

starts = ["once upon a time there was a little",
          "the queen looked at alice and said",
          "one day farmer brown's boy went to the",
          "the fox was very hungry, so he"]
alone = [write(tok(s)["input_ids"], 60, 0) for s in starts]
print("guesses  trips  tokens a trip  same text")
for k in (0, 1, 2, 4):
    runs = [write(tok(s)["input_ids"], 60, k) for s in starts]
    trips = sum(t for _, t in runs)
    same = [text for text, _ in runs] == [text for text, _ in alone]
    print(f"{k:7}{trips:7}{240 / trips:15.2f}  {same}")
```

```output
guesses  trips  tokens a trip  same text
      0    240           1.00  True
      1    185           1.30  True
      2    166           1.45  True
      4    163           1.47  True
```

::: lines
said = scores[-len(plan) - 1 :].argmax(1).tolist() | One trip gives the model’s own choice after *every* position. So it can check all guesses at once
while right < len(plan) and plan[right] == said[right]: | Keep guesses as long as they are exactly what the model would have written
text += plan[:right] + [said[right]] | The accepted guesses, plus one token from the model itself. So every trip brings at least one
same = [text for text, _ in runs] == [text for text, _ in alone] | The proof: not one token is different
:::

A silly table saves a third of the trips, for free. The text stays exactly the same, because the large model has the last word about every token.

## The same thing with a library

In `transformers`, any smaller model with the same tokens can be the helper. We count how often each of the two networks runs.

```python A small network helps a large one
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "openai-community/gpt2"
tok = AutoTokenizer.from_pretrained(name)
large = AutoModelForCausalLM.from_pretrained(name)
small = AutoModelForCausalLM.from_pretrained("distilbert/distilgpt2")
trips = {"large": 0, "small": 0}

def count(which):
    def hook(*_):
        trips[which] += 1
    return hook

large.register_forward_hook(count("large"))
small.register_forward_hook(count("small"))
for start in ("The three most important things about cooking rice are",
              "The weather forecast for tomorrow says"):
    x = tok(start, return_tensors="pt")
    texts = []
    print(start)
    for helper in (None, small):
        trips.update(large=0, small=0)
        out = large.generate(**x, max_new_tokens=60, do_sample=False,
                             assistant_model=helper,
                             pad_token_id=tok.eos_token_id)
        texts.append(tok.decode(out[0]))
        print(f"   large {trips['large']:3}   small {trips['small']:3}")
    print("   same text:", texts[0] == texts[1])
```

```output
The three most important things about cooking rice are
   large  60   small   0
   large  14   small 111
   same text: True
The weather forecast for tomorrow says
   large  60   small   0
   large  19   small 160
   same text: True
```

::: lines
large.register_forward_hook(count("large")) | A hook is a function that PyTorch calls after every run of the network. Ours only counts
assistant_model=helper | The only change. It works with every pair of models that use the same tokenizer
:::

The large network runs only 14 or 19 times instead of 60. Was it faster? In our test on a laptop processor: no! DistilGPT-2 is half as large as GPT-2, so its many small trips cost more than they saved. The helper has to be **much** smaller. Real servers use helpers of a few percent, or train a small extra part of the model to guess its next tokens.

For real services, nobody writes this by hand. Programs such as vLLM and SGLang bring all the tricks along: notes, refilling, rounding, guessing. Starting a server is one line (not run here, it needs a graphics card):

```text A server for a whole team, with vLLM
pip install vllm
vllm serve Qwen/Qwen2.5-1.5B-Instruct

# in another window: ask it like any large service
from openai import OpenAI
client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
answer = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "Why is the sky blue?"}])
print(answer.choices[0].message.content)
```

On your own laptop, programs such as Ollama, LM Studio and llama.cpp do the same for one person.

## Common mistakes

::: mistake Measuring the speed with one person
“Our server writes 200 tokens per second!” Yes, for you, at night. With 50 people it looks completely different. Measure with as many requests as you expect, and look at three numbers: the time until the first token, the speed of each person, and the tokens of all together.
:::

- **Forgetting the notes.** The model fits into the memory, but not the conversations of 40 people.
- **Only the average.** One person in twenty waits ten seconds, and the average hides it. Look at the slowest 5%.
- **Unlimited answers.** Always set a maximum length. One answer that never ends blocks a place.
- **Too many people at once.** If the total barely grows, but everybody waits longer, the batch is too large.

## Try it yourself

```exercise
{"id":"limit","level":1,"q":"A model has 7 GB, and the notes of your conversation have 1 GB. Your laptop reads 80 GB per second. How many tokens per second are possible at best?","answer":10,"tolerance":0.05,"slips":[{"value":11.4,"say":"You forgot the notes. They have to be read in every step, too."},{"value":640,"say":"Divide, do not multiply: how often do 8 GB fit into 80 GB?"}],"hints":["In each step, $7 + 1 = 8$ GB are read."],"solution":["$80 / 8 = 10$ tokens per second."]}
```

```exercise
{"id":"batch","level":2,"q":"The same model and laptop. Now 5 people ask at the same time, each with 1 GB of notes. How many tokens per second do all of them get together, at best? One decimal place.","answer":33.3,"tolerance":0.1,"slips":[{"value":50,"say":"The notes of all five have to be read in every step. So each step takes longer."},{"value":6.7,"say":"That is the speed for one person. All five together get five times that."}],"hints":["One step reads $7 + 5 \\times 1 = 12$ GB.","There are $80 / 12 = 6.67$ steps per second, and each step gives 5 tokens."],"solution":["$5 \\times 80 / 12 = 33.3$ tokens per second. More than three times as many as for one person."]}
```

```exercise
{"id":"helper","level":3,"q":"In our library test, the large model ran 14 times and the small one 111 times for 60 tokens. Suppose one run of the small model costs only 5% of a run of the large one. How many times faster is this than 60 large runs? One decimal place.","answer":3.1,"tolerance":0.06,"slips":[{"value":4.3,"say":"The 111 small runs are not free. They cost as much as 5.55 large ones."},{"value":0.5,"say":"You counted the small runs as if they cost as much as large ones."}],"hints":["Cost: $14 + 111 \\times 0.05$ large runs.","$60 / 19.55$"],"solution":["$14 + 5.55 = 19.55$ and $60 / 19.55 = 3.07$, so $3.1$ times as fast. With a helper of half the size, it would cost $14 + 55.5 = 69.5$ runs, more than without it."]}
```

**A larger challenge.** In the ferry program, change the number of places from 1 to 12 and draw the average waiting time against the places in use. Where would you stop buying machines?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why can a server answer 16 people nearly as fast as one?","options":[
  {"t":"The numbers of the model are fetched once and used for all 16","ok":true,"why":"Fetching is the slow part. The calculations for 16 people hardly matter."},
  {"t":"All 16 get the same answer","why":"Each conversation has its own notes and its own words."},
  {"t":"It answers them one after another, only faster","why":"That would take 16 times as long."}]},
 {"id":"q2","q":"What can speculative decoding change about the answer (with a temperature of 0)?","options":[
  {"t":"It becomes a little worse, because a small model writes it","why":"The small model only suggests. Every token is checked."},
  {"t":"It becomes shorter","why":"The length is not affected."},
  {"t":"Nothing","ok":true,"why":"Only guesses that the large model would have written itself are kept. Our program compared the texts."}]},
 {"id":"q3","q":"A mixture of experts has 200 billion numbers and uses 10 billion for each token. What do you need?","options":[
  {"t":"Memory for 10 billion numbers","why":"Which 10 billion are needed changes with every token. All of them have to be there."},
  {"t":"Memory for 200 billion numbers, but it writes as fast as a model with 10 billion","ok":true,"why":"Large in memory, small in work. That is why such models are popular on servers."},
  {"t":"Twenty machines, one for each expert","why":"Spreading is possible, but not necessary if the memory is large enough."}]}
]
```

## Summary

- Writing one token means reading the model once. Memory speed sets the limit.
- A batch shares this trip. Refilling free places at once keeps everybody moving.
- Smaller numbers and mixtures of experts read less. Notes avoid repeated work.
- A tiny helper guesses, the large model checks: the same text in fewer trips.

## Further reading

- Kwon and others, [Efficient memory management for language model serving](https://arxiv.org/abs/2309.06180) (2023): the paper behind vLLM
- Leviathan and others, [Fast inference from transformers via speculative decoding](https://arxiv.org/abs/2211.17192) (2022): with the proof that nothing changes
- [Inside vLLM](https://vllm.ai/blog/anatomy-of-vllm): how a modern server works inside
