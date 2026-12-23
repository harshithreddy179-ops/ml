## What are we learning?

What a language model can see when it answers, and why this window has an end.

After this lesson you can:

- say exactly what a model knows about your conversation, and what it does not,
- teach a model a new task without changing a single one of its numbers,
- build the [[kv-cache]], the trick without which every chatbot would be unbearably slow,
- calculate how much memory and how much money a long conversation needs.

## Why does it matter?

“It has forgotten what I said at the beginning.” “It ignores the document I gave it.” “Why does the same question cost more in the evening than in the morning?” All three have the same cause: the [[context-window|context window]]. Whoever builds with language models spends more time on the question *what do I put into the window?* than on anything else.

## The idea in plain words

A language model has no memory. When it has answered you, it forgets everything at once. With your next message, the program sends it **the whole conversation again from the beginning**, and it reads everything anew. What looks like a memory is a text that gets longer and longer.

The context window is the largest number of tokens the model can look at in one go: instructions, documents, the conversation so far, and also the answer it is writing. GPT-2 had 1,024 tokens, about two pages. Many models of 2026 have between 128,000 and a million, which is a shelf of books.

What stands in the window has a power that surprised even its inventors. Write this:

“France: Paris. Japan: Tokyo. Kenya: ”

Nobody has trained the model for a quiz about capitals. It sees two examples, understands the pattern, and continues it. This is called [[in-context-learning|in-context learning]]. The numbers of the model do not change. Still, it does something new. We measured it with GPT-2 (355 million numbers), 40 questions for each task:

| Examples in the prompt | Capitals | Opposites | Past tense |
|---|---|---|---|
| none | 0% | 0% | 0% |
| 1 | 82% | 20% | 18% |
| 4 | 92% | 88% | 70% |
| 16 | 92% | 90% | 92% |

::: analogy The expert without a memory
Imagine an expert who forgets everything as soon as you leave the room. Each time you come back, you have to put the whole file on the desk again. The expert reads incredibly fast. But the desk has a certain size, and in a very thick file even an expert overlooks a note on page 412.
:::

## See it happen

@lab horizon

1. Set the memory to one token. What can the model still guess, and why?
2. Look for a word that needs more than 32 tokens of memory. What does it refer to?
3. When you double the memory, how much does the surprise fall? Is it worth as much at the end as at the beginning?

## The mathematics

In [self-attention](#/learn/self-attention), each token makes a key and a value, and every later token looks at them. They never change again. So we calculate them once and keep them. These notes are the [[kv-cache]], and they fill the memory:

$$
\text{memory} = n \cdot 2 \cdot L \cdot H \cdot d \cdot b
$$

::: symbols
$n$ | n | the number of tokens in the window
$2$ | | a key and a value
$L$ | L | the number of layers
$H$ | H | how many heads keep their own keys and values
$d$ | d | how many numbers each of these keys has
$b$ | b | bytes per number, usually 2
:::

SmolLM3, a model with 3 billion numbers, has $L = 36$, $H = 4$ and $d = 128$. So each token costs $2 \cdot 36 \cdot 4 \cdot 128 \cdot 2 = 73{,}728$ bytes, that is 72 KiB. If you fill its window of 131,072 tokens, the notes need 9 GiB. That is more than the model itself.

**And the time?** Without notes, the model has to read all $n$ tokens again for each new token, so $1 + 2 + \dots + n \approx n^2/2$ in total. With notes it reads each token once.

::: check A model has a window of 8,000 tokens. You send it a text of 7,900 tokens and ask for a summary of one page. What happens?
Only 100 tokens are left for the answer, so it breaks off in the middle of a sentence. The answer has to fit into the window too.
:::

## A worked example

You chat. Each of your questions has 50 tokens, each answer 150.

| Round | The model reads | New in it |
|---|---|---|
| 1 | 50 | 50 |
| 2 | 250 | 200 |
| 3 | 450 | 200 |
| 4 | 650 | 200 |
| together | 1,400 | 650 |

You wrote 200 tokens in four rounds, but 1,400 were read. After twenty rounds it is 39,000. This is why a long conversation gets more expensive with every question. If the service keeps the notes between your messages, it only has to calculate the column on the right. For the repeated part, many services then take a tenth of the usual price or less.

## Build it from scratch

Our story writer, once more in NumPy, this time with notes. The function `read` takes only the new tokens and finds everything else in `notes`.

```python Read every token only once
import io
import zipfile
from urllib.request import urlopen

import numpy as np
from safetensors.numpy import load
from tokenizers import Tokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
tok = Tokenizer.from_str(box.read("tokenizer.json").decode())
w = {k.removeprefix("transformer."): v.astype("float32")
     for k, v in load(box.read("model.safetensors")).items()}

def layer(x, name):
    return x @ w[name + ".weight"] + w[name + ".bias"]

def norm(x, name):
    x = x - x.mean(-1, keepdims=True)
    x = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-5)
    return x * w[name + ".weight"] + w[name + ".bias"]

def heads(x):
    return x.reshape(len(x), 4, 32).transpose(1, 0, 2)

def read(ids, notes):
    old = len(notes[0][0]) if notes else 0
    places = w["wpe.weight"][old:old + len(ids)]
    x = w["wte.weight"][ids] + places
    for b in range(4):
        name = f"h.{b}."
        qkv = layer(norm(x, name + "ln_1"), name + "attn.c_attn")
        q, k, v = np.split(qkv, 3, axis=-1)
        if old:
            k = np.vstack([notes[b][0], k])
            v = np.vstack([notes[b][1], v])
            notes[b] = (k, v)
        else:
            notes.append((k, v))
        s = heads(q) @ heads(k).transpose(0, 2, 1) / 32 ** 0.5
        s = np.where(np.tri(len(ids), len(k), old) == 1, s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        mix = s / s.sum(-1, keepdims=True) @ heads(v)
        mix = mix.transpose(1, 0, 2).reshape(len(ids), -1)
        x = x + layer(mix, name + "attn.c_proj")
        up = np.maximum(0, layer(norm(x, name + "ln_2"), name + "mlp.c_fc"))
        x = x + layer(up, name + "mlp.c_proj")
    return norm(x[-1], "ln_f") @ w["wte.weight"].T

def write(start, n, keep_notes):
    ids, notes, count = tok.encode(start).ids, [], 0
    new = ids
    for _ in range(n):
        if not keep_notes:
            new, notes = ids, []
        scores = read(new, notes)
        count += len(new)
        new = [int(scores.argmax())]
        ids = ids + new
    return tok.decode(ids), count

start = "alice was beginning to get very tired of"
slow, a = write(start, 70, keep_notes=False)
fast, b = write(start, 70, keep_notes=True)
print(fast)
print("the same text:", slow == fast)
print(f"without notes {a:,} tokens were read, with notes {b}")
```

```output
alice was beginning to get very tired of the house, and she was going to see the house door.'you are old,' said alice, 'and i am going to play with you, and i will be so good as to play with you.''you are old,' said the caterpillar.'you are old,' said the
the same text: True
without notes 3,115 tokens were read, with notes 79
```

::: lines
w = {k.removeprefix("transformer."): … .items()} | The weights of the story writer, in the format of the library
old = len(notes[0][0]) if notes else 0 | How many tokens have already been read. The new ones get the places after them
k = np.vstack([notes[b][0], k]) … notes[b] = (k, v) | Put the new keys and values below the old ones, and keep them
s = np.where(np.tri(len(ids), len(k), old) == 1, s, -np.inf) | The mask: each new token sees all old ones, itself, and the new ones before it
if not keep_notes: | Without notes, everything is read again from the beginning
:::

It is the same text, token for token. The notes are not an approximation. They only save work that was already done.

## The same thing with a library

The library keeps these notes on its own. Let us open the box and see what is in it. Then we calculate what real models need.

```python How large are the notes?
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

x = tok("once upon a time there was a little girl", return_tensors="pt")
with torch.no_grad():
    notes = model(**x, use_cache=True).cache
print("keys of layer 1:", tuple(notes.layers[0].keys.shape))
total = sum(n.keys.numel() + n.values.numel() for n in notes.layers)
print("numbers per token:", total // x["input_ids"].shape[1])

models = [("our story writer", 4, 4, 32, 96),
          ("Llama 2 7B (2023)", 32, 32, 128, 4096),
          ("SmolLM3 3B (2025)", 36, 4, 128, 131072),
          ("Prelude 9B (2026)", 36, 8, 128, 262144)]
print(f"\n{'':18} {'KiB/token':>9} {'window':>8} {'GiB if full':>11}")
for name, layers, heads, size, window in models:
    token = 2 * layers * heads * size * 2
    full = token * window / 2 ** 30
    print(f"{name:18} {token / 1024:9.0f} {window:8,} {full:11.1f}")
```

```output
keys of layer 1: (1, 4, 10, 32)
numbers per token: 1024

                   KiB/token   window GiB if full
our story writer           2       96         0.0
Llama 2 7B (2023)        512    4,096         2.0
SmolLM3 3B (2025)         72  131,072         9.0
Prelude 9B (2026)        144  262,144        36.0
```

::: lines
notes = model(**x, use_cache=True).cache | The keys and values of every layer. In versions of the library before 5.27 this field is called `past_key_values`
notes.layers[0].keys.shape | One text, 4 heads, 10 tokens, 32 numbers each
token = 2 * layers * heads * size * 2 | The formula from above, with 2 bytes per number
:::

Compare Llama 2 with SmolLM3. The newer model has *more* layers, but only 4 heads with keys and values instead of 32. Several heads share one set of notes. This single idea makes the notes seven times smaller, and long windows possible.

**When the text does not fit.** There are four ways out:

1. Cut off the oldest part. Simple, and the beginning is lost.
2. Let the model write a short summary of the old part and continue with that.
3. Search first, and put only the matching passages into the window. That is [retrieval](#/learn/retrieval-augmented-generation).
4. Write important things down outside, in a file or a table, and look them up when needed.

## Common mistakes

::: mistake “The window has a million tokens, so I put everything in”
Models find a fact worse if it is surrounded by thousands of others, above all in the middle. This is measured again and again, also with new models, and has got the name *context rot*. Put in what is needed, and nothing else. It is also cheaper and faster.
:::

- **Thinking that the model learns from your chats.** Its numbers do not change while you talk. If an app “remembers” you, it has written something down and puts it into the window.
- **Forgetting the answer.** Prompt and answer share the window. Always leave room.
- **Putting something that changes at the very beginning.** Notes can only be used again up to the first token that is different. A clock time in the first line makes all of them worthless. Fixed things belong at the front, changing things at the end.

## Try it yourself

```exercise
{"id":"room","level":1,"q":"A model has a window of 8,192 tokens. You send a text of 6,000 words. In English, 75 words are about 100 tokens. How many tokens are left for the answer?","answer":192,"tolerance":1,"slips":[{"value":2192,"say":"You counted words as tokens. 6,000 words are more than 6,000 tokens."},{"value":3692,"say":"You multiplied by 0.75. A text has more tokens than words."}],"hints":["$6{,}000 / 75 = 80$ portions of 100 tokens."],"solution":["The text has $80 \\times 100 = 8{,}000$ tokens. $8{,}192 - 8{,}000 = 192$ are left, not even half a page."]}
```

```exercise
{"id":"notes","level":2,"q":"A model has 28 layers. In each, 2 heads keep keys and values with 128 numbers, at 2 bytes per number. How many GiB do the notes need for 32,768 tokens? (1 GiB is $2^{30}$ bytes.)","answer":0.875,"tolerance":0.006,"slips":[{"value":0.4375,"say":"Keys *and* values are kept. That is a factor of 2."},{"value":0.94,"say":"You divided by $10^9$. One GiB is $2^{30} = 1.074 \\cdot 10^9$ bytes."}],"hints":["Bytes per token: $2 \\cdot 28 \\cdot 2 \\cdot 128 \\cdot 2$","That is 28,672 bytes."],"solution":["$28{,}672 \\times 32{,}768 = 939{,}524{,}096$ bytes.","Divided by $2^{30} = 1{,}073{,}741{,}824$, that is $0.875$ GiB."]}
```

```exercise
{"id":"rounds","level":3,"q":"In a chat, each question has 100 tokens and each answer 300. The program always sends the whole conversation. How many tokens does the model read in 20 rounds, all together?","answer":78000,"tolerance":1,"slips":[{"value":8000,"say":"That is the length of the finished conversation. But it is read again in each round."},{"value":84000,"say":"Close. In round $k$, the conversation so far has $k-1$ rounds, not $k$."},{"value":2000,"say":"Those are only your questions."}],"hints":["In round $k$, the model reads $400(k-1)$ old tokens and 100 new ones.","$0 + 1 + \\dots + 19 = 190$"],"solution":["$400 \\times 190 + 20 \\times 100 = 76{,}000 + 2{,}000 = 78{,}000$"]}
```

**A larger challenge.** Let the story writer run beyond its window of 96 tokens. What does `read` say at place 97? Build a version that throws away the oldest 32 tokens when the window is full. Can it go on using its notes, or do they have to be calculated again? Why?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You tell a chatbot your name in the morning, and in the evening it still knows it, in the same chat. Why?","options":[
  {"t":"It has learned your name","why":"No number in the model has changed."},
  {"t":"Your name is in the text that is sent again with each message","ok":true,"why":"Delete the chat, and the name is gone, unless the app has noted it somewhere."},
  {"t":"It keeps an open connection to you","why":"Between two messages, the model serves thousands of other people."}]},
 {"id":"q2","q":"What does the cache of keys and values change about the answer of a model?","options":[
  {"t":"Nothing. It only saves repeated work","ok":true,"why":"Old keys and values never change, because no token looks forward."},
  {"t":"It becomes a little less accurate","why":"No, the calculation is the same. Our two texts were identical."},
  {"t":"It becomes shorter","why":"The length has nothing to do with it. Only time and memory change."}]},
 {"id":"q3","q":"Three examples in the prompt, and the model suddenly solves a new task. What has happened?","options":[
  {"t":"The examples have trained it a little","why":"Training changes the numbers of a model. Here they stay as they are."},
  {"t":"The examples unlocked a hidden program for this task","why":"There is no list of programs. The model continues a pattern that it can see."},
  {"t":"It continues a pattern in the text that it is reading","ok":true,"why":"That is in-context learning. When the text is gone, the skill is gone."}]}
]
```

## Summary

- A model sees only what is in its window: instructions, documents, conversation, and its own answer. Nothing else exists for it.
- Examples in the window can teach a task without any training.
- Keys and values are kept, so that every token is read only once. This cache can need more memory than the model.
- Longer is not better. Cost, time and mistakes grow with every token that is not needed.

## Further reading

- Brown and others, [Language models are few-shot learners](https://arxiv.org/abs/2005.14165) (2020), the GPT-3 paper that made in-context learning famous
- Liu and others, [Lost in the middle](https://arxiv.org/abs/2307.03172) (2023)
- Chroma, [Context rot](https://research.trychroma.com/context-rot) (2025), with 18 models tested
- Ainslie and others, [GQA](https://arxiv.org/abs/2305.13245) (2023): why several heads can share their keys and values
