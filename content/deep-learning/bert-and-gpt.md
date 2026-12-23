## What are we learning?

How the same transformer becomes either a reader or a writer, only by what it may see and what it has to guess.

After this lesson you can:

- explain the difference between [[bert|BERT]] and [[gpt|GPT]] in two sentences,
- read a complete GPT, written in twenty lines of NumPy, and let it tell stories,
- control its writing with [[temperature]] and top-p,
- choose the right kind of model for a task.

## Why does it matter?

In 2018, two teams had the same idea at almost the same time: let a [transformer](#/learn/transformer-block) read enormous amounts of text *before* it gets its real task. OpenAI trained a writer, GPT. Google trained a reader, BERT. BERT changed search engines and still sorts, finds and compares texts everywhere. From GPT came the models with which you can talk today.

## The idea in plain words

Labels made by hand are expensive. But text contains its own exercises. You only have to **cover something up** and let the model guess. The answer is there for free. This is called [[self-supervised|self-supervised learning]].

**The writer (GPT)** always covers up the *next* word:

“Once upon a time there was a …”

It may only look back. Whoever can guess the next word can also write: guess a word, add it, guess the next one. This is all that happens when a chatbot answers you.

**The reader (BERT)** covers up words in the *middle*:

“The girl opened the … and went into the house.”

It may look in both directions. So it understands every word from its complete surroundings. But it cannot write a text, because it never learned to continue without knowing the end.

To guess well, both have to learn an astonishing amount: grammar, facts, how a sentence usually ends. After this [[pretraining|pretraining]] you take the finished model and train it a little more for your own task, or you simply ask it. That is [transfer learning](#/learn/transfer-learning), this time for language.

::: analogy Two students and one book
Both learn a language with the same book. The first covers the page below the current line and always guesses how it goes on. Soon this student can tell stories. The second covers single words and guesses them from the rest of the page. This student becomes an excellent reader and proofreader, but freezes in front of an empty sheet.
:::

## See it happen

Two transformers of the same size have read the same four children’s books: one as a writer, one as a reader. They run in your browser.

@lab stories {"tab":"write"}

1. Let it write with temperature 0.8. Then with 0.2, and then with 1.5. What changes?
2. Press single pieces yourself and lead the story where you want it to go.
3. Open **Fill the gap** and compare the reader and the writer. When does the end of the sentence matter?

## The mathematics

Both turn their last vector into a score for every piece $k$ of the dictionary, and then into probabilities:

$$
P(k) = \frac{\exp(s_k / T)}{\sum_j \exp(s_j / T)}
$$

::: symbols
$s_k$ | s k | the score of piece $k$
$T$ | the temperature | 1 leaves the probabilities as they are. Below 1 the favourites become stronger, above 1 the chances become more equal
:::

What they are punished for is the same as in [classification](#/learn/logistic-regression): the logarithm of the probability they gave to the correct piece.

$$
\text{loss} = -\frac{1}{n}\sum_{t} \log P(\text{the piece that really stood there})
$$

**Top-p.** Even with a sensible temperature, thousands of absurd pieces keep a tiny chance each. Together they add up. So we sort the pieces by probability, keep only the first ones until they add up to, say, 90%, and draw among them.

**Perplexity.** People like to report $\exp(\text{loss})$. Our story writer has a perplexity of 34 on pages it has never seen: on average it is as unsure as if it had to choose among 34 equally likely pieces, out of 1,536.

::: check You set the temperature almost to zero. What does the model write?
Always its first choice. The text becomes the same every time, and often it goes round in circles: “and the king said, and the king said, …”.
:::

## A worked example

Three pieces have the scores 2, 1 and 0.

| Temperature | Piece 1 | Piece 2 | Piece 3 |
|---|---|---|---|
| 1 | 67% | 24% | 9% |
| 0.5 | 87% | 12% | 2% |
| 2 | 51% | 31% | 19% |

At $T = 0.5$ the scores are doubled: $e^4 = 54.6$, $e^2 = 7.4$ and $e^0 = 1$. The first piece gets $54.6/63.0 = 87\%$. The order never changes. Only the courage does.

## Build it from scratch

This is the complete story writer from the laboratory, with its real weights: a GPT in NumPy. If you have come this far, there is nothing in it that you do not know.

```python A GPT in twenty lines
import json
import re
from urllib.request import urlopen

import numpy as np

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/stories"
book = json.load(urlopen(URL + ".json"))
pieces = book["tokens"]
number = {p: i for i, p in enumerate(pieces)}
order = {pair: i for i, pair in enumerate(book["merges"])}

def load(name):
    raw, at, weights = urlopen(f"{URL}-{name}.bin").read(), 0, {}
    for key, shape in book["layout"]:
        rows, size = (shape[0] if len(shape) == 2 else 1), int(np.prod(shape))
        scale = np.frombuffer(raw, "<f4", rows, at)[:, None]
        whole = np.frombuffer(raw, "i1", size, at + 4 * rows).reshape(rows, -1)
        weights[key] = (whole * scale).reshape(shape)
        at += 4 * rows + size
        at += -at % 4
    return weights

def encode(text):
    ids = []
    for word in re.findall(r" ?[a-z0-9']+| ?[^a-z0-9' ]| ", text):
        parts = list(word)
        while len(parts) > 1:
            pairs = [order.get(a + "\t" + b, 9999) for a, b in zip(parts, parts[1:])]
            i = int(np.argmin(pairs))
            if pairs[i] == 9999:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        ids += [number[p] for p in parts]
    return ids

def layer(x, w, name):
    return x @ w[name + ".weight"].T + w[name + ".bias"]

def norm(x, w, name):
    x = x - x.mean(axis=-1, keepdims=True)
    x = x / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + 1e-5)
    return x * w[name + ".weight"] + w[name + ".bias"]

def transformer(ids, w, look_ahead=False):
    n = len(ids)
    x = w["words.weight"][ids] + w["places.weight"][:n]
    for b in ["blocks.0.", "blocks.1.", "blocks.2.", "blocks.3."]:
        qkv = layer(norm(x, w, b + "norm1"), w, b + "qkv")
        q, k, v = qkv.reshape(n, 3, 4, 32).transpose(1, 2, 0, 3)
        s = q @ k.transpose(0, 2, 1) / 32 ** 0.5
        if not look_ahead:
            s = np.where(np.tri(n) == 1, s, -np.inf)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        mixed = s / s.sum(axis=-1, keepdims=True) @ v
        x = x + layer(mixed.transpose(1, 0, 2).reshape(n, -1), w, b + "join")
        hidden = np.maximum(0, layer(norm(x, w, b + "norm2"), w, b + "up"))
        x = x + layer(hidden, w, b + "down")
    return norm(x, w, "norm") @ w["words.weight"].T

def write(text, count, temperature, top_p=0.9):
    ids = encode(text)
    for _ in range(count):
        s = transformer(ids[-96:], writer)[-1] / temperature
        chance = np.exp(s - s.max())
        chance /= chance.sum()
        best = np.argsort(-chance)
        best = best[:np.searchsorted(chance[best].cumsum(), top_p) + 1]
        ids.append(rng.choice(best, p=chance[best] / chance[best].sum()))
    return "".join(pieces[i] for i in ids)

writer, rng = load("next"), np.random.default_rng(1)
print("weights:", sum(w.size for w in writer.values()))
for temperature in [0.2, 0.7, 1.5]:
    print(f"\ntemperature {temperature}:")
    text = write("¶once upon a time there was a little", 45, temperature)
    for line in re.findall(r".{1,58}(?: |$)", text.replace("¶", " ").strip()):
        print("  " + line.strip())
```

```output
weights: 1002240

temperature 0.2:
  once upon a time there was a little boy, who was a little
  boy, and who had been a great deal of money to be a little
  girl, who was a little girl who lived in the village. the
  old harper was a very good deal frightened

temperature 0.7:
  once upon a time there was a little, and margery was
  perfectly happy that it was well perfectly well. the king
  had come to see them again, and margery was not awaker; he
  was too small for them to be a little

temperature 1.5:
  once upon a time there was a little brother rabbit
  noticed. one nightce yaway there before, however, smiling
  countenance wounded asleep when it would mortified it was
  invitation and tried upon bur
```

::: lines
def load(name) … return weights | The weights are stored as whole numbers from −127 to 127, with one scale for each row. Here they become normal numbers again
def encode(text) … return ids | Cut the text into pieces: start with single letters and join the pairs that were most frequent in the training text, in the learned order
def layer … def norm | A linear layer and a layer normalization
x = w["words.weight"][ids] | Vectors of the pieces plus their places
q, k, v = | Queries, keys and values for 4 heads with 32 numbers each
if not look_ahead: | The mask. **This line is the difference between GPT and BERT**
mixed = … x = x + layer(mixed | Attention, added to the old value
hidden = … x = x + layer(hidden | Thinking, added as well
return norm(x, w, "norm") @ | A score for each of the pieces, with the same table that turned pieces into vectors
s = transformer(ids[-96:], writer)[-1] | Read the last 96 pieces, and take the scores after the last one
best = np.argsort(-chance) … top_p) + 1] | Top-p: only the favourites that together make up 90%
:::

A million weights and four books: that is enough for the *sound* of a fairy tale, not for its sense. With a low temperature it plays safe and repeats itself, with a high one it becomes wild. GPT-2 had 124 times as many weights and 40 gigabytes of text, and today’s models are thousands of times larger again.

## The same thing with a library

Most people use the library `transformers` for ready models. We ask it for the two classics, only as skeletons without weights, so that nothing has to be downloaded. Then we test with two tiny models who may look where.

```python BERT and GPT-2 next to each other
import torch
from transformers import BertConfig, BertForMaskedLM, GPT2Config, GPT2LMHeadModel

with torch.device("meta"):
    bert = BertForMaskedLM(BertConfig())
    gpt = GPT2LMHeadModel(GPT2Config())
print("             blocks  vector  pieces      weights")
for name, model in [("BERT base", bert), ("GPT-2 small", gpt)]:
    c = model.config
    size = sum(w.numel() for w in model.parameters())
    print(f"{name:12} {c.num_hidden_layers:6} {c.hidden_size:7} {c.vocab_size:7} {size:12,}")

torch.manual_seed(0)
reader = BertForMaskedLM(BertConfig(
    vocab_size=100, num_hidden_layers=2, hidden_size=32,
    num_attention_heads=4, intermediate_size=128)).eval()
writer = GPT2LMHeadModel(GPT2Config(
    vocab_size=100, n_layer=2, n_embd=32, n_head=4,
    bos_token_id=0, eos_token_id=0)).eval()
x = torch.randint(100, (1, 6))
changed = x.clone()
changed[0, 3] = (x[0, 3] + 1) % 100
print("We change piece 4. Who notices?")
for name, model in [("reader", reader), ("writer", writer)]:
    with torch.no_grad():
        move = model(x).logits - model(changed).logits
    print(" ", name, [i + 1 for i in range(6) if move[0, i].abs().max() > 1e-6])
```

```output
             blocks  vector  pieces      weights
BERT base        12     768   30522  109,514,298
GPT-2 small      12     768   50257  124,439,808
We change piece 4. Who notices?
  reader [1, 2, 3, 4, 5, 6]
  writer [4, 5, 6]
```

::: lines
with torch.device("meta"): | Only shapes, no numbers and no download
c = model.config | The settings of a model: blocks, vector size, number of pieces
reader = BertForMaskedLM | A tiny BERT with random weights. It guesses covered pieces
writer = GPT2LMHeadModel | A tiny GPT-2. LM head means: a score for the next piece
changed[0, 3] = | Another piece at place 4
move = | Which places have different scores now?
:::

The reader notices a change everywhere, also *before* it. The writer notices it only from there on. With the real weights, `from_pretrained("gpt2")` in place of the skeleton is all you need. That download has about half a gigabyte.

## Which one for what?

| Task | Kind | Why |
|---|---|---|
| Sort texts, find names, judge reviews | reader | sees both sides, is small and fast |
| Search by meaning | reader | gives a good vector for a whole text |
| Write, answer, summarize, program | writer | can continue |
| Translate | writer, or encoder and decoder | both work well |

Large writers can now do many tasks of the readers as well, simply because you ask them. But a small reader costs a fraction, runs on your own computer and is often just as good at *one* fixed task.

## Common mistakes

::: mistake Taking fluent text for true text
A writer learns what usually comes next, not what is true. It sounds equally sure in both cases. For facts you need sources, and [LLM engineering](#/courses/m19) shows how to connect the two.
:::

- **Letting BERT write.** It can fill gaps, but it was never trained to continue.
- **Comparing the perplexity of two models with different pieces.** With larger pieces each guess is harder. The numbers cannot be compared.
- **Temperature 0 for creative work, or 1.5 for facts.** Take low values where there is one right answer, and higher ones where you want variety.
- **Reading the training data as “the world”.** Our model believes that all bears are called Buster.

## Try it yourself

```exercise
{"id":"heat","level":1,"q":"Two pieces have the scores 3 and 1. What is the difference between their scores after dividing by a temperature of 0.5?","answer":4,"tolerance":0.001,"slips":[{"value":1,"say":"You multiplied by 0.5. Dividing by 0.5 doubles."},{"value":2,"say":"That is the difference before dividing."}],"hints":["$3/0.5 = 6$ and $1/0.5 = 2$"],"solution":["$6 - 2 = 4$. The favourite was ahead by a factor of $e^2 = 7.4$ before, and is now ahead by $e^4 = 54.6$."]}
```

```exercise
{"id":"topp","level":2,"q":"Five pieces have the chances 40%, 25%, 20%, 10% and 5%. You draw with top-p = 0.8: keep the most likely pieces until they add up to at least 80%. What is the chance of the first piece in the draw, in percent? Give one decimal.","answer":47.1,"tolerance":0.06,"slips":[{"value":40,"say":"The chances that are left have to be stretched so that they add up to 100% again."},{"value":50,"say":"Divide by what the kept pieces really add up to: 85%."}],"hints":["$40 + 25 = 65$ is not enough. With 20 it is 85.","$40/85$"],"solution":["Three pieces stay, together 85%. $40/85 = 47.1\\%$."]}
```

```exercise
{"id":"perplexity","level":3,"q":"A model gives the three pieces that really occurred the probabilities 0.5, 0.25 and 0.125. What is its perplexity, the exponential of the average loss?","answer":4,"tolerance":0.01,"slips":[{"value":1.39,"say":"That is the average loss. Now take the exponential."},{"value":3.43,"say":"You averaged the probabilities. Average the logarithms."}],"hints":["The losses are $\\ln 2$, $\\ln 4$ and $\\ln 8$, so 0.693, 1.386 and 2.079.","Their average is $\\ln 4$."],"solution":["$(\\ln2 + \\ln4 + \\ln8)/3 = \\ln 4$, and $e^{\\ln 4} = 4$. The model was as unsure as with four equally likely pieces."]}
```

**A larger challenge.** Load the reader with `load("gap")` and fill a gap: put the number `len(pieces)` in place of the covered piece, call `transformer(ids, w, look_ahead=True)` and read the scores **one place before** the gap (our reader was trained like this). Then build your own story writer from start to end in the project [A mini-transformer that tells stories](#/projects/mini-transformer).

## Check your understanding

```quiz
[
 {"id":"q1","q":"What is the central difference between BERT and GPT?","options":[
  {"t":"GPT uses attention and BERT does not","why":"Both consist of the same transformer blocks."},
  {"t":"BERT sees both sides and fills gaps, GPT sees only the past and continues","ok":true,"why":"One mask and one kind of exercise make the difference."},
  {"t":"BERT needs labelled data and GPT does not","why":"Both learn from plain text during pretraining."}]},
 {"id":"q2","q":"A chatbot gives a slightly different answer to the same question each time. Why?","options":[
  {"t":"It learns something new from every question","why":"Its weights do not change while it answers."},
  {"t":"It forgets the question","why":"The question is part of the text it reads."},
  {"t":"The next piece is drawn by chance from the probabilities","ok":true,"why":"With a temperature near zero, the answers would be almost the same."}]},
 {"id":"q3","q":"You want to sort 10 million support messages into 20 topics each night, on a normal computer. What fits best?","options":[
  {"t":"A small reader, fine-tuned with a few thousand examples","ok":true,"why":"Fast, cheap, private, and very good at one fixed task."},
  {"t":"The largest writer available","why":"It would work, but it would be slow and expensive for a simple, fixed task."},
  {"t":"A model with a very high temperature","why":"This makes the answers more random, not better."}]}
]
```

## Summary

- Cover something up and guess: text is its own teacher.
- Reader (BERT): both directions, understands. Writer (GPT): only backwards, continues.
- Writing is guessing the next piece, again and again.
- Temperature and top-p decide how brave the writer is. They never make it more truthful.

## Further reading

- Devlin and others, [BERT](https://arxiv.org/abs/1810.04805) (2018)
- Radford and others, [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019), the GPT-2 paper
- Holtzman and others, [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751) (2019), where top-p comes from
- [Hugging Face: the transformers library](https://huggingface.co/docs/transformers/index)
