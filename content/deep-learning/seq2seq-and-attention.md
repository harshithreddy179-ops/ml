## What are we learning?

How a network turns one sequence into another, such as a sentence into its translation, and why it helps to look back at the original while writing.

After this lesson you can:

- describe an encoder and a decoder,
- explain why one summary is not enough for a long sentence,
- calculate [[attention]] by hand, as a soft kind of looking up,
- read a picture that shows where a network was looking.

## Why does it matter?

Translation, spoken words to text, a long report to three sentences: in all of these, a sequence goes in and another one comes out, and the two have different lengths. In 2014 the solution to this contained a small addition called **attention**. Three years later, researchers found out that the addition alone is enough and threw the rest away. The result was the [transformer](#/learn/transformer-block), and with it all the language models of today.

## The idea in plain words

**Two networks, one after the other.** The **encoder** reads the input and makes notes. The **decoder** writes the output, one word at a time. After each word it gets its own word back as input, because the next word depends on it.

In the first version, the decoder received only the *last* notes of the encoder: one list of numbers for the whole sentence. This works for five words. For fifty it is hopeless. Imagine someone reads a page to you once, and then you have to translate it from memory.

**With attention, the text stays on the table.** The encoder keeps its notes for *every* word. Before the decoder writes a word, it asks a question, and compares it with all the notes. Notes that fit get a high weight, the others a low one. Then it takes the **weighted average** of the notes. And for the next word it asks again, a new question with new weights.

::: analogy The finger on the page
Good translators do not learn the sentence by heart. The original lies on the table. While they write with one hand, a finger of the other moves over the text and rests on the word they are working on. Attention is this finger. It can even rest on two places at the same time, a little here and a little more there.
:::

## See it happen

A small network translates dates into one common form. You see at each step where it looks. Type in a date of your own.

@lab dates

1. Which characters does it look at while it writes the year?
2. Write the month as a number and then as a word. Does the finger go to another place?
3. Try something it has never seen, such as “the day after 3 May 1999”. What does it do?

## The mathematics

Let $h_1, \ldots, h_n$ be the notes of the encoder and $q$ the question of the decoder. Attention has three steps. First compare:

$$
e_i = q \cdot h_i
$$

Then turn the scores into shares that add up to 1, with the [softmax](#/learn/logistic-regression):

$$
\alpha_i = \frac{\exp(e_i)}{\sum_j \exp(e_j)}
$$

And finally mix the notes:

$$
c = \sum_i \alpha_i\,h_i
$$

::: symbols
$h_i$ | h i | the notes for word number $i$ of the input
$q$ | q | the question: calculated from the state of the decoder
$e_i$ | e i | the score. High if question and notes point in the same direction
$\alpha_i$ | alpha i | the attention weight: which share of the attention goes to word $i$
$c$ | c, for context | the mixture that the decoder receives
:::

All three steps have a smooth slope. So the network can learn by [backpropagation](#/learn/backpropagation) where to look. Nobody has to show it.

::: check The scores are all equal. What does the decoder receive?
The plain average of all notes: every word gets the same share. The attention is not focused on anything.
:::

## A worked example

Three words with the notes 10, 20 and 30 (one number each, to keep it short). The scores are 2, 1 and 0.

- $e^2 = 7.39$, $e^1 = 2.72$ and $e^0 = 1$. Together 11.11.
- Weights: $7.39/11.11 = 0.67$, then $0.24$ and $0.09$. They add up to 1.
- Mixture: $0.67\cdot10 + 0.24\cdot20 + 0.09\cdot30 = 14.2$.

The result lies near the first note, because it had the highest score.

## Build it from scratch

Attention is a **soft look-up**. We test this with the [real word vectors](#/learn/word-embeddings): the notes are the words of a sentence, and our question is another word.

```python Asking a sentence
import json
from urllib.request import urlopen

import numpy as np

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/vectors"
words = json.load(urlopen(URL + ".json"))["words"].split()
table = np.frombuffer(urlopen(URL + ".bin").read(), dtype=np.int8)
table = table.reshape(len(words), -1) / 127.0
table /= np.linalg.norm(table, axis=1, keepdims=True)
place = {w: i for i, w in enumerate(words)}

def attention(question, notes):
    scores = 10 * notes @ question
    weights = np.exp(scores) / np.exp(scores).sum()
    return weights, weights @ notes

sentence = ["sister", "ate", "apple", "train", "Paris"]
notes = table[[place[w] for w in sentence]]
print("question " + "".join(f"{w:>8}" for w in sentence))
for word in ["fruit", "bus", "brother", "city"]:
    weights, mixture = attention(table[place[word]], notes)
    print(f"{word:8} " + "".join(f"{w:8.0%}" for w in weights))
```

```output
question   sister     ate   apple   train   Paris
fruit          0%      8%     92%      0%      0%
bus            0%      0%      0%     99%      1%
brother       99%      0%      0%      0%      0%
city           2%      1%      1%     69%     28%
```

::: lines
words = … place = | The 3,200 words and their vectors
scores = 10 * notes @ question | Compare the question with every note. The factor 10 makes the differences clearer
weights = np.exp(scores) | The softmax: shares that add up to 100%
return weights, weights @ notes | The weights, and the mixture of the notes
for word in | Four questions to the same sentence
:::

“Fruit” finds the apple, “bus” finds the train, and “brother” finds the sister. Nobody wrote a rule. “City”, however, looks more at the train than at Paris. The vectors only know which words appear together. In a real network the questions are *learned*, so that they fit the task.

## The same thing with a library

Now the proof that looking back helps. The task: say a row of letters backwards. The same network once gets only the summary, and once it may look back at the notes.

```python With and without attention
import torch
from torch import nn

LETTERS = 20

class Translator(nn.Module):
    def __init__(self, attention, size=64):
        super().__init__()
        self.attention = attention
        self.letters = nn.Embedding(LETTERS + 1, 32)
        self.encoder = nn.GRU(32, size, batch_first=True, bidirectional=True)
        self.begin = nn.Linear(2 * size, size)
        self.question = nn.Linear(size, 2 * size)
        self.decoder = nn.GRUCell(32 + 2 * size, size)
        self.answer = nn.Linear(3 * size, LETTERS)

    def forward(self, x, y):
        notes, last = self.encoder(self.letters(x))
        summary = torch.cat([last[0], last[1]], dim=1)
        state = self.begin(summary).tanh()
        said = torch.full((len(x),), LETTERS)
        guesses = []
        for t in range(y.shape[1]):
            context = summary
            if self.attention:
                scores = (notes @ self.question(state)[:, :, None])[:, :, 0]
                context = (scores.softmax(dim=1)[:, None] @ notes)[:, 0]
            state = self.decoder(torch.cat([self.letters(said), context], 1), state)
            guesses.append(self.answer(torch.cat([state, context], 1)))
            said = y[:, t] if self.training else guesses[-1].argmax(dim=1)
        return torch.stack(guesses, dim=1)

def examples(count, length):
    x = torch.randint(LETTERS, (count, length))
    return x, x.flip(1)

print("letters right      length 4   8  12  16")
for attention in [False, True]:
    torch.manual_seed(0)
    model = Translator(attention)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for step in range(800):
        x, y = examples(64, int(torch.randint(4, 17, (1,))))
        guesses = model(x, y)
        loss = nn.functional.cross_entropy(guesses.flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    right = []
    for length in [4, 8, 12, 16]:
        x, y = examples(500, length)
        with torch.no_grad():
            right.append((model(x, y).argmax(dim=2) == y).float().mean().item())
    print("with attention    " if attention else "only one summary  ", *(f"{r:4.0%}" for r in right))
```

```output
letters right      length 4   8  12  16
only one summary   100%  80%  48%  33%
with attention     100%  99%  97%  93%
```

::: lines
self.encoder = nn.GRU | Reads the letters in both directions, so that every note knows what comes before and after
summary = … state = | The last notes of both directions: everything the decoder gets without attention
context = summary … if self.attention: | The only difference between the two networks
scores = … context = (scores.softmax | Attention: compare, make shares, mix. Exactly the three steps from above
said = y[:, t] if self.training | During training it gets the *correct* previous letter, even if its own was wrong. This is called teacher forcing. In the test it only gets its own
def examples | Random letters, and the same letters backwards
:::

At four letters both are nearly perfect. The longer the row, the more the one summary fails: it is simply too small for sixteen letters. With attention the length hardly matters.

## What attention also gives us

- **A look inside.** The weights show where the network looked. You saw it in the laboratory. But be careful: they show where it *looked*, not always *why* it decided as it did.
- **Short ways for the blame.** From each output there is a direct line to each input. Nothing has to travel through fifty steps, and so the [vanishing gradient](#/learn/recurrent-networks) loses its power.
- **A price.** Each output word is compared with each input word. Twice the length on both sides means four times the work.

## Common mistakes

::: mistake Teacher forcing in the test
If you feed the correct previous word during the test as well, you measure something much too easy. The results look wonderful and collapse in real use, where nobody knows the correct word.
:::

- **Taking the most likely word at each step and believing this gives the best sentence.** A slightly worse beginning can lead to a much better end. *Beam search* therefore follows several beginnings at the same time.
- **Paying attention to filler.** Short sentences in a batch are filled up with empty places. Set their scores to minus infinity before the softmax, or the network looks at nothing.
- **Applying the softmax over the wrong axis.** The shares have to add up to 1 over the *input words*, not over the batch.

## Try it yourself

```exercise
{"id":"share","level":1,"q":"Two words have the scores 0 and 1.0986. What share of the attention does the second word get, in percent? (Hint: the exponential of 1.0986 is 3.)","answer":75,"tolerance":0.2,"slips":[{"value":100,"say":"The first word gets something as well: $e^0 = 1$."},{"value":25,"say":"That is the share of the first word."}],"hints":["$e^0 = 1$ and $e^{1.0986} = 3$","$3/(1+3)$"],"solution":["$3/(1+3) = 0.75$, so 75%."]}
```

```exercise
{"id":"mix","level":2,"q":"The attention weights are 0.7, 0.2 and 0.1. The notes are 5, 10 and 40. What does the decoder receive?","answer":9.5,"tolerance":0.01,"slips":[{"value":18.3,"say":"That is the plain average. Use the weights."},{"value":55,"say":"That is the sum without weights."}],"hints":["$0.7\\cdot5 + 0.2\\cdot10 + 0.1\\cdot40$"],"solution":["$3.5 + 2 + 4 = 9.5$. Even with a weight of only 0.1, the large 40 has a clear influence."]}
```

```exercise
{"id":"work","level":3,"q":"A text of 600 words is translated into 500 words. How many scores have to be calculated altogether, if the decoder looks at all input words before each output word?","answer":300000,"tolerance":1,"slips":[{"value":1100,"say":"Each output word looks at *all* input words: multiply."}],"hints":["500 times, 600 scores each time."],"solution":["$500\\cdot600 = 300\\,000$ scores. A plain encoder and decoder needs only 1,100 steps for the same text. Attention is accurate, but not free."]}
```

**A larger challenge.** Change the task in the last program: instead of saying the letters backwards, sort them. Does the network with attention still win? Print the weights for one example and compare: where does it look when it has to *sort*?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What was the problem of the first encoder and decoder networks?","options":[
  {"t":"They could only translate sentences of the same length","why":"Different lengths were possible from the beginning."},
  {"t":"The whole input had to fit into one list of numbers of fixed size","ok":true,"why":"Fine for short sentences, hopeless for long ones."},
  {"t":"They read the input too slowly","why":"With attention it is even more work, not less."}]},
 {"id":"q2","q":"The attention weights for one output word are 0.02, 0.95 and 0.03. What does this mean?","options":[
  {"t":"The network is 95% sure that its word is correct","why":"The weights say where it looks. They say nothing about how sure it is."},
  {"t":"The second word is the most important one of the whole text","why":"Only for this one output word. For the next one the weights are new."},
  {"t":"While writing this word it looked almost only at the second input word","ok":true,"why":"The mixture then consists almost entirely of the notes for this word."}]},
 {"id":"q3","q":"Why can the network learn by itself where to look?","options":[
  {"t":"Looking is a weighted average, and every step of it has a slope","ok":true,"why":"If a little more weight on a word had helped, the gradient says so."},
  {"t":"Because the training data contains the correct weights","why":"It contains only inputs and outputs."},
  {"t":"Because it tries all places and keeps the best one","why":"It never tries places one by one. It always looks at all of them, with different weights."}]}
]
```

## Summary

- Encoder: read and make notes. Decoder: write word by word.
- One summary is too small for long inputs.
- Attention: compare, make shares, mix. New for each output word.
- It costs input length times output length.

## Further reading

- Sutskever, Vinyals and Le, [Sequence to sequence learning with neural networks](https://arxiv.org/abs/1409.3215) (2014)
- Bahdanau, Cho and Bengio, [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473) (2014), the paper that introduced attention
- Olah and Carter, [Attention and augmented recurrent neural networks](https://distill.pub/2016/augmented-rnns/) (2016), with interactive pictures
- [PyTorch: Translation with a sequence to sequence network and attention](https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html)
