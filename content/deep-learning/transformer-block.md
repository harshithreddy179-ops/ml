## What are we learning?

How the parts of the last lessons are put together into a transformer, the machine inside almost every modern language model.

After this lesson you can:

- draw a transformer block and explain each of its parts,
- count the weights of a model, up to GPT-2 and GPT-3,
- say what happens when a part is missing,
- tell encoders, decoders and combinations of both apart.

## Why does it matter?

GPT, Claude, Gemini, Llama, BERT, translation, speech recognition, even the folding of proteins: behind all of them stands the same building block, repeated again and again. Whoever has understood one block has understood the whole tower. The rest is size, data and patience.

## The idea in plain words

A transformer block does two things, one after the other:

1. **Look around.** Every word looks at the others and collects what it needs. This is [attention](#/learn/multi-head-and-positions) with several heads.
2. **Think about it.** Every word then goes *alone* through a small network with one hidden layer, the same for all words. Here it digests what it has just collected.

Around each of the two parts there are two helpers that you know from [deep networks](#/learn/training-deep-networks):

- a **[[skip-connection|skip connection]]**: the part does not replace the word, it only *adds* something to it,
- a **[[layer-norm|normalization]]** before each part, which keeps the numbers in a healthy range.

That is all. The block has the same shape going in and coming out, and so you can stack as many as you like: 2 for a toy, 12 for the smallest GPT-2, 126 for the largest Llama 3.1.

Before the first block, words become vectors, and their places are added. After the last block, one more layer gives a score to every word of the dictionary.

::: analogy The round table
A group works on a report. Each round has two parts. First everybody talks and listens: what do the others know that I need? Then everybody sits alone for five minutes and thinks. Nobody throws away their notes. They only add to them. After twelve such rounds, everybody’s notes contain far more than at the beginning.
:::

## See it happen

This is a real, small transformer with four blocks. It has read four children’s books and guesses the next piece of a story. Switch parts off and watch how surprised it becomes by a page it has never seen.

@lab block

1. Switch off a single “look around”. Which of the four hurts most?
2. Switch off the places only. Which words become harder to guess?
3. You may keep only three parts. Which three are best?

## The mathematics

One block, with the normalization in front of each part, as is common today:

$$
\begin{aligned}
x &\leftarrow x + \text{Attention}\big(\text{Norm}(x)\big)\\
x &\leftarrow x + \text{Think}\big(\text{Norm}(x)\big)
\end{aligned}
$$

$$
\text{Think}(x) = W_2\,\phi(W_1 x + b_1) + b_2
$$

$$
\text{Norm}(x) = \gamma\,\frac{x - \mu}{\sigma} + \beta
$$

::: symbols
$x$ | x | the vector of one word, with $d$ numbers
$\leftarrow x + \ldots$ | becomes x plus | the skip connection: the old value stays, something is added
$W_1,\; W_2$ | W 1 and W 2 | the weights of the thinking part. $W_1$ goes from $d$ to $4d$ numbers, $W_2$ back again
$\phi$ | phi | the bend between them, usually [GELU](#/learn/layers-and-activations) or a relative
$\mu,\; \sigma$ | mu and sigma | average and spread of the $d$ numbers of *this* word
$\gamma,\; \beta$ | gamma and beta | two learned lists with which the network can choose its own scale
:::

The official name of the thinking part is *feed-forward network* or MLP.

**A rule of thumb for the size.** Attention has four tables with $d^2$ weights each. The thinking part has two with $4d^2$. Together:

$$
\text{weights of one block} \approx 12\,d^2
$$

Two thirds of them are in the thinking part, not in the attention that everybody talks about.

::: check Why does the thinking part not simply look at all words at once?
Because the attention already does that. The division of labour is the trick: one part moves information *between* words, the other works on it *within* a word.
:::

## A worked example

The model in the laboratory has vectors with $d = 128$ numbers. One block:

| Part | Calculation | Weights |
|---|---|---|
| Attention | $4\cdot(128\cdot128 + 128)$ | 66,048 |
| Thinking | $(128\cdot512 + 512) + (512\cdot128 + 128)$ | 131,712 |
| Two normalizations | $2\cdot(128+128)$ | 512 |
| **One block** | | **198,272** |

Four blocks have 793,088. The table with its 1,536 kinds of word pieces has $1536\cdot128 = 196\,608$, the 96 places have $96\cdot128 = 12\,288$, and the last normalization 256. In total: **1,002,240** numbers. A language model with a million weights. GPT-3 has 175,000 million.

## Build it from scratch

A complete small transformer. Its task is to sort eight numbers. We train it five times: once complete, and then each time without one part.

```python A transformer, and what each part is good for
import torch
import torch.nn.functional as F
from torch import nn

KINDS, LENGTH, SIZE = 50, 8, 64

class Block(nn.Module):
    def __init__(self, without):
        super().__init__()
        self.without = without
        self.norm1, self.norm2 = nn.LayerNorm(SIZE), nn.LayerNorm(SIZE)
        self.qkv, self.join = nn.Linear(SIZE, 3 * SIZE), nn.Linear(SIZE, SIZE)
        self.think = nn.Sequential(
            nn.Linear(SIZE, 4 * SIZE), nn.GELU(), nn.Linear(4 * SIZE, SIZE))

    def look(self, x):
        q, k, v = [part.unflatten(2, (4, -1)).transpose(1, 2)
                   for part in self.qkv(x).chunk(3, dim=2)]
        mixed = F.scaled_dot_product_attention(q, k, v)
        return self.join(mixed.transpose(1, 2).flatten(2))

    def forward(self, x):
        keep = 0 if self.without == "skip" else 1
        if self.without != "looking":
            x = keep * x + self.look(self.norm1(x))
        if self.without != "thinking":
            x = keep * x + self.think(self.norm2(x))
        return x

class Sorter(nn.Module):
    def __init__(self, without):
        super().__init__()
        self.words, self.places = nn.Embedding(KINDS, SIZE), nn.Embedding(LENGTH, SIZE)
        self.use_places = without != "places"
        self.blocks = nn.Sequential(Block(without), Block(without))
        self.end = nn.Sequential(nn.LayerNorm(SIZE), nn.Linear(SIZE, KINDS))

    def forward(self, x):
        h = self.words(x)
        if self.use_places:
            h = h + self.places(torch.arange(LENGTH))
        return self.end(self.blocks(h))

print("without     rows sorted correctly")
for without in ["nothing", "thinking", "skip", "looking", "places"]:
    torch.manual_seed(0)
    model = Sorter(without)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(400):
        x = torch.randint(KINDS, (128, LENGTH))
        loss = F.cross_entropy(model(x).flatten(0, 1), x.sort(dim=1).values.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x = torch.randint(KINDS, (2000, LENGTH))
    right = (model(x).argmax(dim=2) == x.sort(dim=1).values).all(dim=1).float().mean()
    print(f"{without:10} {right:6.0%}")
```

```output
without     rows sorted correctly
nothing       85%
thinking      58%
skip          70%
looking        0%
places         0%
```

::: lines
self.qkv, self.join = | The four tables of the attention: queries, keys and values in one, and the output
self.think = nn.Sequential( | The thinking part: four times as wide in the middle, and back again
def look | Attention with 4 heads, as in the last lesson
x = keep * x + self.look(self.norm1(x)) | Normalize, look around, add to the old value
x = keep * x + self.think(self.norm2(x)) | Normalize, think, add
self.words, self.places = | Vectors for the 50 numbers and for the 8 places
self.blocks = nn.Sequential(Block(without), Block(without)) | Stacking is this easy, because each block gives back the same shape
loss = F.cross_entropy | At each place it has to name the number that belongs there after sorting
right = | A row counts only if all eight numbers are correct
:::

Without looking around or without places, sorting is impossible: a number then does not know the others, or does not know where it has to go. The skip connection and the thinking part cost less here, because two blocks are few. With twelve blocks, training without skip connections would hardly work at all.

## The same thing with a library

PyTorch has the block ready-made. We use it to build the skeleton of the smallest **GPT-2** and count its weights. The device `meta` creates only the shapes and no numbers, so that it needs no memory. After that we test the mask.

```python The skeleton of GPT-2
import torch
from torch import nn

def count(part):
    return sum(w.numel() for w in part.parameters())

def tower(size, heads, depth):
    block = nn.TransformerEncoderLayer(
        size, heads, dim_feedforward=4 * size, dropout=0.0,
        activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(block, depth, norm=nn.LayerNorm(size),
                                 enable_nested_tensor=False)

with torch.device("meta"):
    words, places = nn.Embedding(50257, 768), nn.Embedding(1024, 768)
    blocks = tower(768, 12, 12)
one = blocks.layers[0]
thinking = count(one.linear1) + count(one.linear2)
print(f"table of words {count(words):12,}")
print(f"places         {count(places):12,}")
print(f"attention      {count(one.self_attn):12,}  in each block")
print(f"thinking       {thinking:12,}  in each block")
print(f"12 blocks      {count(blocks):12,}")
print(f"everything     {count(words) + count(places) + count(blocks):12,}")

torch.manual_seed(0)
small = tower(32, 4, 2).eval()
hide = nn.Transformer.generate_square_subsequent_mask(6)
x = torch.randn(1, 6, 32)
changed = x.clone()
changed[0, 3] = torch.randn(32)
print("We change word 4. Who notices?")
for name, mask in [("sees everything ", None), ("only looks back ", hide)]:
    with torch.no_grad():
        move = small(x, mask=mask) - small(changed, mask=mask)
    print(name, [i + 1 for i in range(6) if move[0, i].abs().max() > 1e-6])
```

```output
table of words   38,597,376
places              786,432
attention         2,362,368  in each block
thinking          4,722,432  in each block
12 blocks        85,056,000
everything      124,439,808
We change word 4. Who notices?
sees everything  [1, 2, 3, 4, 5, 6]
only looks back  [4, 5, 6]
```

::: lines
block = nn.TransformerEncoderLayer | One block. `norm_first=True` puts the normalization in front, as GPT-2 does
return nn.TransformerEncoder(block, depth | The tower. Despite its name it can also be used for a model that writes, if you give it a mask
with torch.device("meta"): | Shapes without numbers: 124 million weights, but no memory
words, places = | 50,257 kinds of word pieces, 1,024 places, vectors with 768 numbers
hide = nn.Transformer.generate_square_subsequent_mask(6) | The staircase from the lesson about self-attention
changed[0, 3] = | Replace the fourth word (counting starts at 0)
move = | Which outputs are different now?
:::

The total, 124,439,808, is exactly the size of the published model. And with the mask, only word 4 and the words after it notice the change. The past does not know the future.

## Encoder, decoder, or both?

| Kind | Who may look where | Good at | Examples |
|---|---|---|---|
| **Encoder** | everybody at everybody | understanding, searching, sorting texts | BERT, RoBERTa |
| **Decoder** | only backwards | writing | GPT, Claude, Llama |
| **Both** | the decoder looks back at itself *and* at everything the encoder has read | turning one sequence into another | the original of 2017, T5, Whisper |

In the third kind each decoder block has an additional part, the **cross-attention**: the queries come from the decoder, keys and values from the encoder. That is exactly the attention from the [lesson about translation](#/learn/seq2seq-and-attention).

## How large are they?

| Model | Blocks | Vector size | Heads | Weights |
|---|---|---|---|---|
| Our story writer | 4 | 128 | 4 | 1 million |
| The original (2017) | 6 + 6 | 512 | 8 | 65 million |
| GPT-2 small (2019) | 12 | 768 | 12 | 124 million |
| GPT-3 (2020) | 96 | 12,288 | 96 | 175 billion |
| Llama 3.1 405B (2024) | 126 | 16,384 | 128 | 405 billion |

The blueprint has hardly changed. Newer models replace details: [rotary places](#/learn/multi-head-and-positions) instead of learned ones, a simpler normalization, other bends, and heads that share their keys and values in order to save memory.

## Common mistakes

::: mistake “Attention is all you need”, taken literally
The famous title is a play on words. Pure attention only mixes. Without the thinking part, the skip connections and the normalization, a deep tower collapses: all words become more and more alike.
:::

- **Forgetting the normalization after the last block.** With the normalization in front of the parts, the tower needs one more at the end.
- **Leaving out the mask in a model that writes.** It then sees the answer in training.
- **Judging a model by its number of weights alone.** The amount and quality of the data matter just as much.

## Try it yourself

```exercise
{"id":"ffn","level":1,"q":"A block works with vectors of 512 numbers. The hidden layer of its thinking part is four times as wide. How many weights does the thinking part have, without biases?","answer":2097152,"tolerance":1,"slips":[{"value":1048576,"say":"That is the way there. There is also the way back."},{"value":2048,"say":"That is the width of the hidden layer."}],"hints":["$512\\cdot2048$ there, and the same back"],"solution":["$2\\cdot512\\cdot2048 = 2\\,097\\,152$."]}
```

```exercise
{"id":"norm","level":2,"q":"A word has the four numbers 2, 4, 6 and 8. What does the layer normalization make of the 8? (Average 0, spread 1, no γ and β.) Give two decimals.","answer":1.34,"tolerance":0.011,"slips":[{"value":3,"say":"You subtracted the average. Now divide by the spread."},{"value":1.16,"say":"The normalization divides by $n$ in the variance, not by $n-1$."},{"value":0.6,"say":"Divide by the spread, which is the root of the variance."}],"hints":["The average is 5, the variance $(9+1+1+9)/4 = 5$.","$(8-5)/\\sqrt5$"],"solution":["$3/\\sqrt5 = 3/2.236 = 1.34$."]}
```

```exercise
{"id":"gpt3","level":3,"q":"GPT-3 has 96 blocks and vectors of 12,288 numbers. Use the rule of thumb 12·d² per block. How many billion weights do the blocks have? Round to a whole number.","answer":174,"tolerance":0.6,"slips":[{"value":1.8,"say":"That is a single block. There are 96."},{"value":173946,"say":"Right, in millions. A billion is a thousand millions."}],"hints":["$12\\cdot12\\,288^2 = 1.812$ billion for one block.","times 96"],"solution":["$12\\cdot12\\,288^2\\cdot96 = 173.9$ billion. The published number is 175 billion: the rest is mainly the table of words. You have just worked out the size of GPT-3 with a pocket calculator."]}
```

**A larger challenge.** Give the from-scratch transformer six blocks instead of two and compare “without nothing” and “without skip” once more. Then sort rows of 16 numbers. When does the skip connection become essential?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does the thinking part do that attention cannot?","options":[
  {"t":"It moves information from one word to another","why":"That is exactly what attention does."},
  {"t":"It works on each word with a hidden layer and a bend","ok":true,"why":"Attention mainly calculates averages. The thinking part can form new features from them."},
  {"t":"It hides the future","why":"The mask in the attention does that."}]},
 {"id":"q2","q":"Why can you stack transformer blocks so easily?","options":[
  {"t":"Input and output have the same shape, and each block only adds to what is there","ok":true,"why":"A new block can start by doing almost nothing, and then improve things step by step."},
  {"t":"All blocks share the same weights","why":"Normally each block has its own weights."},
  {"t":"Because each block sees fewer words than the one before","why":"All blocks see all words."}]},
 {"id":"q3","q":"You want to sort customer emails into ten folders. Which kind fits most naturally?","options":[
  {"t":"A decoder, because emails are text","why":"It works, but it is made for writing. For each word it sees only half of the text."},
  {"t":"Encoder and decoder together","why":"You do not need a new sequence, only one of ten folders."},
  {"t":"An encoder, because it may look at the complete text in both directions","ok":true,"why":"Understanding without writing: the home ground of models such as BERT."}]}
]
```

## Summary

- A block: look around, then think, each with a normalization and a skip connection.
- About $12d^2$ weights in each block, two thirds of them for thinking.
- Encoders see everything, decoders only the past.
- From a million to hundreds of billions of weights, the blueprint is the same.

## Further reading

- Vaswani and others, [Attention is all you need](https://arxiv.org/abs/1706.03762) (2017)
- [The annotated transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the paper, line by line, with code
- Brown and others, [Language models are few-shot learners](https://arxiv.org/abs/2005.14165) (2020), the GPT-3 paper, and [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783) (2024)
- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT): a complete GPT in a few hundred lines
