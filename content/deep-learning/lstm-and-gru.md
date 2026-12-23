## What are we learning?

How a network decides for itself what to keep, what to write down and what to forget.

After this lesson you can:

- explain the three gates of an [[lstm|LSTM]] and solve small tasks with them by hand,
- say why adding protects a memory and multiplying destroys it,
- choose between a plain cell, a [[gru|GRU]] and an LSTM,
- help a cell to remember, with one line of code.

## Why does it matter?

The [plain recurrent network](#/learn/recurrent-networks) rewrites its whole notebook at every step. After twenty steps, almost nothing of the beginning is left. The LSTM of 1997 solved this so well that it carried speech recognition and machine translation for years. Its central idea lives on in every modern network, also in [transformers](#/learn/transformer-block): **do not rewrite, add**.

## The idea in plain words

Imagine you had to rewrite your notebook completely after each word. Every time, small mistakes creep in, and soon your first note is unreadable. It would be much better to leave the page as it is and only add or cross out single things.

This is what an LSTM does. Besides its notes it has a second line of numbers, the **store** (called *cell state*). At each step, three **gates** decide what happens to it. A gate is a number between 0 (shut) and 1 (open):

| Gate | Question | Official name |
|---|---|---|
| **Keep** | How much of the store stays? | forget gate |
| **Write** | How much of the new information goes in? | input gate |
| **Read** | How much of the store is shown to the outside? | output gate |

The gates are not set by you. Each one is a small layer of neurons that looks at the new input and the last notes. The network learns *when* to open which gate.

The **GRU** of 2014 is a simpler relative. It has no separate store and only two gates. One single gate decides how much stays and how much is replaced. Often it works just as well, with a quarter fewer weights.

::: analogy The whiteboard in the office
Everybody who comes in may read the board, wipe something out or add something. Most people walk past and change nothing. Therefore a phone number from Monday can still be there on Friday. A plain network would be an office in which every visitor has to copy the complete board from memory.
:::

## See it happen

Now you are the gates. Open and close them at each step so that the cell says the right thing at the end.

@lab memory {"tab":"hand"}

1. Solve **Remember**. At how many steps does the write gate have to be open?
2. For **Add up**, which gates must be open at the same time?
3. Solve **Two sums**. Where do you have to forget?

## The mathematics

At each step the LSTM calculates three gates and a proposal, all from the input $x$ and the last notes $h$:

$$
\begin{aligned}
f &= \sigma(W_f x + U_f h + b_f)\\
i &= \sigma(W_i x + U_i h + b_i)\\
o &= \sigma(W_o x + U_o h + b_o)\\
g &= \tanh(W_g x + U_g h + b_g)
\end{aligned}
$$

::: symbols
$f,\; i,\; o$ | f, i, o | the gates *keep* (forget gate), *write* (input gate) and *read* (output gate)
$g$ | g | the proposal: what could be written into the store
$\sigma$ | sigma | the [sigmoid](#/learn/layers-and-activations). Its values lie between 0 and 1, and so it is a good gate
$W,\; U,\; b$ | W, U, b | weights and biases, a separate set for each of the four lines
:::

Then the store is changed, and the notes are read from it:

$$
c \leftarrow f \odot c + i \odot g \qquad\qquad h = o \odot \tanh(c)
$$

::: symbols
$c$ | c | the store
$\odot$ | times, number by number | each place of the store has its own gates
$h$ | h | the new notes, which the rest of the network can see
:::

**Why does this help?** On the way back, the blame is multiplied by $f$ at each step. If the gate is open, that is nearly 1. Nothing vanishes. It is the same trick as the [skip connection](#/learn/training-deep-networks): a path on which the signal is only added to, never rewritten.

::: check The keep gate is 1 and the write gate is 0 for 500 steps. What happens to the store?
Nothing at all: $c \leftarrow 1\cdot c + 0\cdot g = c$. It could remember a number for 500 steps without losing anything. A plain network could never do this so easily.
:::

## A worked example

The store holds $c = 2$. The gates are $f = 0.9$, $i = 0.5$ and $o = 1$, and the proposal is $g = 0.8$.

- Keep: $0.9 \cdot 2 = 1.8$
- Write: $0.5 \cdot 0.8 = 0.4$
- New store: $1.8 + 0.4 = 2.2$
- New notes: $1 \cdot \tanh(2.2) = 0.98$

## Build it from scratch

An LSTM step takes four lines. We borrow the weights from PyTorch’s own cell, so that we can check if ours calculates the same.

```python An LSTM cell in four lines
import torch
from torch import nn

torch.manual_seed(0)
cell = nn.LSTMCell(input_size=3, hidden_size=4)
W, U, b = cell.weight_ih, cell.weight_hh, cell.bias_ih + cell.bias_hh

def step(x, h, c):
    write, keep, new, read = (W @ x + U @ h + b).chunk(4)
    c = keep.sigmoid() * c + write.sigmoid() * new.tanh()
    h = read.sigmoid() * c.tanh()
    return h, c

h, c = torch.zeros(4), torch.zeros(4)
H, C = torch.zeros(1, 4), torch.zeros(1, 4)
for x in torch.randn(20, 3):
    h, c = step(x, h, c)
    H, C = cell(x[None], (H, C))
print("our cell    ", h.detach().numpy().round(4))
print("nn.LSTMCell ", H[0].detach().numpy().round(4))

print()
for name in ["RNN", "GRU", "LSTM"]:
    layer = getattr(nn, name)(16, 64)
    print(f"{name:4} {sum(w.numel() for w in layer.parameters()):6,} numbers")
```

```output
our cell     [ 0.0255 -0.1098 -0.4047  0.1415]
nn.LSTMCell  [ 0.0255 -0.1098 -0.4047  0.1415]

RNN   5,248 numbers
GRU  15,744 numbers
LSTM 20,992 numbers
```

::: lines
W, U, b = | PyTorch stores all four sets of weights in one large matrix, one below the other
write, keep, new, read = | One multiplication for everything, and then cut it into four pieces. PyTorch uses this order
c = keep.sigmoid() * c | Keep a part of the old store and add a part of the proposal
h = read.sigmoid() | Show a part of the store
for x in torch.randn(20, 3) | 20 random inputs. Both cells read the same ones
layer = getattr(nn, name) | The plain cell, the GRU and the LSTM in the same size: one, three and four sets of weights
:::

## The same thing with a library

Now the test. The network reads a row of symbols and must say at the end what the **first** one was. Everything after it is only distraction. We try rows of length 10 and of length 50.

One thing matters here: **at the start, the keep gate should be open**. PyTorch begins with biases close to 0, which means half open. After 50 steps, $0.5^{50}$ is left, which is nothing. A bias of 4 gives $\sigma(4) = 0.98$.

```python Who remembers the first symbol?
import torch
from torch import nn

class Rememberer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.memory = kind(4, 32, batch_first=True)
        self.answer = nn.Linear(32, 4)
        if kind is not nn.RNN:
            with torch.no_grad():
                self.memory.bias_ih_l0[32:64] = 4.0
                self.memory.bias_hh_l0[32:64] = 0.0

    def forward(self, x):
        notes, last = self.memory(x)
        return self.answer(notes[:, -1])

def puzzles(count, length):
    symbols = torch.randint(4, (count, length))
    return nn.functional.one_hot(symbols, 4).float(), symbols[:, 0]

def train(kind, length):
    torch.manual_seed(1)
    model = Rememberer(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for step in range(500):
        x, y = puzzles(64, length)
        loss = nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    x, y = puzzles(1000, length)
    return (model(x).argmax(dim=1) == y).float().mean().item()

print("length   RNN   GRU  LSTM")
for length in [10, 50]:
    right = [train(kind, length) for kind in [nn.RNN, nn.GRU, nn.LSTM]]
    print(f"{length:6}", *(f"{r:5.0%}" for r in right))
```

```output
length   RNN   GRU  LSTM
    10  100%  100%  100%
    50   26%  100%  100%
```

::: lines
self.memory.bias_ih_l0[32:64] = 4.0 | Open the keep gate at the start. In PyTorch it is the second quarter of the biases in an LSTM, and the second third in a GRU
return self.answer(notes[:, -1]) | Answer from the last notes
def puzzles | Four different symbols, in random order. The label is the first one
nn.utils.clip_grad_norm_ | Against exploding gradients
right = [train(kind, length) | The same training for all three cells
:::

Guessing would give 25%. At length 10 everybody succeeds. At length 50 the plain cell only guesses, while the two with gates remember perfectly.

An honest remark: without the line that opens the gate, GRU and LSTM failed at length 50 as well in our test. Gates give a network the *chance* to remember. Whether it takes the chance depends on the start.

## Which one should you take?

| Cell | Strength | Weakness |
|---|---|---|
| Plain RNN | tiny and fast | forgets quickly |
| GRU | good memory, a quarter fewer weights than an LSTM | a little less precise when it has to count |
| LSTM | best long memory of the three | most weights |
| [Transformer](#/learn/transformer-block) | sees everything at once, and trains in parallel | needs more data, and memory that grows with the length |

If your data arrives one by one and the device is small, a GRU is a very good first choice. For text, use a transformer.

## Common mistakes

::: mistake Reading “forget gate” the wrong way round
A forget gate of 1 means *forget nothing*. Its official name is unlucky. Think of it as the keep gate.
:::

- **Using the final notes of a sequence that was filled up with zeros.** Read the notes at the last real step, or use `pack_padded_sequence`.
- **Expecting wonders with long texts.** Even an LSTM gets into trouble after a few hundred steps, because everything has to fit into one list of numbers. The [next lesson](#/learn/seq2seq-and-attention) shows the way out.
- **Forgetting to carry the store along.** An LSTM returns two things, the notes *and* the store. If you read a text in pieces, you need both.

## Try it yourself

```exercise
{"id":"store","level":1,"q":"The store is 3, the keep gate 0.5, the write gate 1 and the proposal −0.5. What is in the store after this step?","answer":1,"tolerance":0.001,"slips":[{"value":2.5,"say":"Do not forget the keep gate: only half of the 3 stays."},{"value":1.5,"say":"The proposal has to be added: it is −0.5."}],"hints":["$c = 0.5\\cdot3 + 1\\cdot(-0.5)$"],"solution":["$1.5 - 0.5 = 1$."]}
```

```exercise
{"id":"half","level":2,"q":"A keep gate stands at 0.98 all the time, and nothing new is written. After how many steps is only half of the store left? Round to a whole number.","answer":34,"tolerance":0.6,"slips":[{"value":25,"say":"It does not lose 2% of the *first* value each time, but 2% of what is left."}],"hints":["Solve $0.98^n = 0.5$.","$n = \\ln 0.5 / \\ln 0.98$"],"solution":["$n = -0.693/-0.0202 = 34.3$, so after about 34 steps. With 0.999 it would be 693 steps."]}
```

```exercise
{"id":"weights","level":3,"q":"A plain cell with 10 inputs and 20 notes learns 10·20 + 20·20 + 2·20 numbers. How many does a GRU of the same size learn? It has three sets of weights.","answer":1920,"tolerance":0.5,"slips":[{"value":640,"say":"That is one set, the plain cell. The GRU has three: two gates and the proposal."},{"value":2560,"say":"Four sets are what an LSTM has."}],"hints":["One set: $200+400+40$"],"solution":["$3\\cdot(200+400+40) = 3\\cdot640 = 1920$. An LSTM would have 2,560."]}
```

**A larger challenge.** Take the language reader from the [last lesson](#/learn/recurrent-networks) and replace `nn.RNN` by `nn.GRU`. In our test it was right in 98% of the cases after 40 letters, instead of 93%. Can you confirm it? Then remove the line `clip_grad_norm_`. Which of the two suffers more?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why does an LSTM keep information over many steps?","options":[
  {"t":"The store is only multiplied by a gate close to 1 and added to","ok":true,"why":"The signal and the blame both pass along this line almost unchanged."},
  {"t":"It has more neurons than other networks","why":"With the same number of neurons it still remembers longer."},
  {"t":"It reads the sequence several times","why":"It reads once, from the beginning to the end."}]},
 {"id":"q2","q":"The write gate is always shut. What does the cell do?","options":[
  {"t":"It repeats the newest input","why":"Nothing new gets into the store."},
  {"t":"It learns more slowly","why":"It learns nothing about the input at all."},
  {"t":"It never takes in anything, so its store stays empty","ok":true,"why":"The store begins with 0, and nothing is ever added."}]},
 {"id":"q3","q":"You start training an LSTM on long sequences and it only guesses. What is a cheap first try?","options":[
  {"t":"Remove the keep gate","why":"Then it is almost a plain cell again."},
  {"t":"Set the bias of the keep gate to a positive number","ok":true,"why":"The gate is open from the start, and the blame reaches the first steps."},
  {"t":"Use the sigmoid for the proposal as well","why":"Then the store could only grow, never shrink."}]}
]
```

## Summary

- An LSTM has a store and three gates: keep, write, read.
- Adding instead of rewriting lets signals and blame survive.
- A GRU does nearly the same with two gates.
- Open the keep gate at the start, with a positive bias.

## Further reading

- Hochreiter and Schmidhuber, [Long short-term memory](https://www.bioinf.jku.at/publications/older/2604.pdf) (1997)
- Olah, [Understanding LSTM networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (2015), the clearest drawings of the subject
- Jozefowicz and others, [An empirical exploration of recurrent network architectures](https://proceedings.mlr.press/v37/jozefowicz15.html) (2015), including the bias of the forget gate
- [PyTorch: LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
