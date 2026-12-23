## What are we learning?

How a network reads something that comes one piece after another, such as text, speech or measurements, and keeps in mind what it has seen so far.

After this lesson you can:

- explain why the order of data can matter,
- follow a [[rnn|recurrent network]] step by step with a pencil,
- train one for sequences of any length,
- explain why it forgets, and what a vanishing gradient has to do with it.

## Why does it matter?

“The dog bites the man” and “the man bites the dog” use the same words. A model that only counts words cannot tell them apart. The same holds for a melody, a heartbeat or the price of electricity: what counts is what came *before*. Recurrent networks were the main tool for translation and speech until about 2017. Today they are still found where memory is short: in small devices, sensors and control systems. And they show the problem that [attention](#/learn/self-attention) was invented to solve.

## The idea in plain words

The networks so far take everything at once, and always the same number of inputs. But sentences are sometimes 3 and sometimes 40 words long.

A recurrent network does what you do when you read. It takes **one piece at a time** and keeps a small **notebook**, a list of numbers called the [[hidden-state|hidden state]]. At each step it looks at two things, the new piece and its own notes, and writes new notes from them:

$$
\text{new notes} = f(\text{new piece},\ \text{old notes})
$$

At the end, the notes contain a summary of everything it has read. A last layer reads the answer from them.

The important point: it uses **the same weights at every step**. There are not 40 networks for 40 words, but one small network that is applied 40 times. So it can read sequences of any length, and what it learns about a word at the beginning also holds at the end.

::: analogy The relay of whispers
Twenty children stand in a row. The first hears a sentence and whispers it on. Everybody passes on what they understood and adds a word of their own. At the end something arrives, but the beginning has often been lost on the way. This is exactly the weakness of the plain recurrent network.
:::

## See it happen

How much of the first input is left after 20 steps? The first slider sets the number by which a plain cell multiplies its notes at every step.

@lab memory {"tab":"fade"}

1. Set the plain cell to 0.80. What is left after 20 steps?
2. Now 0.95, and then 1.05. How sensitive is it?
3. The second line belongs to the [LSTM](#/learn/lstm-and-gru) from the next lesson. What does it do differently?

## The mathematics

With one number as the memory, a step looks like this:

$$
h_t = \tanh(w\,x_t + u\,h_{t-1} + b)
$$

::: symbols
$x_t$ | x t | what arrives at step $t$
$h_{t-1}$ | h t minus one | the old notes. At the start they are 0
$h_t$ | h t | the new notes
$w$ | w | how much the new piece counts
$u$ | u | how much the old notes count. This weight is the memory
$b$ | b | the bias
:::

In real networks $h$ is a list of 64 to 1,000 numbers, and $w$ and $u$ are matrices. The formula stays the same.

**Learning** works with [backpropagation](#/learn/backpropagation), as always. We roll the network out, one copy for each step, and pass the blame back through all copies. This is called **backpropagation through time**. On its way from step $t$ to the step before it, the blame is multiplied by

$$
\frac{\partial h_t}{\partial h_{t-1}} = u\,(1 - h_t^2)
$$

::: symbols
$u$ | u | the same weight at every step
$1 - h_t^2$ | one minus h t squared | the slope of tanh. It is at most 1, and nearly 0 if the notes are close to 1 or −1
:::

If this factor is 0.8, then after 20 steps only $0.8^{20} = 0.01$ of the blame arrives. The network cannot learn that the first word was important, because it never hears about it. This is the **[[vanishing-gradient|vanishing gradient]]**. If the factor is larger than 1, the blame grows without limit instead. Against this there is a simple remedy, **[[gradient-clipping|gradient clipping]]**: if the gradient is longer than a limit, it is shortened to this limit.

::: check A recurrent network has 5,000 weights and reads sentences of 10 words. How many weights does it need for sentences of 100 words?
Also 5,000. The same weights are used at every step. Only the calculation takes ten times as long.
:::

## A worked example

Take $w = 5$, $b = 0$ and the input 1, 0, 0. We compare two memories.

| Step | Input | $u = 0.5$ | $u = 3$ |
|---|---|---|---|
| 1 | 1 | $\tanh(5) = 1.00$ | $\tanh(5) = 1.00$ |
| 2 | 0 | $\tanh(0.5\cdot1.00) = 0.46$ | $\tanh(3\cdot1.00) = 1.00$ |
| 3 | 0 | $\tanh(0.5\cdot0.46) = 0.23$ | $\tanh(3\cdot1.00) = 1.00$ |

With $u = 0.5$ the event fades, like an echo. With $u = 3$ the neuron stays switched on, like a light. Which of the two is better depends on the task, and the network finds it by itself. You will now see it do so.

## Build it from scratch

A smoke alarm: the sequence consists of zeros, and sometimes there is a 1 in it. At the end the network has to say whether there was **any** 1 at all. Its whole memory is a single neuron. We train on sequences of length 8 and test on much longer ones.

```python One neuron with a memory
import numpy as np

rng = np.random.default_rng(0)

def sequences(count, length):
    X = (rng.random((count, length)) < 0.7 / length).astype(float)
    return X, X.max(axis=1)

def forward(X):
    H = np.zeros((len(X), X.shape[1] + 1))
    for t in range(X.shape[1]):
        H[:, t + 1] = np.tanh(w * X[:, t] + u * H[:, t] + b)
    return H, 1 / (1 + np.exp(-(v * H[:, -1] + c)))

w, u, b, v, c = 0.5, 0.5, 0.1, 0.5, 0.0
for step in range(1501):
    X, y = sequences(64, 8)
    H, p = forward(X)
    error = p - y
    if step % 500 == 0:
        right = np.mean((p > 0.5) == y)
        print(f"step {step:4}  right {right:4.0%}  w = {w:.2f}  u = {u:.2f}")
    blame = error * v
    v, c = v - np.mean(error * H[:, -1]), c - np.mean(error)
    dw = du = db = 0
    for t in reversed(range(X.shape[1])):
        blame = blame * (1 - H[:, t + 1] ** 2)
        dw += np.mean(blame * X[:, t])
        du += np.mean(blame * H[:, t])
        db += np.mean(blame)
        blame = blame * u
    w, u, b = w - dw, u - du, b - db

print()
for length in [8, 100, 1000]:
    X, y = sequences(2000, length)
    right = np.mean((forward(X)[1] > 0.5) == y)
    print(f"{length:4} steps long: {right:.0%} right")
print("notes:", forward(np.array([[0, 0, 1, 0, 0, 0.0]]))[0][0].round(2))
```

```output
step    0  right  50%  w = 0.50  u = 0.50
step  500  right  55%  w = 3.41  u = 1.19
step 1000  right 100%  w = 4.84  u = 2.57
step 1500  right 100%  w = 4.86  u = 2.73

   8 steps long: 100% right
 100 steps long: 100% right
1000 steps long: 100% right
notes: [ 0.   -0.08 -0.29  1.    0.99  0.99  0.99]
```

::: lines
def sequences | Mostly zeros. About half of the sequences contain at least one 1. The label is the largest value
def forward … np.tanh | Read from left to right. `H` stores the notes of every step, because we need them on the way back
return H, 1 / (1 + | Only the last notes count for the answer
blame = error * v | The blame of the last notes
for t in reversed | Backpropagation through time: from the last step to the first
blame = blame * (1 - H[:, t + 1] ** 2) | Back through the slope of tanh
dw += … db += | The same three weights were used at every step, so their blame is added up over all steps
blame = blame * u | Pass it on to the step before
:::

The network has found the light switch on its own: $u$ became almost 3. And although it has never seen more than 8 steps, it is right for 1,000 steps as well. A normal network could not even accept such an input.

Look at the notes in the last line. Something close to $-1$ means “nothing so far”, and $1$ means “there was something”.

## The same thing with a library

Now a more interesting reader. It gets a sentence **letter by letter** and says after each letter which of eight languages it is. The texts are the Universal Declaration of Human Rights.

```python Reading letter by letter
import pandas as pd
import torch
from torch import nn

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/languages.csv"
NAMES = ["English", "German", "French", "Spanish",
         "Italian", "Portuguese", "Dutch", "Swedish"]
data = pd.read_csv(URL)
data = data[data["language"].isin(NAMES)].sample(frac=1, random_state=0)
letters = sorted(set("".join(data["text"]).lower()))

def numbers(text):
    return torch.tensor([letters.index(x) for x in text.lower()])

test, train = data[:100], data[100:]
books = [numbers(" ".join(train[train["language"] == n]["text"])) for n in NAMES]

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.letters = nn.Embedding(len(letters), 16)
        self.memory = nn.RNN(16, 64, batch_first=True)
        self.opinion = nn.Linear(64, len(NAMES))

    def forward(self, x):
        notes, last = self.memory(self.letters(x))
        return self.opinion(notes)

torch.manual_seed(0)
model = Reader()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
for step in range(1200):
    y = torch.randint(len(NAMES), (64,))
    starts = [torch.randint(len(books[k]) - 40, (1,)).item() for k in y]
    x = torch.stack([books[k][i:i + 40] for k, i in zip(y, starts)])
    guesses = model(x)
    loss = nn.functional.cross_entropy(guesses.flatten(0, 1), y.repeat_interleave(40))
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

@torch.no_grad()
def opinion(text):
    chances = model(numbers(text)[None])[0, -1].softmax(dim=0)
    return NAMES[chances.argmax()], chances.max().item()

for count in [5, 10, 20, 40]:
    texts = [(n, t[:count]) for n, t in zip(test["language"], test["text"]) if len(t) >= count]
    right = sum(opinion(t)[0] == n for n, t in texts) / len(texts)
    print(f"after {count:2} letters: {right:.0%} right")
print()
for text in ["la casa", "la casa de la abuela", "la casa della nonna", "a casa da avó"]:
    name, chance = opinion(text)
    print(f"{text:21} {name:10} {chance:.0%}")
```

```output
after  5 letters: 56% right
after 10 letters: 72% right
after 20 letters: 95% right
after 40 letters: 94% right

la casa               Spanish    53%
la casa de la abuela  Spanish    64%
la casa della nonna   Italian    70%
a casa da avó         Portuguese 53%
```

::: lines
letters = … def numbers | Every letter gets a number
books = | One long text for each language, for training. 100 sentences are kept for the test
self.letters = nn.Embedding | Each letter becomes an arrow of 16 numbers, as in the lesson about [word vectors](#/learn/word-embeddings)
self.memory = nn.RNN(16, 64 | The recurrent layer: 16 numbers in, and notes of 64 numbers
return self.opinion(notes) | An opinion after *every* letter, not only at the end
x = torch.stack | Random pieces of 40 letters from random places
nn.utils.clip_grad_norm_ | Gradient clipping: no gradient may be longer than 1
def opinion | The opinion after the last letter of a text, and how sure the network is
:::

The more it reads, the more often it is right, just like you. Look at the last lines: all three mean “grandmother’s house”. *La casa* alone could be Spanish or Italian, and the network is not sure. A few letters later it is.

## Four ways to read and write

| Form | Example |
|---|---|
| Many in, one out | Read a review and say if it is positive |
| Many in, equally many out | A label for each word: noun, verb, name |
| One in, many out | Describe a picture in words |
| Many in, then many out | Translate a sentence. This is the subject of a [later lesson](#/learn/seq2seq-and-attention) |

## Common mistakes

::: mistake Hoping that it remembers everything
A plain recurrent network can carry something over hundreds of steps, as our alarm shows. But it has great difficulty *learning* it if the training sequences are long, because the blame does not reach the beginning. For this there are LSTM and GRU.
:::

- **No gradient clipping.** Everything goes well for an hour, and then a single batch destroys the weights.
- **Mixing up the axes.** PyTorch expects time first and the batch second, unless you write `batch_first=True`. A wrong order often gives no error, only bad results.
- **Filling up short sequences and then reading the notes at the very end.** The network has then read fifty meaningless zeros after the sentence. Read the notes at the last real word.

## Try it yourself

```exercise
{"id":"fade","level":1,"q":"At each step backwards the blame is multiplied by 0.9. What share of it is left after 30 steps? Answer in percent, with one decimal.","answer":4.2,"tolerance":0.06,"slips":[{"value":0.042,"say":"Right as a share. Now in percent."},{"value":27,"say":"It is multiplied 30 times: $0.9^{30}$, not $0.9\\cdot30$."}],"hints":["$0.9^{30}$"],"solution":["$0.9^{30} = 0.042$, so 4.2% is left. And 0.9 is already a good value."]}
```

```exercise
{"id":"step","level":2,"q":"A cell has w = 2, u = 1 and b = 0, and starts with the notes 0. It reads 1 and then 0. What are the notes after the second step? Give two decimals.","answer":0.75,"tolerance":0.011,"slips":[{"value":0.96,"say":"That is after the first step. One more."},{"value":0,"say":"The input is 0, but the old notes still count."}],"hints":["First step: $\\tanh(2) = 0.964$","Second step: $\\tanh(0 + 1\\cdot0.964)$"],"solution":["$h_1 = \\tanh(2\\cdot1 + 0) = 0.964$ and $h_2 = \\tanh(0 + 0.964) = 0.75$."]}
```

```exercise
{"id":"count","level":3,"q":"How many numbers does `nn.RNN(16, 64)` learn? It has a matrix for the input (16 to 64), a matrix for the notes (64 to 64), and, in PyTorch, two lists of 64 biases.","answer":5248,"tolerance":0.5,"slips":[{"value":5184,"say":"PyTorch keeps two lists of biases, one for each matrix."},{"value":5120,"say":"The biases are missing: 2 times 64."}],"hints":["$16\\cdot64 + 64\\cdot64$","plus $2\\cdot64$"],"solution":["$1024 + 4096 + 128 = 5248$. The length of the sentence does not appear in this calculation."]}
```

**A larger challenge.** Give the alarm a harder task: the label is 1 if there were **at least two** ones. Can one neuron still do it? Give it two or three hidden neurons and write the matrices. Which notes does it invent?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What makes a recurrent network able to read sentences of any length?","options":[
  {"t":"It has very many layers","why":"It can be a single layer."},
  {"t":"It uses the same weights at every step and carries its notes along","ok":true,"why":"One more word is simply one more step."},
  {"t":"It cuts all sentences to the same length","why":"That is what one would have to do with a normal network."}]},
 {"id":"q2","q":"Your network should predict the last word of long paragraphs. The important hint is always in the first sentence. A plain RNN fails. Why?","options":[
  {"t":"It cannot read more than 50 words","why":"It can read any number. It only does not learn from it."},
  {"t":"The loss is calculated in the wrong way","why":"The loss is fine. Its message gets lost."},
  {"t":"The blame becomes almost zero on the long way back to the first sentence","ok":true,"why":"So nothing tells the weights that this sentence was important."}]},
 {"id":"q3","q":"What does gradient clipping do?","options":[
  {"t":"It shortens a gradient that is too long, and keeps its direction","ok":true,"why":"The step then goes the same way, only not so far."},
  {"t":"It prevents vanishing gradients","why":"It only helps against gradients that explode."},
  {"t":"It cuts off the beginning of long sequences","why":"That exists as well, under the name of truncated backpropagation through time."}]}
]
```

## Summary

- A recurrent network reads piece by piece and carries notes along.
- The same weights at every step: any length, few weights.
- Blame is multiplied at every step on the way back, so it vanishes or explodes.
- Clip gradients. For long memories, use gates or attention.

## Further reading

- Karpathy, [The unreasonable effectiveness of recurrent neural networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) (2015), still a pleasure to read
- Pascanu, Mikolov and Bengio, [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063) (2012), the paper behind gradient clipping
- [PyTorch: RNN](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html)
