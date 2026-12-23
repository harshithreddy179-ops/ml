## What are we learning?

The loop that trains almost every neural network in the world. It has five lines at its heart. We write it by hand once, and then the way everybody writes it.

After this lesson you can:

- write a complete [[training-loop|training loop]] from memory,
- feed data in batches with a `Dataset` and a `DataLoader`,
- measure a model honestly with `eval()` and `no_grad()`,
- read a loss curve and name the mistake behind it.

## Why does it matter?

A model that reads X-rays and one that writes poems are trained by the same loop. The data, the network and the loss change. The loop stays. And because it is so short, nearly every beginner's bug hides in one of its five lines. Learn to see them, and you save weeks.

## The idea in plain words

Take a handful of examples, a **batch**. Then:

1. **Predict.** Send the batch through the network.
2. **Compare.** Work out the loss.
3. **Clear.** Throw away the old gradients.
4. **Blame.** Call `loss.backward()`.
5. **Step.** Let the optimizer change the weights a little.

Repeat with the next batch. Once through all the data is an [[epoch|epoch]]. After every epoch, stop and check on data that the network has never trained on.

::: analogy Learning to throw darts
Throw a few darts, see how far off you are, forget the mistakes of the last round, work out what your arm did wrong, adjust a little. Then throw again. Now and then you play a real match, where you only count the points and correct nothing. That is the evaluation.
:::

Around the loop stand four helpers:

- **Dataset** answers two questions: how many examples are there, and what is example number $i$?
- **DataLoader** shuffles them and packs them into batches.
- **nn.Module** is a network that knows its own weights.
- **Optimizer** knows how to change them.

## See it happen

Eight real training runs of the same small network. Seven of them have a mistake. Look at the curves, and name it before you open the answer.

@lab doctor

1. Is the training loss itself strange, or only the loss on new pictures?
2. Is there a gap between the two lines, and does it grow?
3. Compare the final loss with 2.3. Why 2.3? The next section tells you.

## The mathematics

For a question with $K$ classes the network gives $K$ raw scores, called [[logits]]. The loss for one example is

$$
L = -\ln\frac{e^{z_y}}{\sum_{k} e^{z_k}} = \ln\Big(\sum_{k} e^{z_k}\Big) - z_y
$$

::: symbols
$z_k$ | z k | the raw score for class $k$
$z_y$ | z y | the raw score of the *right* class
$\sum_k e^{z_k}$ | the sum over all classes | the bottom of the softmax
:::

PyTorch's `CrossEntropyLoss` does all of this. It expects the raw scores, so the network must **not** end with a softmax.

**What should the first loss be?** A network that knows nothing gives every class the same chance, $1/K$. So the loss starts near

$$
-\ln\frac1K = \ln K
$$

::: symbols
$K$ | K | the number of classes. For ten digits, $\ln 10 = 2.30$
:::

If your very first loss is far away from $\ln K$, something is wrong before the training has even begun. This check costs nothing and finds a lot.

**How many steps?** With $N$ examples and batches of $B$, one epoch has $N/B$ steps, rounded up.

::: check The loss on the training data is 0.01, and on new data it is 0.9. The colleague next to you suggests a larger network. Good idea?
No. The network has already learned the training data by heart. The gap is overfitting, and a larger network makes it easier to memorise. More data, variations of the data, weight decay or an earlier stop would help.
:::

## A worked example

1,347 pictures, batches of 32: $1347/32 = 42.1$, so 43 steps per epoch. The last batch has only 3 pictures. After 20 epochs the optimizer has made $43\cdot20 = 860$ steps, and the network has seen every picture 20 times.

At the start, the raw scores for a picture of a 7 might be nearly equal, so its loss is about 2.3. After training, the score for 7 may be 9, and all others about 1. Then the loss is $\ln(e^9 + 9e^1) - 9 = 0.003$.

## Build it from scratch

The complete loop with nothing but tensors. Every helper from above is written out by hand.

```python The loop by hand
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
A, B, a, b = train_test_split(X / 16, y, stratify=y, random_state=0)
A, B = torch.tensor(A, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
a, b = torch.tensor(a), torch.tensor(b)

W1 = (torch.randn(64, 32) * (2 / 64) ** 0.5).requires_grad_()
W2 = (torch.randn(32, 10) * (1 / 32) ** 0.5).requires_grad_()
b1, b2 = torch.zeros(32, requires_grad=True), torch.zeros(10, requires_grad=True)

def network(x):
    return torch.relu(x @ W1 + b1) @ W2 + b2

for epoch in range(1, 21):
    for rows in torch.randperm(len(A)).split(32):
        scores = network(A[rows])
        right = scores[range(len(rows)), a[rows]]
        loss = (scores.logsumexp(dim=1) - right).mean()
        loss.backward()
        with torch.no_grad():
            for weight in (W1, b1, W2, b2):
                weight -= 0.1 * weight.grad
                weight.grad = None
    if epoch in (1, 5, 20):
        hits = network(B).argmax(dim=1) == b
        print(f"epoch {epoch:2}  loss {loss.item():.3f}  test {hits.float().mean():.1%}")
```

```output
epoch  1  loss 1.331  test 48.7%
epoch  5  loss 0.154  test 92.0%
epoch 20  loss 0.003  test 94.7%
```

::: lines
W1 = … b1, b2 = | The weights of two layers, started with [the right size](#/learn/training-deep-networks)
for rows in torch.randperm | A DataLoader in one line: mix the row numbers, cut them into pieces of 32
right = scores[ | From every row, take the score of the right class
loss = (scores.logsumexp | The formula from above. `logsumexp` calculates $\ln\sum e^{z}$ without overflowing
weight -= … weight.grad = None | An optimizer in two lines: step, then clear
hits = network(B).argmax | The class with the highest score is the answer
:::

## The same thing with a library

This is the version to learn by heart. You will write it hundreds of times.

```python The loop everybody writes
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

class Digits(Dataset):
    def __init__(self, pictures, labels):
        self.pictures = torch.tensor(pictures, dtype=torch.float32) / 16
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.pictures[i], self.labels[i]

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
A, B, a, b = train_test_split(X, y, stratify=y, random_state=0)
train = DataLoader(Digits(A, a), batch_size=32, shuffle=True)
test = DataLoader(Digits(B, b), batch_size=256)

model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

for epoch in range(1, 21):
    model.train()
    total = 0
    for pictures, labels in train:
        loss = loss_function(model(pictures), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
    if epoch in (1, 5, 20):
        model.eval()
        with torch.no_grad():
            hits = sum((model(p).argmax(dim=1) == l).sum().item() for p, l in test)
        print(f"epoch {epoch:2}  loss {total / len(train.dataset):.3f}  test {hits / len(test.dataset):.1%}")

print("batches in one epoch:", len(train))
print("numbers learned:", sum(p.numel() for p in model.parameters()))
```

```output
epoch  1  loss 1.425  test 89.6%
epoch  5  loss 0.138  test 95.6%
epoch 20  loss 0.029  test 97.6%
batches in one epoch: 43
numbers learned: 2410
```

::: lines
class Digits(Dataset) … return self.pictures[i] | Your data behind two questions: how many, and give me number i. Reading files would go into `__getitem__`
train = DataLoader … test = | Shuffle for training. For the test the order does not matter
model = nn.Sequential | Two layers with a bend between them. No softmax at the end
optimizer = | AdamW gets the list of all weights that it may change
model.train() | Switch to training mode. It matters for layers such as dropout and batch normalization
loss = loss_function … optimizer.step() | The heart: predict and compare, clear, blame, step
total += loss.item() | Add up the losses, so that we can print the average of the whole epoch
model.eval() … with torch.no_grad() | Switch to evaluation mode, and stop recording: faster, and it needs less memory
sum(p.numel() | Count all weights and biases: $65\cdot32 + 33\cdot10 = 2410$
:::

When a network is more than a simple row of layers, write it as a class. `__init__` lists the parts, `forward` says how the data flows.

```python Your own network
import torch
from torch import nn

class Reader(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.first = nn.Linear(64, hidden)
        self.extra = nn.Linear(hidden, hidden)
        self.last = nn.Linear(hidden, 10)

    def forward(self, x):
        h = torch.relu(self.first(x))
        h = h + torch.relu(self.extra(h))
        return self.last(h)

model = Reader(hidden=32)
print("scores for 5 pictures:", list(model(torch.rand(5, 64)).shape))
for name, weight in model.named_parameters():
    print(f"{name:13} {list(weight.shape)}")
```

```output
scores for 5 pictures: [5, 10]
first.weight  [32, 64]
first.bias    [32]
extra.weight  [32, 32]
extra.bias    [32]
last.weight   [10, 32]
last.bias     [10]
```

::: lines
super().__init__() | Let PyTorch prepare its bookkeeping. Forget this line and the next one fails
self.first = … self.last = | Every layer that you store on `self` is found by `model.parameters()`
h = h + torch.relu | A skip connection: this is why we needed a class
model(torch.rand(5, 64)) | Call the model like a function, never `model.forward(...)` directly
:::

## Common mistakes

::: mistake Testing in training mode
Without `model.eval()`, dropout keeps switching neurons off and batch normalization keeps using the current batch. The same picture then gets different answers, and your numbers look worse than the model is.
:::

- **Softmax before `CrossEntropyLoss`.** The loss then never falls below about 1.46 for ten classes, and training stalls.
- **No `zero_grad()`.** Old gradients pile up.
- **Not shuffling.** If all zeros come first, then all ones, the network keeps forgetting what it just learned.
- **Choosing the best epoch by the test data.** Use a validation set for every decision. The [next lesson](#/learn/pytorch-in-practice) shows how.

## Try it yourself

```exercise
{"id":"steps","level":1,"q":"You have 1,000 examples and a batch size of 64. How many steps does one epoch have, if the last, smaller batch counts too?","answer":16,"tolerance":0.1,"slips":[{"value":15,"say":"15 full batches hold 960 examples. The other 40 need a batch as well."},{"value":15.625,"say":"There is no such thing as 0.625 of a step. Round up."}],"hints":["$1000/64 = 15.6$"],"solution":["$1000/64 = 15.6$, and rounded up that is 16. The last batch has 40 examples."]}
```

```exercise
{"id":"first","level":2,"q":"Your network sorts photos into 100 kinds of flowers. What loss do you expect at the very first step, before it has learned anything? Give two decimals.","answer":4.61,"tolerance":0.011,"slips":[{"value":2.3,"say":"That is $\\ln 10$. Here there are 100 classes."},{"value":0.01,"say":"That is the chance of each class. The loss is minus its logarithm."},{"value":2,"say":"Use the natural logarithm, not the one with base 10."}],"hints":["Every class gets the chance $1/100$.","$-\\ln(1/100) = \\ln 100$"],"solution":["$\\ln 100 = 4.61$. If you see 15 at the first step, look at the size of your first weights and your inputs."]}
```

```exercise
{"id":"loss","level":3,"q":"For one example with three classes, the raw scores are $z = (2, 0, 0)$, and the right class is the first. What is the cross-entropy loss? ($e^2 = 7.39$) Give two decimals.","answer":0.24,"tolerance":0.006,"slips":[{"value":0.79,"say":"That is the probability of the right class. Take minus its logarithm."},{"value":2.24,"say":"You still have to subtract the right score, which is 2."}],"hints":["$\\sum e^{z} = 7.39 + 1 + 1 = 9.39$","The probability of the first class is $7.39/9.39 = 0.787$."],"solution":["$-\\ln(7.39/9.39) = -\\ln 0.787 = 0.24$.","The other way gives the same: $\\ln 9.39 - 2 = 2.24 - 2 = 0.24$."]}
```

**A larger challenge.** In the notebook, build the mistakes of three patients from the laboratory into the loop, one at a time: a learning rate of 3, a softmax at the end, no `zero_grad()`. Print the loss of every epoch and check that you see what the laboratory showed. Then repair them.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which order is correct inside the loop?","options":[
  {"t":"step, backward, zero_grad, predict","why":"You cannot take a step before you know the blame."},
  {"t":"predict and loss, zero_grad, backward, step","ok":true,"why":"Clear before the new blame is calculated, then step. Clearing at the very end works as well."},
  {"t":"predict and loss, backward, zero_grad, step","why":"This throws the new gradients away just before they are used."}]},
 {"id":"q2","q":"What do `model.eval()` and `torch.no_grad()` do?","options":[
  {"t":"The first changes how some layers behave, the second stops the recording","ok":true,"why":"They are two different things, and an evaluation needs both."},
  {"t":"They mean the same thing","why":"`eval()` does not stop the recording, and `no_grad()` does not switch dropout off."},
  {"t":"Both freeze the weights","why":"Weights change only when an optimizer takes a step."}]},
 {"id":"q3","q":"A network for 10 classes shows a loss of 2.30 after 20 epochs. What does that tell you?","options":[
  {"t":"It is nearly finished","why":"Compare with the loss of blind guessing."},
  {"t":"It is overfitting","why":"Then the training loss would be low."},
  {"t":"It has learned nothing","ok":true,"why":"$\\ln 10 = 2.30$ is the price of guessing among ten classes. Check the learning rate and whether labels and pictures belong together."}]}
]
```

## Summary

- Predict, compare, clear, blame, step. Then the next batch.
- A Dataset hands out examples, a DataLoader makes shuffled batches.
- `train()` before training, `eval()` and `no_grad()` before testing.
- The first loss should be near $\ln K$. Raw scores go into `CrossEntropyLoss`.

## Further reading

- [PyTorch: Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html), the same loop in the official tutorial.
- Andrej Karpathy, [A recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/), the best short text on finding mistakes.
- [What is torch.nn really?](https://docs.pytorch.org/tutorials/beginner/nn_tutorial.html)
