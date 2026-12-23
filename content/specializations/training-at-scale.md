## What are we learning?

How many computers train one model together, and why twice as many machines are not twice as fast.

After this lesson you can:

- explain how work is divided between machines and how they agree with each other,
- calculate how much faster a training becomes,
- tell the three ways of dividing apart: data, layers, and single tables of weights,
- decide what to do first when a training is too slow.

## Why does it matter?

A language model with billions of weights would need centuries on one computer. So thousands of graphics cards calculate together. The people who make this possible, the ML systems engineers, are rare and in demand. But the idea also helps on a small scale. If you know where the time goes, you often find that you do not need a second machine at all, because the first one is waiting for the hard disk most of the time.

## The idea in plain words

The most common way is called [[data-parallel|data parallel]]. Every machine gets a copy of the same model, but another part of the batch. Each one calculates its gradient. Then they **talk to each other**: all gradients are averaged. Everybody makes the same step, and so all copies stay equal.

It is not an approximation. The mean over a batch is the same, whether one machine calculates it or four do a quarter each. The only thing that is new is the talking, and talking costs time. With more machines, everybody has less to calculate, but they do not talk less.

::: analogy Counting votes
One person counts 1,000 ballot papers in an hour. Four people need 15 minutes, and then they add up their four numbers. That is quick. If 500 people each count two papers, the counting takes seconds. But then 500 numbers have to be put together, and everybody waits for the one who is still looking for their pencil.
:::

## See it happen

@lab crew

1. Lower the speed of the link until four machines are slower than one.
2. Make the calculating longer, as with a larger model or batch. Why does this help?
3. 64 machines are only ten times as fast. What would you change first?

## The mathematics

One machine needs $C$ seconds for a batch. With $n$ machines, each one calculates $C / n$ seconds. After that, the gradients are added up in a ring: everybody sends a piece to the neighbour, again and again, until all have the sum. This is called [[all-reduce|all-reduce]]. Together:

$$
T(n) = \frac{C}{n} + 2\,T_0\,\frac{n - 1}{n}, \qquad
\text{speedup} = \frac{C}{T(n)}
$$

::: symbols
$C$ | C | seconds that one machine needs for the whole batch
$n$ | n | the number of machines
$T_0$ | T zero | seconds to send all gradients over the link once: their size divided by the speed of the link
$T(n)$ | T of n | seconds for one step with n machines
:::

The first part shrinks with every machine. The second one does not: for many machines, it stays close to $2\,T_0$. So there is a wall. You can never be faster than $C / (2\,T_0)$, no matter how much you buy.

::: check C is 1 second and T₀ is 0.1 seconds. What is the greatest speedup that is possible at all?
$1 / 0.2 = 5$. Not with 64 machines, and not with a million.
:::

## A worked example

A model has 25 million weights with 4 bytes each: 100 MB of gradients. The link carries 1 GB per second, so $T_0 = 0.1$ s. One machine needs $C = 0.8$ s.

| Machines | Calculate | Talk | Together | Speedup |
|---|---|---|---|---|
| 1 | 0.80 | 0 | 0.80 | 1.0 |
| 2 | 0.40 | 0.10 | 0.50 | 1.6 |
| 4 | 0.20 | 0.15 | 0.35 | 2.3 |
| 8 | 0.10 | 0.175 | 0.275 | 2.9 |

With 8 machines, you pay eight times as much for 2.9 times the speed. With a link of 10 GB per second, it would be 6.8. Here the money belongs into the cable, not into more machines.

## Build it from scratch

First we show that dividing changes nothing in the result. Then we calculate the wall.

```python Divide, calculate, average
import numpy as np

rng = np.random.default_rng(0)
X, truth = rng.normal(size=(1024, 20)), rng.normal(size=20)
y = X @ truth + 0.1 * rng.normal(size=1024)

def gradient(w, X, y):
    return 2 * X.T @ (X @ w - y) / len(y)

def train(workers, rounds=100):
    w = np.zeros(20)
    parts = np.array_split(np.arange(1024), workers)   # everybody gets a part of the data
    for _ in range(rounds):
        gradients = [gradient(w, X[p], y[p]) for p in parts]  # at the same time, in reality
        w = w - 0.05 * np.mean(gradients, axis=0)      # talk to each other, then step together
    return w

alone, four = train(1), train(4)
print("largest difference between 1 and 4 workers:", abs(alone - four).max() < 1e-12)

def speedup(workers, compute, talk):
    """compute: seconds for a whole batch. talk: seconds for adding up the gradients once."""
    if workers == 1:
        return 1.0
    seconds = compute / workers + 2 * talk * (workers - 1) / workers
    return compute / seconds

print("workers ", *[f"{n:6}" for n in (1, 2, 4, 8, 16, 64)])
for name, talk in (("fast link", 0.01), ("slow link", 0.1)):
    print(name, *[f"{speedup(n, 1.0, talk):5.1f}x" for n in (1, 2, 4, 8, 16, 64)])
```

```output
largest difference between 1 and 4 workers: True
workers       1      2      4      8     16     64
fast link   1.0x   2.0x   3.8x   7.0x  12.3x  28.3x
slow link   1.0x   1.7x   2.5x   3.3x   4.0x   4.7x
```

::: lines
parts = np.array_split(np.arange(1024), workers) | Each worker gets a part of the rows
gradients = [gradient(w, X[p], y[p]) for p in parts] | Here one after the other. In reality all at the same moment
w = w - 0.05 * np.mean(gradients, axis=0) | The conversation: the mean of all gradients. Then everybody takes the same step
seconds = compute / workers + 2 * talk * (workers - 1) / workers | The formula from above
:::

The weights agree to twelve decimal places. And the two last rows show the difference that the link makes: 64 machines are 28 times as fast with one, and not even 5 times with the other.

## The same thing with a library

With PyTorch, you wrap your model in `DistributedDataParallel`. Two processes on one computer are enough to try it.

```python Two processes, one model
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

torch.manual_seed(0)
X = torch.randn(512, 10)
y = X.sum(1, keepdim=True) + 0.1 * torch.randn(512, 1)

def train(model, X, y):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(50):
        optimizer.zero_grad()
        nn.functional.mse_loss(model(X), y).backward()  # adds up the gradients of all workers
        optimizer.step()
    return [p.detach().clone() for p in model.parameters()]

def worker(rank, count, answers):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
    dist.init_process_group("gloo", rank=rank, world_size=count)
    torch.manual_seed(0)
    model = DistributedDataParallel(nn.Linear(10, 1))
    weights = train(model, X[rank::count], y[rank::count])
    if rank == 0:
        answers.put([w.tolist() for w in weights])
    dist.destroy_process_group()

torch.manual_seed(0)
alone = train(nn.Linear(10, 1), X, y)
context = mp.get_context("fork")
answers = context.SimpleQueue()
workers = [context.Process(target=worker, args=(rank, 2, answers)) for rank in range(2)]
for w in workers:
    w.start()
together = [torch.tensor(w) for w in answers.get()]
for w in workers:
    w.join()
same = all(torch.allclose(a, b, atol=1e-5) for a, b in zip(alone, together))
print("two processes learn the same weights as one:", same)
```

```output
two processes learn the same weights as one: True
```

::: lines
dist.init_process_group("gloo", rank=rank, world_size=count) | All processes find each other. rank is the number of this one. On graphics cards, you write “nccl” in place of “gloo”
model = DistributedDataParallel(nn.Linear(10, 1)) | From now on, backward() averages the gradients of all processes by itself
train(model, X[rank::count], y[rank::count]) | Process 0 takes the even rows, process 1 the odd ones
torch.allclose(a, b, atol=1e-5) | The same weights as with a single process
:::

On several machines, you would start it with `torchrun --nproc-per-node=4 train.py`.

If the model itself does not fit into one card, there are other ways to divide:

| What is divided | How | Problem |
|---|---|---|
| The data | Everybody has the whole model | Must fit into each card |
| The layers (pipeline) | Card 1 has layers 1 to 10, card 2 the next ten | Cards wait for each other |
| Single tables of weights (tensor) | Every card has a slice of each matrix | A lot of talking, needs very fast links |
| The memory (sharding, FSDP) | Each card keeps only a part of the weights and fetches the rest when needed | More talking |

Large language models mix all of them.

But before you buy a second machine, look at the first one. In this order: Does the card wait for data? Use more loading processes. Do you calculate with 32 bits? 16 are often enough, and nearly twice as fast. Is the batch as large as the memory allows? Only then think about more machines.

## Common mistakes

::: mistake More machines, larger batch, same learning rate
With 8 machines, people often make the batch 8 times as large. Then there are 8 times fewer steps in each round, and the model learns less with the same learning rate. A usual start is to raise the learning rate by the same factor and to begin with a warm-up. But check it, there is a limit.
:::

- **Optimising without measuring.** Use a profiler first. Mostly the time goes somewhere else than you think.
- **Forgetting the slowest one.** All wait for the last machine. One hot card slows down a thousand.
- **No checkpoints.** With a thousand cards, one of them breaks every few hours. Save the state often, and practise starting again from it.

## Try it yourself

```exercise
{"id":"size","level":1,"q":"A model has 500 million weights with 2 bytes each. The link carries 5 GB per second. How many seconds does it take to send all gradients once?","answer":0.2,"tolerance":0.005,"slips":[{"value":0.1,"say":"Two bytes for each weight: 1 GB altogether."},{"value":5,"say":"The size stands above the line, the speed below it."}],"hints":["$500$ million $\\times\\, 2$ bytes $= 1$ GB"],"solution":["$1 / 5 = 0.2$ seconds."]}
```

```exercise
{"id":"speedup","level":2,"q":"One machine needs 2 seconds for a batch, and sending all gradients once takes 0.2 seconds. How many times as fast are 4 machines? Two decimal places.","answer":2.5,"tolerance":0.02,"slips":[{"value":4,"say":"That would be true without talking."},{"value":0.8,"say":"That is the time for one step. Now divide 2 by it."}],"hints":["Calculate: $2 / 4 = 0.5$ s.","Talk: $2 \\times 0.2 \\times 3/4 = 0.3$ s."],"solution":["$2 / (0.5 + 0.3) = 2.5$ times as fast."]}
```

```exercise
{"id":"cost","level":3,"q":"A training takes 100 hours on one machine (3 dollars an hour). 8 machines are 5 times as fast. How many dollars more does the training cost with 8 machines?","answer":180,"tolerance":1,"slips":[{"value":480,"say":"That is the whole price. Subtract the 300 dollars of the single machine."},{"value":2100,"say":"The 8 machines run for only 20 hours."}],"hints":["$100 / 5 = 20$ hours with 8 machines.","$20 \\times 8 \\times 3$ dollars"],"solution":["$480 - 300 = 180$ dollars more, for 80 hours less waiting. Whether this is worth it is not a question of technology."]}
```

**A larger challenge.** Measure your own training: how many seconds does it wait for data, and how many does it calculate? Use `torch.profiler`, or simply a clock around both parts. Then improve only the larger one.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Four machines each calculate a quarter of the batch and average. How does the result differ from one machine?","options":[
  {"t":"It is less exact","why":"The mean of four equal means is the mean of the whole."},
  {"t":"Not at all, apart from rounding","ok":true,"why":"The program shows it: the same weights to twelve places."},
  {"t":"It is four times as good","why":"Only the time changes, not the result."}]},
 {"id":"q2","q":"32 machines are hardly faster than 16. What is the reason?","options":[
  {"t":"The talking now takes most of the time","ok":true,"why":"The calculating shrinks with each machine, the talking does not."},
  {"t":"The model is too good","why":"Quality has nothing to do with the speed."},
  {"t":"32 is not a good number","why":"It is a fine number. The formula shows the wall for every number."}]},
 {"id":"q3","q":"Your training is too slow. The graphics card is busy for 30% of the time. What do you do first?","options":[
  {"t":"Rent three more cards","why":"Then four cards wait for the same hard disk."},
  {"t":"Take a smaller model","why":"It would wait just as long."},
  {"t":"Find out what it is waiting for, probably the data","ok":true,"why":"70% of the time can be won for free."}]}
]
```

## Summary

- Data parallel: same model everywhere, divided data, averaged gradients. The result is the same.
- Calculating gets faster with each machine, talking does not. So there is a wall.
- If the model is too large, divide layers, tables or memory.
- Measure first. Then use one machine well. Then think about more.

## Further reading

- PyTorch, [Distributed overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html): which tool for what
- Hugging Face, [The ultra-scale playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): a whole free book about training on many cards
- Goyal and others, [Accurate, large minibatch SGD](https://arxiv.org/abs/1706.02677) (2017): the learning rate for large batches, with warm-up
