## The problem

In 2016 five researchers asked a simple question with an uncomfortable answer. A large network reads new pictures very well. Is that because it *cannot* learn nonsense? They replaced all labels by random ones, so that a cat was called “ship” and a truck was called “frog”. The network learned every one of them by heart.

You repeat this experiment on your own computer, with smaller pictures and a smaller network. Then you write down, claim by claim, what came out the same and what did not. The second list is as valuable as the first.

The paper is [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530) by Chiyuan Zhang, Samy Bengio, Moritz Hardt, Benjamin Recht and Oriol Vinyals.

## What you need

[Reading a paper](#/learn/reading-papers), [reproducing results](#/learn/reproducing-and-benchmarks), [overfitting](#/learn/overfitting) and [training in PyTorch](#/learn/pytorch-training). About three hours, one of them for reading.

## The data

The paper uses CIFAR10, with 50,000 small colour photos for training. You use the 1,797 handwritten digits that come with scikit-learn: 8 × 8 pixels, ten classes. 1,257 are for training, 540 for the test. This makes the experiment a **scaled-down reproduction**: you test whether the *pattern* appears, not whether the numbers are equal.

## What you will have at the end

A table with five levels of nonsense, three runs for each, and a page of honest comparison with the paper: which claims hold in your world, which hold only partly, and why this might be.

## Step by step

1. **Read with a pencil.** Read the abstract, Section 2 and Table 1. Write down every claim that could turn out wrong. You should find at least these four:
   - Random labels can be learned perfectly.
   - After that, new pictures are read no better than by guessing.
   - Random labels take longer, but only by a small constant factor.
   - Pictures of pure noise are learned faster than random labels.
2. **Write down what you expect** for each claim, and what result would make you say “not reproduced”. Do it before you train anything.
3. **Prepare the labels.** `spoil` replaces a chosen share by random digits. Some of them are right by luck, about one in ten.
4. **Train until every training picture is right,** and count the rounds. A fixed number of rounds would not do: the question is whether the network *can* get there.
5. **Test on pictures with true labels.** Always. Only the training labels are spoiled.
6. **Repeat with several seeds** and report the mean and the spread.
7. **Write the verdict.** For each claim one line: the paper's number, yours, and your judgement.

::: check The network has seen 1,257 pictures with random labels and gets all of them right. What did it learn about the digit 7?
Nothing. It stored 1,257 single answers, like a phone book. There was nothing to understand, because the labels had nothing to do with the pictures. That the same network *does* find the general rule when there is one is the riddle that the paper points at.
:::

## The mathematics

If a share $q$ of the labels is replaced by random digits, one tenth of them is right by luck. So the share of wrong labels is

$$
\text{wrong} = q \cdot \frac{9}{10}
$$

::: symbols
$q$ | q | the share of labels that you replace, from 0 to 1
$\frac{9}{10}$ | nine tenths | the chance that a random digit is not the true one
:::

The paper also proves that size alone is enough for learning by heart. A network with only two layers can store *any* labels for $n$ different examples if it has

$$
2n + d \ \text{ numbers}
$$

::: symbols
$n$ | n | how many training examples there are, here 1,257
$d$ | d | how many numbers describe one example, here 64 pixels
:::

For you that would be 2,578 numbers. Your network has 301,066. There is plenty of room for nonsense.

## Starter code

```starter
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

X, y = load_digits(return_X_y=True)
split = train_test_split(X / 16, y, test_size=540, random_state=0, stratify=y)
A, B = (torch.tensor(part, dtype=torch.float32) for part in split[:2])
a, b = (torch.tensor(part) for part in split[2:])

def spoil(a, share, seed):
    """A copy of the labels in which this share was replaced by random digits."""
    # your code
    return a

def network(seed, size=512):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, size), nn.ReLU(), nn.Linear(size, size), nn.ReLU(),
                         nn.Linear(size, 10))

def share_right(net, X, y):
    """Which share of the pictures gets the right answer? A number from 0 to 1."""
    # your code
    return 0.0

def fit(net, X, y, most=300):
    """Train until every training example is right, but at most this many rounds.
    Return the number of rounds."""
    # your code
    return most
```

```tests
before = a.clone()
half = spoil(a, 0.5, seed=1)
assert torch.equal(a, before), "spoil must not change the original labels"
assert torch.equal(spoil(a, 0, seed=1), a), "with share 0 nothing may change"
assert torch.equal(half, spoil(a, 0.5, seed=1)), "the same seed must give the same labels"
changed = (half != a).float().mean().item()
assert 0.40 < changed < 0.50, f"{changed:.0%} changed. About 45% should: one in ten is right by luck"

true_net = network(0)
quick = fit(true_net, A, a)
assert share_right(true_net, A, a) == 1, "train until every training picture is right"
good = share_right(true_net, B, b)
assert good > 0.95, f"with true labels, only {good:.1%} of new pictures are right"
luck_net, luck = network(0), spoil(a, 1, seed=0)
slow = fit(luck_net, A, luck)
assert share_right(luck_net, A, luck) == 1, "the random labels are not learned by heart yet"
bad = share_right(luck_net, B, b)
assert bad < 0.2, f"{bad:.0%} from random labels is too good. Is there a leak?"
assert slow > quick, "random labels should take longer"
print(f"All tests passed. New pictures: {good:.1%} after true labels, {bad:.1%} after random ones")
```

## Hints

::: hint How do I replace exactly a share of the labels?
`torch.randperm(len(a), generator=rng)[:round(share * len(a))]` gives you random row numbers without repetition. Put `torch.randint(10, (len(rows),), generator=rng)` into these rows of a *copy*.
:::
::: hint My network never reaches 100% on random labels.
Give it more time and larger steps. The solution uses SGD with a rate of 0.1 and a momentum of 0.9, in batches of 64 pictures. Check after each round and stop when all are right.
:::
::: hint Why is my accuracy after random labels 0.13 and not 0.10?
With 540 test pictures, luck alone moves the result by about 1.3 points up or down. Values between 7% and 13% are ordinary. This is why you need several seeds.
:::
::: solution One solution, once you have tried
```python One solution
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

X, y = load_digits(return_X_y=True)
split = train_test_split(X / 16, y, test_size=540, random_state=0, stratify=y)
A, B = (torch.tensor(part, dtype=torch.float32) for part in split[:2])
a, b = (torch.tensor(part) for part in split[2:])

def spoil(a, share, seed):
    """Gives this share of the pictures a random label. It may be the right one by chance."""
    rng = torch.Generator().manual_seed(seed)
    out = a.clone()
    rows = torch.randperm(len(a), generator=rng)[:round(share * len(a))]
    out[rows] = torch.randint(10, (len(rows),), generator=rng)
    return out

def network(seed, size=512):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, size), nn.ReLU(), nn.Linear(size, size), nn.ReLU(),
                         nn.Linear(size, 10))

def share_right(net, X, y):
    with torch.no_grad():
        return (net(X).argmax(1) == y).float().mean().item()

def fit(net, X, y, most=300):
    """Trains until every single training example is right. Returns the number of rounds."""
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    for epoch in range(1, most + 1):
        for rows in torch.randperm(len(X)).split(64):
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(X[rows]), y[rows]).backward()
            optimizer.step()
        if share_right(net, X, y) == 1:
            return epoch
    return most

print("numbers in the network:", sum(p.numel() for p in network(0).parameters()))
print("random  rounds until      training    new pictures")
print("labels  all is right      right       right")
for share in (0, 0.2, 0.5, 0.8, 1):
    rows = []
    for seed in range(3):
        net, labels = network(seed), spoil(a, share, seed)
        rounds = fit(net, A, labels)
        rows.append((rounds, share_right(net, A, labels), share_right(net, B, b)))
    r, t, n = (torch.tensor([row[k] for row in rows], dtype=torch.float) for k in range(3))
    print(f"{share:5.0%}  {r.mean():8.0f}  {t.mean():14.1%}  {n.mean():10.1%} (spread {n.std():.1%})")

rounds, new = [], []
for seed in range(3):
    noise = torch.rand(A.shape, generator=torch.Generator().manual_seed(seed))
    net = network(seed)
    rounds.append(fit(net, noise, a))
    new.append(share_right(net, B, b))
print(f"\npictures of pure noise with labels: all right after {sum(rounds) / 3:.0f} rounds,",
      f"new pictures {sum(new) / 3:.1%}")
```

```output
numbers in the network: 301066
random  rounds until      training    new pictures
labels  all is right      right       right
   0%        12          100.0%       97.5% (spread 0.2%)
  20%        66          100.0%       86.5% (spread 1.0%)
  50%        76          100.0%       64.1% (spread 1.7%)
  80%        80          100.0%       29.6% (spread 3.4%)
 100%        81          100.0%        9.9% (spread 1.6%)

pictures of pure noise with labels: all right after 48 rounds, new pictures 11.5%
```
:::

This is how a verdict can look:

| Claim | Paper, on CIFAR10 | Here, on digits | Verdict |
|---|---|---|---|
| Random labels are learned perfectly | 99.3% to 100% of the training pictures | 100%, in all runs | reproduced |
| Then new pictures are only guessed | 9.8% to 10.6% right | 9.9% right | reproduced |
| Longer only by a small constant factor | shown as curves | 81 rounds instead of 12, almost 7 times | direction yes, “small” is debatable |
| Noise is faster than random labels | shown as curves | 48 rounds against 81 | reproduced |

The paper's numbers in the first two rows are the smallest and the largest of five networks (its Table 1). Two of them are plain networks with one and three hidden layers, like yours.

The third row is the interesting one. A possible reason: digits are an easy task, so the true labels are learned extremely fast, and next to 12 rounds everything looks long. That is a **guess**, not a result. You could test it with a harder dataset.

Look at the middle of your table too. With half of all labels replaced, the network still reads 64% of new pictures correctly although it learned every wrong label by heart. Knowledge and nonsense fit into the same network.

## Common mistakes

- **Spoiling the test labels too.** Then nobody can tell what the network knows about real digits.
- **Drawing new random labels in every round.** The network must see the *same* wrong answer each time, or there is nothing to learn by heart.
- **Calling a different number a failure.** You changed data and network. Compare the pattern, and say clearly what you changed.
- **Hiding the row that does not fit.** A reproduction that reports only agreement is worth little.
- **Explaining without testing.** “Probably because…” is fine if you mark it as a guess.

## Take it further

- Use a network without hidden layers. How many random labels can it learn? Compare with the formula above.
- In the paper, all networks but one still learned the random labels with weight decay switched on. Add `weight_decay=0.0005` to the optimizer and see to which side yours belongs.
- Shuffle the 64 pixels of all pictures, in the same way for every picture. Predict the result first. For a plain network it should surprise you only once.
- Repeat it with 28 × 28 pictures, for example from [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), on a free machine with a graphics card.
