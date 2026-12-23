## The problem

Many training recipes begin gently: the learning rate climbs from nearly zero to its full value and only then stays there. This is called **warm-up** of the [[learning-rate|learning rate]]. Everybody does it. But does it *help*?

You will find a clear yes. Then you will repeat the comparison more fairly, and the yes will disappear. In this project the result is less important than the moment in which you notice why both answers are right.

## What you need

[Designing experiments](#/learn/designing-experiments), [comparing two models](#/learn/comparing-models), [optimizers](#/learn/optimizers) and [training in PyTorch](#/learn/pytorch-training). About three hours.

## The data

The 1,797 handwritten digits of scikit-learn, 8 × 8 pixels each. They are split into three parts with different jobs: 1,000 for learning, 397 for choosing the learning rate, 400 for the final comparison.

## What you will have at the end

A small study with a plan written beforehand, the same budget for both sides, 20 fresh repetitions, and one sentence that says exactly what was shown, and for which situation.

## Step by step

1. **Write the plan first,** in a text file with today's date:
   - the question: does warm-up raise the accuracy after 200 steps?
   - the only thing that changes: 40 steps of warm-up, or none
   - what stays the same: network, data, Adam, 200 steps, seeds
   - what decides: the mean difference on the test part, with a 95% interval
2. **Build `rate_at`** and draw it once. A warm-up that is wrong by one step is hard to see later.
3. **First comparison: the same rate for both.** Take 0.02 and 20 seeds. Write down your conclusion before you go on.
4. **Now think like a critic.** Who chose 0.02? Would you use this rate if you trained *without* warm-up?
5. **Give both sides the same search:** the same five rates, the same five seeds, judged on the part for choosing.
6. **Second comparison: each side with its own best rate,** on 20 *new* seeds and on the test part, which nobody has touched yet.
7. **Write the conclusion** in one sentence that somebody could disagree with.

::: check Warm-up wins clearly at 0.02 and does not win when each side has its best rate. Which comparison is the right one?
Both, for different questions. The first says: with a rate that is too high, warm-up prevents accidents. The second says: once the rate is chosen well, you cannot see an advantage here. The mistake would be to do only the first and to write “warm-up improves the accuracy by 7 points”.
:::

## The mathematics

The warm-up is a straight line that ends at the full rate:

$$
\eta_t = \eta \cdot \min\left(1,\ \frac{t+1}{w}\right)
$$

::: symbols
$\eta_t$ | eta t | the learning rate used in step t
$\eta$ | eta | the full rate
$t$ | t | the number of the step. The first one is 0
$w$ | w | how many steps the warm-up takes, here 40
$\min$ | the smaller of both | so that the rate stops climbing at $\eta$
:::

Both sides use the same seeds, so they start with the same weights and see the same pictures. You can therefore look at the 20 *differences* and not at two separate heaps of numbers:

$$
\bar d \pm 2.093 \cdot \frac{s_d}{\sqrt{20}}
$$

::: symbols
$\bar d$ | d bar | the mean of the 20 differences, with warm-up minus without
$s_d$ | s d | the standard deviation of the differences
$2.093$ | 2.093 | belongs to 95% certainty and 20 pairs, from the table of Student's t
:::

If the interval contains 0, the experiment has not shown a difference. It has also not shown that there is none.

## Starter code

```starter
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(2)
X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
order = train_test_split(range(len(X)), test_size=797, random_state=0, stratify=y)
LEARN, rest = torch.tensor(order[0]), torch.tensor(order[1])
CHOOSE, TEST = rest[:397], rest[397:]
STEPS, WARM = 200, 40
RATES = [0.001, 0.003, 0.01, 0.02, 0.03]

def network(seed):
    torch.manual_seed(seed)
    layers = [nn.Linear(64, 64), nn.ReLU()]
    for _ in range(5):
        layers += [nn.Linear(64, 64), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(64, 10))

def rate_at(step, top, warm):
    """The learning rate for this step. The first step has the number 0.
    With warm = 0 there is no warm-up."""
    # your code
    return top

def run(seed, top, warm, exam):
    """Train network(seed) with Adam for STEPS steps, 64 random pictures from LEARN each.
    Return the percentage of right answers on the rows in exam."""
    # your code
    return 0.0

def best_rate(warm, seeds=range(5)):
    """Try every rate with these seeds, judge on CHOOSE. Return the best rate and all means."""
    # your code
    return RATES[0], {}

def interval(with_warm, without):
    """Two lists of 20 results with the same seeds. Return mean, low and high of the difference."""
    # your code
    return 0.0, 0.0, 0.0
```

```tests
climb = [rate_at(step, 0.02, 40) for step in range(60)]
assert abs(climb[0] - 0.0005) < 1e-9, "the first of 40 steps should use 1/40 of the full rate"
assert abs(climb[39] - 0.02) < 1e-9 and climb[59] == climb[39], "full rate from step 39 on"
assert all(p <= q for p, q in zip(climb, climb[1:])), "the rate must never fall"
assert rate_at(0, 0.02, 0) == 0.02, "without warm-up: the full rate from the first step"

assert not set(LEARN.tolist()) & set(rest.tolist()), "exam pictures among the training pictures"
one = run(0, 0.003, 0, TEST)
assert one == run(0, 0.003, 0, TEST), "the same seed must give the same result"
assert one != run(1, 0.003, 0, TEST), "another seed should give another result"
assert 70 < one < 98, f"{one:.1f}% is not what this network usually reaches"
assert run(0, 0.02, 40, TEST) != run(0, 0.02, 0, TEST), "warm-up changes nothing. Is it used?"

mean, low, high = interval([90.0, 92.0] * 10, [89.0, 90.0] * 10)
assert abs(mean - 1.5) < 1e-6, "the mean of the differences should be 1.5"
assert abs((high - low) / 2 - 2.093 * 0.51299 / 20 ** 0.5) < 1e-3, "check the width of the interval"
top, table = best_rate(0, seeds=range(1))
assert set(table) == set(RATES) and table[top] == max(table.values()), "try every rate, take the best"
print(f"All tests passed. One run at 0.003: {one:.1f}%. Best rate with one seed: {top}")
```

## Hints

::: hint How do I change the learning rate while Adam is running?
An optimizer keeps its settings in groups. Before each step: `for group in optimizer.param_groups: group["lr"] = rate_at(step, top, warm)`.
:::
::: hint How do I make sure that both sides see the same pictures?
Make your own dice from the seed: `dice = torch.Generator().manual_seed(seed)`, and draw each batch with `torch.randint(len(LEARN), (64,), generator=dice)`. Nothing else may use these dice.
:::
::: hint My interval is a little too wide or too narrow.
Use the standard deviation of a *sample*, which divides by 19 and not by 20. `d.std()` in PyTorch does this. In NumPy you need `d.std(ddof=1)`.
:::
::: solution One solution, once you have tried
```python One solution
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(2)
X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
order = train_test_split(range(len(X)), test_size=797, random_state=0, stratify=y)
LEARN, rest = torch.tensor(order[0]), torch.tensor(order[1])
CHOOSE, TEST = rest[:397], rest[397:]
STEPS, WARM = 200, 40
RATES = [0.001, 0.003, 0.01, 0.02, 0.03]

def rate_at(step, top, warm):
    """Climbs in a straight line to top during the first warm steps, then stays there."""
    return top * min(1, (step + 1) / warm) if warm else top

def network(seed):
    torch.manual_seed(seed)
    layers = [nn.Linear(64, 64), nn.ReLU()]
    for _ in range(5):
        layers += [nn.Linear(64, 64), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(64, 10))

def run(seed, top, warm, exam):
    net = network(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=top)
    dice = torch.Generator().manual_seed(seed)
    for step in range(STEPS):
        for group in optimizer.param_groups:
            group["lr"] = rate_at(step, top, warm)
        rows = LEARN[torch.randint(len(LEARN), (64,), generator=dice)]
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(X[rows]), y[rows]).backward()
        optimizer.step()
    with torch.no_grad():
        return (net(X[exam]).argmax(1) == y[exam]).float().mean().item() * 100

def best_rate(warm, seeds=range(5)):
    """The same search for both sides: same rates, same seeds, same exam."""
    table = {top: sum(run(s, top, warm, CHOOSE) for s in seeds) / len(seeds) for top in RATES}
    return max(table, key=table.get), table

def interval(with_warm, without):
    """Mean difference and its 95% interval, from pairs with the same seed."""
    d = torch.tensor(with_warm) - torch.tensor(without)
    half = 2.093 * d.std().item() / len(d) ** 0.5     # 2.093 belongs to 20 pairs
    return d.mean().item(), d.mean().item() - half, d.mean().item() + half

if __name__ == "__main__":
    best_w, table_w = best_rate(WARM)
    best_o, table_o = best_rate(0)
    print("choosing the rate       without    with warm-up")
    for top in RATES:
        print(f"  {top:<18} {table_o[top]:8.1f} {table_w[top]:12.1f}")
    print(f"  best: {best_o} without, {best_w} with\n")
    for name, w_rate, o_rate in [("both at 0.02", 0.02, 0.02), ("each at its best", best_w, best_o)]:
        w = [run(seed, w_rate, WARM, TEST) for seed in range(100, 120)]
        o = [run(seed, o_rate, 0, TEST) for seed in range(100, 120)]
        mean, low, high = interval(w, o)
        print(f"{name}: 20 new seeds")
        print(f"  without {sum(o) / 20:.1f} (worst {min(o):.1f}), with {sum(w) / 20:.1f} (worst {min(w):.1f})")
        print(f"  difference {mean:+.1f} points, 95% interval {low:+.1f} to {high:+.1f}")
```

```output
choosing the rate       without    with warm-up
  0.001                  83.8         82.4
  0.003                  89.1         88.9
  0.01                   92.5         91.3
  0.02                   73.6         92.0
  0.03                   73.2         82.0
  best: 0.01 without, 0.02 with

both at 0.02: 20 new seeds
  without 82.4 (worst 53.8), with 89.5 (worst 82.5)
  difference +7.1 points, 95% interval +2.4 to +11.8
each at its best: 20 new seeds
  without 89.9 (worst 83.5), with 89.5 (worst 82.5)
  difference -0.4 points, 95% interval -2.7 to +1.8
```
:::

Here is an honest conclusion: *“For a network with seven layers, Adam and 200 steps on small digits, 40 steps of warm-up made a learning rate of 0.02 much safer (+7.1 points, 95% interval 2.4 to 11.8). When each side used its own best rate, we saw no advantage (−0.4 points, −2.7 to +1.8).”*

Look at the interval of the second comparison again. It still allows an advantage of 1.8 points or a loss of 2.7. For most uses, that is a lot. The study has not proved that warm-up is useless. It has shown that you would need more seeds to see an effect of one point.

Look at the search too. Without warm-up, 0.01 looked like 92.5 with five seeds. With 20 new seeds and new pictures it was 89.9. The winner of a search nearly always looks better than it is, because it was also the luckiest. This is why the final comparison needs fresh seeds and fresh pictures.

## Common mistakes

- **Tuning only your favourite.** This is the most common reason why new tricks shine in papers and disappear in practice.
- **Judging with the pictures that chose the rate.** The winner is then partly the luckiest.
- **Stopping when the result is pleasant.** Decide the number of seeds before you begin.
- **“No difference shown” turned into “there is no difference”.** Always report the interval.
- **Speaking for the whole world.** You tested one small network. Large language models with large batches are another situation, and warm-up is common there for good reasons.

## Take it further

- How many seeds would you need to see a difference of one point? Use the spread that you measured.
- Try SGD with momentum in place of Adam, or a network with twelve layers. Write your expectation down first.
- Let the rate also *fall* towards the end. Is the combination better than each part?
- Read [On the Adequacy of Untuned Warmup for Adaptive Optimization](https://arxiv.org/abs/1910.04209), which asks how long a warm-up for Adam should be. What does it recommend, and does this fit your network?
