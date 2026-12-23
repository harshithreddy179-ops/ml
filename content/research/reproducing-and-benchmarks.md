## What are we learning?

How to rebuild somebody else’s result, and why rankings that everybody looks at slowly lose their meaning.

After this lesson you can:

- plan the reproduction of a paper in small, checkable steps,
- say when a result counts as confirmed,
- explain how a leaderboard can be beaten without a better model,
- write honestly about the limits of your own work.

## Why does it matter?

There is no better exercise than rebuilding a paper. Reading alone gives you the feeling of having understood. Building shows whether you have. Along the way you learn everything that papers leave out: the start weights, the warm-up, the order of two lines. It is also a service to others. Many published results could not be repeated when somebody tried. And there is hardly a better piece for your [portfolio](#/learn/portfolio) than an honest reproduction.

## The idea in plain words

Three words are often mixed up. **Repeat**: the same people do the same again and get the same. **Reproduce**: others take the same data and method and get the same. **Replicate**: others ask the same question with new data and come to the same conclusion. Each step is harder, and worth more.

A [[benchmark|benchmark]] is a common test on which all methods are compared. Benchmarks have moved the field forward a lot. ImageNet, for example, made it visible in 2012 that deep networks had taken the lead. But a benchmark wears out. When thousands of people look at the same hidden test again and again, a little of it leaks out with every score. In the end, the methods fit the **test**, and no longer the task. There is an old sentence for this: when a measure becomes a target, it stops being a good measure (Goodhart’s law).

::: analogy The exam that never changes
A school uses the same exam for twenty years. In the first year, the marks show who understands mathematics. In the twentieth, everybody knows what will be asked. The marks are better than ever. What do they still tell you?
:::

## See it happen

@lab climb

1. Send in 300 entries. No entry contains a model, only coin tosses. How high does the public score climb?
2. Open the sealed part. What is the “model” worth?
3. Repeat it with 4,000 public questions. Why does the trick work less well now?

## The mathematics

A single random entry on $n$ yes-or-no questions gets about half of them right, give or take $\frac{1}{2\sqrt n}$. If you keep the entries that were lucky, and let them vote, each one adds a little knowledge about the hidden answers. After $k$ kept entries, the public score has climbed to about

$$
\text{score} \approx \Phi\!\left( \sqrt{\frac{2k}{\pi n}} \right)
$$

::: symbols
$n$ | n | the number of public questions
$k$ | k | how many lucky entries take part in the vote
$\Phi$ | capital phi | the share of a bell curve that lies left of a point. At 0 it is one half
$\pi$ | pi | 3.14
:::

You do not have to remember the formula. Only this: many entries $k$ push the score up, many questions $n$ hold against it. On the sealed part, the score stays at one half, always.

::: check Why does the vote know nothing about the sealed part?
Because the choice was made by the public score only. The coins were tossed independently for each question. Luck on question 5 says nothing about question 2,000.
:::

## A worked example

You want to reproduce a paper that reports 92.0%. A good plan looks like this:

1. **Choose the smallest claim** that carries the paper. Not all six tables. One row.
2. **First the rival.** Rebuild the simple method from the same table. If you do not get *its* number, then your data or your test is different, and not the new idea.
3. **Make it overfit.** Can your network learn 20 examples by heart? If not, there is a mistake in it.
4. **Compare the small numbers**: number of weights, size of each layer, loss at the start.
5. **Several seeds.** You get 91.1, 92.3, 91.6, 92.4 and 91.4, a mean of 91.8 and a spread of 0.6. The 92.0 of the paper lies inside. Confirmed.
6. **Write down every decision** that the paper did not mention.

If you get 88%, this is a result as well. Ask the authors politely, show what you tried, and look for your own mistakes first.

## Build it from scratch

This program climbs a leaderboard without any model, with nothing but coins and a memory for luck. Avrim Blum and Moritz Hardt described the trick in 2015.

```python Climbing with coin tosses
import random

rng = random.Random(0)
PUBLIC, SECRET = 1000, 4000
truth = [rng.randint(0, 1) for _ in range(PUBLIC + SECRET)]

def score(guess, start, end):
    return sum(g == t for g, t in zip(guess[start:end], truth[start:end])) / (end - start)

print("entries  public  secret")
votes, kept = [0] * len(truth), 0
for entry in range(1, 1001):
    guess = [rng.randint(0, 1) for _ in truth]        # no model, no data, only coins
    if score(guess, 0, PUBLIC) > 0.5:                 # but the leaderboard tells us something
        kept += 1
        votes = [v + (1 if g else -1) for v, g in zip(votes, guess)]
    if entry in (1, 10, 100, 300, 1000):
        team = [int(v > 0) for v in votes]
        print(f"{entry:7}  {score(team, 0, PUBLIC):6.1%}  {score(team, PUBLIC, PUBLIC + SECRET):6.1%}")
```

```output
entries  public  secret
      1   50.3%   49.7%
     10   51.0%   49.9%
    100   54.1%   49.8%
    300   61.7%   51.1%
   1000   71.7%   49.5%
```

::: lines
guess = [rng.randint(0, 1) for _ in truth] | One entry: a coin for each question. It knows nothing
if score(guess, 0, PUBLIC) > 0.5: | The leaderboard says “a bit better than half”. This tiny hint is all we need
votes = [v + (1 if g else -1) | Lucky entries may vote
team = [int(v > 0) for v in votes] | The majority decides. This is the “model” that we send in
:::

71.7% in public, 49.5% in secret. Real teams do not cheat like this. But whoever sends in a small change every day and keeps what helps does the same thing, more slowly and without noticing.

## The same thing with a library

For your own reproduction, chance has to be under control. In PyTorch, it hides in several places: start weights, dropout, the order of the examples.

```python What can be repeated, and what cannot
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def experiment(seed):
    """Everything that is left to chance hangs on this one number."""
    torch.manual_seed(seed)                      # start weights, dropout
    order = torch.Generator().manual_seed(seed)  # the order of the examples
    X = torch.randn(400, 10, generator=torch.Generator().manual_seed(0))
    y = (X[:, 0] * X[:, 1] > 0).long()           # the data stays the same for all seeds
    net = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 2))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(15):
        for a, b in DataLoader(TensorDataset(X[:300], y[:300]), 32, shuffle=True, generator=order):
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(a), b).backward()
            optimizer.step()
    net.eval()
    return (net(X[300:]).argmax(1) == y[300:]).float().mean().item()

torch.use_deterministic_algorithms(True)         # complain if something cannot be repeated
print("the same seed twice:", experiment(1) == experiment(1))
scores = torch.tensor([experiment(seed) for seed in range(8)]) * 100
print("eight seeds:", scores.round().int().tolist())
low, high = scores.mean() - 2 * scores.std(), scores.mean() + 2 * scores.std()
print(f"a reproduction between {low:.0f}% and {high:.0f}% would agree with us")
```

```output
the same seed twice: True
eight seeds: [94, 90, 90, 90, 91, 92, 94, 91]
a reproduction between 88% and 95% would agree with us
```

::: lines
torch.manual_seed(seed) # start weights, dropout | One line for almost everything that is random
order = torch.Generator().manual_seed(seed) # the order of the examples | The loader gets its own source of chance, so that nothing else can disturb it
torch.use_deterministic_algorithms(True) | Some operations on graphics cards are not repeatable. With this line, PyTorch complains and does not stay silent
low, high = scores.mean() - 2 * scores.std(), scores.mean() + 2 * scores.std() | Where would we expect a single run of somebody else?
:::

The same seed gives the same result, down to the last digit, on the same computer with the same versions. Other seeds give between 90% and 94%. So if somebody rebuilds this and gets 91%, they have confirmed it. If somebody writes “we reach 94%”, they have reported their luckiest run.

And your own limits? Each good report has a section with them. It is not a confession. It says where the result holds: *We tested on one dataset with 300 examples. The gap was 0.4 points and disappeared with three times as much data. We did not try larger networks.*

## Common mistakes

::: mistake Starting with the full model
You build everything at once, train for a day and get 61% in place of 92%. Where is the mistake? It could be anywhere. Go in steps that you can check: first the data, then the rival, then the smallest version of the idea.
:::

- **Comparing with a number from another paper.** Another split, another preparation. Run the rival yourself.
- **Test data in the training data.** For language models it is hard to exclude that the test was on some web page that they have read. Prefer tests that are younger than the model, or make your own.
- **One number for everything.** A benchmark says how good a method is at the benchmark. For your task, build a small test of your own.

## Try it yourself

```exercise
{"id":"range","level":1,"q":"Your five runs have a mean of 91.8% and a standard deviation of 0.6. What is the lowest single result, in percent, that you would still count as normal (two standard deviations)?","answer":90.6,"tolerance":0.05,"slips":[{"value":91.2,"say":"That is one standard deviation. Take two."},{"value":93,"say":"That is the upper end."}],"hints":["$91.8 - 2 \\times 0.6$"],"solution":["$91.8 - 1.2 = 90.6$%."]}
```

```exercise
{"id":"lucky","level":2,"q":"A leaderboard has 2,500 yes-or-no questions. One random entry gets about 50% right. How many percentage points up or down is one standard deviation?","answer":1,"tolerance":0.02,"slips":[{"value":0.01,"say":"Right as a share. In percentage points it is one hundred times as much."},{"value":2,"say":"The formula has a 2 below the line: 1 / (2 · 50)."}],"hints":["$\\frac{1}{2\\sqrt{n}}$ with $\\sqrt{2500} = 50$."],"solution":["$1 / 100 = 0.01$, that is $1$ percentage point. So pure luck easily gives 51% or 52%."]}
```

```exercise
{"id":"overlap","level":3,"q":"A test of 400 questions is found to contain 60 that were in the training data. The model gets 90% of all 400 right, and all of the 60. How many percent does it get right on the other questions? One decimal place.","answer":88.2,"tolerance":0.1,"slips":[{"value":75,"say":"300 right answers are correct, but divide them by the 340 clean questions, not by 400."},{"value":90,"say":"The 60 known questions pushed the number up. Take them out."}],"hints":["Right altogether: 360. Of these, 60 were known.","300 of 340."],"solution":["$300 / 340 = 0.882$, so $88.2$%. The honest number is lower than the reported one."]}
```

**A larger challenge.** The project [Reproduce a published paper](#/projects/reproduce-a-paper) leads you through all steps with a famous and small one.

## Check your understanding

```quiz
[
 {"id":"q1","q":"You rebuild a paper. What do you build first?","options":[
  {"t":"The new idea in full size","why":"If the number is wrong, you will not know where to look."},
  {"t":"The simple rival from the same table","ok":true,"why":"If you get its number, your data and your test are right. Now the new idea can come."},
  {"t":"The pictures of the paper","why":"They are nice, but they check nothing."}]},
 {"id":"q2","q":"A team improves its public score with every one of 400 entries. The sealed score does not move. What has happened?","options":[
  {"t":"They have fitted the public questions","ok":true,"why":"Each score gave away a little. With 400 of them, that is a lot."},
  {"t":"The sealed questions are unfair","why":"They come from the same source. Only nobody could look at them."},
  {"t":"The model needs more training","why":"More training on the same signal makes it worse."}]},
 {"id":"q3","q":"Your reproduction reaches 91.1%, the paper says 92.0%. Your runs spread by 0.6. What do you write?","options":[
  {"t":"The paper is wrong","why":"The gap is one and a half times the spread. That is not remarkable."},
  {"t":"Nothing, it was a failure","why":"This agreement is a valuable result."},
  {"t":"The result is confirmed within the usual spread, with a list of all decisions the paper left open","ok":true,"why":"This is honest, and helps everybody who comes after you."}]}
]
```

## Summary

- Rebuild in steps: data, rival, smallest version, then the full idea.
- A result is confirmed if it lies within the spread of several runs.
- Each look at a hidden test uses up a little of it. Old benchmarks flatter.
- Say openly where your result holds, and where you have not looked.

## Further reading

- Blum and Hardt, [The ladder: a reliable leaderboard for machine learning competitions](https://arxiv.org/abs/1502.04585) (2015): the trick, and a remedy
- Pineau and others, [Improving reproducibility in machine learning research](https://jmlr.org/papers/v22/20-303.html) (2021): with a checklist that conferences use
- Recht and others, [Do ImageNet classifiers generalize to ImageNet?](https://arxiv.org/abs/1902.10811) (2019): what happens when somebody builds the test anew
