## What are we learning?

How to compare painters and writers fairly when there is no right answer.

After this lesson you can:

- turn votes on pairs into a ranking, and say how sure it is,
- calculate how many votes you need,
- measure how close a whole collection of pictures is to reality,
- see through the usual tricks of rankings.

## Why does it matter?

You have changed your picture generator. Is it better now? There is no right answer that you could compare with. Everybody has a taste, and one lucky picture proves nothing. Still, companies spend millions because of such decisions, and rankings of models are news. If you know how they are made, you can read them, and you can make better ones.

## The idea in plain words

There are two different questions.

**Which picture do people like better?** People are bad at giving marks. Is this a 6 or a 7? But they are good at comparing. So show two results side by side, without names, and ask: which one? From many such duels, we calculate a *strength* for everybody. Chess players get their rating this way, and so do language models in public arenas.

**Is the whole collection good?** A painter who always paints the same beautiful 3 wins many duels, and is useless. So we also compare two *crowds*: a thousand painted pictures and a thousand real ones. Are they similar on average? And are they equally varied?

::: analogy The restaurant test
Two cooks, one evening. Guests taste two plates blindfolded and choose. That tells you who cooks the better *dish*. But the owner also wants to know: does the menu change, or is it noodles every day? No single plate can answer that. For this, you have to look at the whole month.
:::

## See it happen

You are the jury. Five painters show their digits, and one of them is not a machine.

@lab arena

1. Before you vote, guess your winner: many steps, few steps, strong guidance, or real handwriting?
2. After fifteen duels, look at the rows of pictures. Which painters repeat themselves?
3. In the second part, a painter wins 55% of the duels. How many votes are needed until the ranking is right in 95 of 100 cases?

## The mathematics

Everybody gets a strength $s$. Bradley and Terry proposed in 1952:

$$
P(a \text{ beats } b) = \frac{s_a}{s_a + s_b}
$$

Then we look for the strengths that explain the votes best. Rankings usually show points instead: $400 \cdot \log_{10} s$. A lead of 400 points means: wins ten times as often as it loses.

::: symbols
$s_a$ | s a | the strength of $a$. Only the ratio of two strengths matters
$P(a \text{ beats } b)$ | | the share of the duels that $a$ wins against $b$
:::

For two crowds, each picture is first turned into a list of numbers. Then both crowds are described by their middle $\mu$ and their spread $\sigma$. For a single number, the [[frechet-distance|Fréchet distance]] is

$$
d = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2
$$

::: symbols
$\mu_1, \mu_2$ | mu | the mean of the real and of the painted crowd
$\sigma_1, \sigma_2$ | sigma | how far each crowd spreads
$d$ | d | 0 means: both crowds look the same from far away
:::

With many numbers for each picture, the spread becomes a table (the covariance). If the numbers come from a certain network called Inception, the result is the famous **FID**.

::: check A painter paints only perfect threes. Which part of the formula notices this?
Both. The middle of the crowd moves towards the threes, and the spread is far too small.
:::

## A worked example

**Votes.** A beat B in 6 of 8 duels. B beat C in 10 of 15. A and C never met.

1. A against B: 6 to 2, so $s_A / s_B = 3$.
2. B against C: 10 to 5, so $s_B / s_C = 2$.
3. So $s_A / s_C = 3 \times 2 = 6$, and we expect that A beats C in $6 / 7 = 86$% of the duels, although they have never met.
4. In points: A leads B by $400 \cdot \log_{10} 3 = 191$ points.

**Crowds.** The real pictures have a mean brightness of 10 with a spread of 3. The painted ones have 11 and 1. The distance is $1^2 + 2^2 = 5$. Most of it comes from the missing variety.

## Build it from scratch

A simulation, so that we know the truth: five painters whose strengths we set ourselves. Votes are drawn at random. How good is the ranking after 100 votes, and after 3,000?

```python From votes to a ranking
import math
import random

truth = {"A": 100, "B": 60, "C": 40, "D": -50, "E": -150}
names = list(truth)

def vote(rng):
    a, b = rng.sample(names, 2)
    p = 1 / (1 + 10 ** ((truth[b] - truth[a]) / 400))
    return (a, b) if rng.random() < p else (b, a)

def ranking(votes, rounds=50):
    strength = dict.fromkeys(names, 1.0)
    for _ in range(rounds):
        new = {}
        for me in names:
            wins, weight = 0.5, 1 / (strength[me] + 1)
            for winner, loser in votes:
                if me in (winner, loser):
                    wins += me == winner
                    weight += 1 / (strength[winner] + strength[loser])
            new[me] = wins / weight
        strength = new
    points = {n: 400 * math.log10(s) for n, s in strength.items()}
    middle = sum(points.values()) / len(points)
    return {n: p - middle for n, p in points.items()}

for number in (100, 3000):
    rng = random.Random(4)
    votes = [vote(rng) for _ in range(number)]
    points = ranking(votes)
    again = [ranking(rng.choices(votes, k=number), 15)
             for _ in range(40)]
    print(f"{number} votes      points   range     truth")
    for name in sorted(names, key=lambda n: -points[n]):
        seen = sorted(r[name] for r in again)
        print(f"   {name}{points[name]:15.0f}"
              f"{seen[2]:7.0f} to{seen[37]:5.0f}{truth[name]:7}")
```

```output
100 votes      points   range     truth
   A            107     33 to  205    100
   B             88     18 to  153     60
   C             57     17 to  126     40
   D              6    -70 to   88    -50
   E           -257   -368 to -185   -150
3000 votes      points   range     truth
   A             96     84 to  109    100
   B             70     53 to   84     60
   C             39     22 to   47     40
   D            -51    -60 to  -31    -50
   E           -155   -170 to -141   -150
```

::: lines
p = 1 / (1 + 10 ** ((truth[b] - truth[a]) / 400)) | The chance that a wins, from the difference of the points
wins, weight = 0.5, 1 / (strength[me] + 1) | Everybody starts with half a win and half a defeat against an average opponent. Otherwise, somebody who has won all of three duels would be infinitely strong
new[me] = wins / weight | The rule of Bradley and Terry: wins, divided by how many wins were to be expected for each unit of strength
again = [ranking(rng.choices(votes, k=number), 15) | The [[bootstrap]]: draw the same number of votes again and look how far the points move
:::

With 100 votes, the ranges of A, B and C overlap so widely that they could stand in any order. That the order is right here is luck. With 3,000 votes, every place is safe. That is a lot of votes for only five painters. **A place in a ranking without a range is worth little.**

## The same thing with a library

Now the crowds. We compare 800 real digits with six other collections. For the square root of a table, we use SciPy. (The votes, too, can be left to a library: Bradley and Terry’s model is a [logistic regression](#/learn/logistic-regression) in disguise.)

```python The distance between two crowds
import warnings

import numpy as np
from scipy.linalg import sqrtm
from scipy.ndimage import gaussian_filter
from sklearn.datasets import load_digits

warnings.simplefilter("ignore")
data = load_digits()
rng = np.random.default_rng(0)
order = rng.permutation(len(data.images))
first, second = data.images[order[:800]] / 16, data.images[order[800:1600]] / 16
kind = data.target[order[800:1600]]

def distance(p, q):
    p, q = p.reshape(len(p), -1), q.reshape(len(q), -1)
    a, b = np.cov(p.T), np.cov(q.T)
    middle = ((p.mean(0) - q.mean(0)) ** 2).sum()
    return middle + np.trace(a + b - 2 * sqrtm(a @ b).real)

crowds = {
    "other real digits": second,
    "slightly noisy": np.clip(second + rng.normal(0, 0.15, second.shape), 0, 1),
    "blurred": np.stack([gaussian_filter(p, 0.7) for p in second]),
    "only ones and sevens": second[np.isin(kind, (1, 7))],
    "ten digits, 80 times": np.repeat(second[:10], 80, axis=0),
    "copies of the first": first,
}
for name, crowd in crowds.items():
    print(f"{name:22}{abs(distance(first, crowd)):6.2f}")
```

```output
other real digits       0.07
slightly noisy          0.34
blurred                 1.60
only ones and sevens    2.61
ten digits, 80 times    3.46
copies of the first     0.00
```

::: lines
middle = ((p.mean(0) - q.mean(0)) ** 2).sum() | The first part of the formula, added up over all 64 points
np.trace(a + b - 2 * sqrtm(a @ b).real) | The second part. For a single number, this is exactly $(\sigma_1 - \sigma_2)^2$
"ten digits, 80 times": np.repeat(second[:10], 80, axis=0), | Every picture is perfect, but there are only ten of them
:::

Look at the last two lines. Ten perfect pictures, repeated, are punished most. No jury that sees single pictures would notice. But **copies of the real pictures get a perfect zero**. This measure cannot tell a great painter from a photocopier. So you also have to check how close each painted picture is to its nearest neighbour in the training data.

| Question | Measure |
|---|---|
| Do people like it? | duels without names |
| Does it fit the wish? | a second model reads it, or CLIP compares picture and sentence |
| Is the collection as varied as reality? | Fréchet distance |
| Is it copied? | nearest neighbour in the training data |

For texts, it is the same: duels for taste, [checks against the source](#/learn/evaluating-answers) for the truth.

## Common mistakes

::: mistake “Our model has 12 points more, so it is better”
If both ranges are 30 points wide, this is luck. And there is a trick: whoever sends 27 versions into an arena and publishes only the best one, gets a better place without a better model. A study in 2025 showed that this really happened.
:::

- **Showing the names.** People prefer what they know. Hide the names, and change the sides at random.
- **Long answers win.** Juries like length, lists and bold letters. Some arenas now calculate this influence and take it out.
- **Distances from too few pictures.** With 100 pictures, the Fréchet distance is far too large and jumps around. Always use the same, large number, usually thousands.
- **One number for everything.** A model can lead the ranking and be the worst for *your* task.

## Try it yourself

```exercise
{"id":"points","level":1,"q":"Painter A has 1,200 points, painter B has 1,000. How likely does A win a duel? Use $1 / (1 + 10^{-d/400})$ with the lead $d$. Give a decimal number.","answer":0.76,"tolerance":0.005,"slips":[{"value":0.24,"say":"That is the chance of B."},{"value":0.545,"say":"Do not divide the points by each other. Only the difference counts."}],"hints":["$d = 200$, so $10^{-0.5} = 0.316$"],"solution":["$1 / 1.316 = 0.76$"]}
```

```exercise
{"id":"frechet-one","level":2,"q":"Real pictures have a mean brightness of 5 with a spread of 3. The painted ones have a mean of 7 and a spread of 2. How large is the Fréchet distance?","answer":5,"tolerance":0.01,"slips":[{"value":3,"say":"Square both differences before you add them."},{"value":4,"say":"You forgot the difference of the spreads."}],"hints":["$(5 - 7)^2$ and $(3 - 2)^2$"],"solution":["$4 + 1 = 5$"]}
```

```exercise
{"id":"votes","level":3,"q":"After $n$ duels between two equally good painters, the share of wins moves around 50% with a standard error of $0.5 / \\sqrt{n}$. How many duels are needed so that a true share of 55% lies two standard errors above 50%?","answer":400,"tolerance":2,"slips":[{"value":100,"say":"That gives only one standard error."},{"value":20,"say":"That is $\\sqrt{n}$. Square it."}],"hints":["$2 \\times 0.5 / \\sqrt{n} = 0.05$","$\\sqrt{n} = 20$"],"solution":["$\\sqrt{n} = 1 / 0.05 = 20$, so $n = 400$ duels for a single pair of painters."]}
```

**A larger challenge.** Ask three friends to vote on the same 30 pairs. How often do they agree with each other? If two people agree in only 70% of the cases, what does that mean for the best result that any automatic judge can reach?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why do we let people compare two results instead of giving marks?","options":[
  {"t":"Because comparing is faster to type","why":"The time is not the reason."},
  {"t":"Because marks cannot be averaged","why":"They can, but everybody uses the scale differently."},
  {"t":"Because people are much more reliable at comparing than at giving marks","ok":true,"why":"“Better than” means nearly the same for everybody. “A 7” does not."}]},
 {"id":"q2","q":"A generator has the Fréchet distance 0.0 to the training pictures. What do you suspect?","options":[
  {"t":"It copies the training pictures","ok":true,"why":"New real pictures already have a small distance. A perfect zero is suspicious."},
  {"t":"It is the best painter of all times","why":"A crowd of new pictures is never exactly like another crowd."},
  {"t":"It always paints the same picture","why":"Then the distance would be large, because the variety is missing."}]},
 {"id":"q3","q":"Model X is in place 3 with 1,310 points (range 1,295 to 1,325), model Y in place 5 with 1,302 (1,288 to 1,316). What do you conclude?","options":[
  {"t":"X is clearly better","why":"The ranges overlap almost completely."},
  {"t":"The two cannot be told apart with these votes","ok":true,"why":"So choose by price, speed, and a test with your own task."},
  {"t":"Y will overtake X soon","why":"The ranking says nothing about the future."}]}
]
```

## Summary

- Duels without names, plus the model of Bradley and Terry, give a ranking.
- Always show the range. Small leads need thousands of votes.
- The Fréchet distance compares whole crowds and notices missing variety.
- It does not notice copies. No single number tells the whole story.

## Further reading

- Chiang and others, [Chatbot Arena](https://arxiv.org/abs/2403.04132) (2024): how the best-known ranking of language models is calculated
- Singh and others, [The leaderboard illusion](https://arxiv.org/abs/2504.20879) (2025): what can go wrong with it
- Heusel and others, [GANs trained by a two time-scale update rule](https://arxiv.org/abs/1706.08500) (2017): the paper that introduced the FID
