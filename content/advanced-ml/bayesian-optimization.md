## What are we learning?

How to search for good settings when each try is expensive, by letting everything seen so far decide where to look next. This is [[bayesian-optimization|Bayesian optimization]].

After this lesson you can:

- explain how a search can weigh “this looks good” against “I know nothing about this place”,
- compute which of two candidate settings is more promising,
- run such a search with a library, and say when it is not worth the trouble.

## Why does it matter?

Training a small tree takes a second, so you can afford to be wasteful. Training a large network can take a day and cost real money. Then you get perhaps twenty tries. Grid and random search spend the twentieth try exactly as blindly as the first.

The same method is used far outside machine learning, for example to choose the next experiment in a chemistry laboratory.

## The idea in plain words

Imagine drilling for water in a large field. Each hole is expensive. After five holes you do not drill the sixth at a random spot. You think:

- Near the wet hole there is probably more water. **Use what you know.**
- That far corner has never been tested. It could be anything. **Find out more.**

Bayesian optimization does precisely this, with numbers. It repeats three steps:

1. From all tries so far, make a **guess of the whole landscape**, and for each place a measure of **doubt**. The doubt is small next to a try and large far away from all of them.
2. For every place, compute how much improvement you may expect there. A good guess helps, and so does large doubt.
3. Try the place with the highest value. Then go back to step 1.

::: analogy Choosing a restaurant in a new city
Your favourite so far is good, so the street around it may be worth a look. But there is a whole district you have never visited. If you only ever play it safe, you never discover it. If you only explore, you eat badly every night. The method finds a sensible middle.
:::

::: check After twenty tries, a place has a mediocre guess and almost no doubt. Will the search go there?
No. It is quite sure that nothing better is waiting there. A place is worth a try only if it could plausibly beat the best result so far.
:::

## See it happen

@lab tuning {"way":"bayes","land":"ridge"}

1. Press **Spend one try** four times. These first tries are random, because the search knows nothing yet.
2. From the fifth on, watch the blue shading. It is the search’s own guess of the landscape. The ring marks the newest try.
3. Spend the rest. Then run **Random** and **Grid** with the same budget and compare the curves.
4. Press **New luck** and repeat. Does the clever search win every single time?

## The mathematics

For a setting $x$, the guess is a [[normal-distribution|normal distribution]]: the score will probably be near $\mu$, give or take $\sigma$. The best score found so far is $s^*$. The **expected improvement** is the average amount by which a try at $x$ would beat $s^*$, counting every failure as zero:

$$
\text{EI}(x) = (\mu - s^*)\,\Phi(u) + \sigma\,\varphi(u), \qquad u = \frac{\mu - s^*}{\sigma}
$$

::: symbols
$\mu$ | mu | the guessed score at this place
$\sigma$ | sigma | the doubt: how far off the guess might be
$s^*$ | s star | the best score measured so far
$u$ | u | how many units of doubt the guess lies above the best. Negative means below
$\Phi(u)$ | capital phi of u | the chance that a standard normal number is below $u$. Here: the chance of beating $s^*$
$\varphi(u)$ | small phi of u | the height of the bell curve at $u$
:::

Read the two parts. The first grows when the guess is good. The second grows with the doubt. That is the balance between using and exploring, in a single number.

**Where do $\mu$ and $\sigma$ come from?** Usually from a [[gaussian-process|Gaussian process]]. Its one assumption: settings that lie close together get similar scores. How similar is measured by a closeness that falls from 1 to 0 with the distance:

$$
k(x, x') = \exp\!\left(-\frac{(x - x')^2}{2\ell^2}\right)
$$

::: symbols
$k(x, x')$ | k of x and x prime | the closeness of two settings: 1 at the same place, almost 0 when they are far apart
$x, x'$ | x, x prime | two settings
$\ell$ | l | the reach. Within about this distance, one try says something about its neighbours
:::

The guess at a new place is a weighted average of the measured scores, in which close tries count most. The doubt is small if there is a close try, and large if there is none.

## A worked example

The best score so far is $s^* = 0.85$. Two candidates:

| | Guess $\mu$ | Doubt $\sigma$ | $u$ | $\Phi(u)$ | $\varphi(u)$ |
|---|---|---|---|---|---|
| A, close to the best | 0.84 | 0.01 | −1.0 | 0.159 | 0.242 |
| B, hardly explored | 0.82 | 0.05 | −0.6 | 0.274 | 0.333 |

- A: $-0.01 \times 0.159 + 0.01 \times 0.242 = 0.0008$.
- B: $-0.03 \times 0.274 + 0.05 \times 0.333 = 0.0084$.

B has the lower guess, yet it promises ten times as much improvement. The large doubt leaves room for a pleasant surprise.

## Build it from scratch

One dial between 0 and 1, a landscape with two hills, three tries to begin with and seven more to spend.

```python A search that learns from its tries
import numpy as np
from scipy.stats import norm

def score(x):                                     # the hidden landscape, with its top at 0.72
    return 0.80 + 0.10 * np.exp(-((x - 0.72) / 0.10)**2) + 0.06 * np.exp(-((x - 0.25) / 0.12)**2)

def closeness(a, b, reach=0.12):
    return np.exp(-0.5 * ((a[:, None] - b[None]) / reach)**2)

def believe(tried, scores, places):               # guess and doubt at every place
    middle, spread = scores.mean(), scores.std()
    K = closeness(tried, tried) + 1e-4 * np.eye(len(tried))
    k = closeness(places, tried)
    guess = middle + spread * k @ np.linalg.solve(K, (scores - middle) / spread)
    left = 1 - np.sum(k * np.linalg.solve(K, k.T).T, axis=1)
    return guess, spread * np.sqrt(np.maximum(left, 1e-12))

places = np.linspace(0, 1, 201)
tried = np.array([0.1, 0.5, 0.9])
scores = score(tried)
for step in range(7):
    guess, doubt = believe(tried, scores, places)
    u = (guess - scores.max()) / doubt
    gain = (guess - scores.max()) * norm.cdf(u) + doubt * norm.pdf(u)
    x = places[np.argmax(gain)]
    tried, scores = np.append(tried, x), np.append(scores, score(x))
    print(f"try {step + 4}: x = {x:.3f}, score {scores[-1]:.4f}, best so far {scores.max():.4f}")

rng = np.random.default_rng(0)
print(f"ten random tries reach {np.mean([score(rng.random(10)).max() for _ in range(2000)]):.4f} on average")
```

```output
try 4: x = 0.015, score 0.8013, best so far 0.8126
try 5: x = 0.170, score 0.8385, best so far 0.8385
try 6: x = 0.245, score 0.8599, best so far 0.8599
try 7: x = 0.270, score 0.8584, best so far 0.8599
try 8: x = 0.695, score 0.8939, best so far 0.8939
try 9: x = 0.725, score 0.8998, best so far 0.8998
try 10: x = 0.730, score 0.8990, best so far 0.8998
ten random tries reach 0.8823 on average
```

::: lines
def score … return | The hidden landscape. A real search would train a model here, which could take hours
def closeness … return | The formula from above, for all pairs at once
middle, spread = | Bring the scores to a common scale first, so that the formulas work for any kind of score
K = … k = | How close the tries are to each other, and how close each place is to each try. The tiny addition keeps the calculation stable
guess = | The weighted average of the measured scores
left = … return | The share of doubt that is left. Next to a try it is close to 0, far from all tries close to 1
u = … gain = | The expected improvement at all 201 places
x = … tried, scores = | Go to the most promising place, measure, and remember the result
rng = … print(f"ten | For comparison: what ten random tries find, averaged over 2,000 repetitions
:::

Follow the numbers. First it climbs the small hill on the left. When nothing better is left there, the doubt on the other side wins, and it jumps to the right hill and finds the top.

## The same thing with a library

[Optuna](https://optuna.org) is a popular free library for this. Its default method, called TPE, answers the same question in another way: it compares the settings of the good tries with those of the bad ones. We use it on the customers from the last lesson.

```python Thirty tries with Optuna
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/churn.csv")
X = df.drop(columns=["left", "cancellation_call"])
X = X.astype({"contract": "category", "pays_automatically": "category"})
X_train, X_test, y_train, y_test = train_test_split(X, df["left"], stratify=df["left"], random_state=0)

def one_try(trial):
    model = HistGradientBoostingClassifier(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 2, 64),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 200),
        random_state=0)
    return cross_val_score(model, X_train, y_train, cv=3, scoring="roc_auc").mean()

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(one_try, n_trials=30)

best = study.trials_dataframe()["value"].cummax()
print("best after 5, 10, 20 and 30 tries:", best[[4, 9, 19, 29]].round(3).tolist())
print("chosen:", {k: round(v, 3) for k, v in study.best_params.items()})
for name, share in optuna.importance.get_param_importances(study).items():
    print(f"  {name:18} explains {share:.0%} of the differences")
```

```output
best after 5, 10, 20 and 30 tries: [0.823, 0.823, 0.828, 0.834]
chosen: {'learning_rate': 0.089, 'max_leaf_nodes': 4, 'min_samples_leaf': 81}
  max_leaf_nodes     explains 82% of the differences
  min_samples_leaf   explains 11% of the differences
  learning_rate      explains 7% of the differences
```

::: lines
X = df.drop … X_train, X_test | The same table and the same split as in the last lesson
def one_try … random_state=0) | Optuna calls this function again and again. `trial` suggests a value for each dial, inside the range you give
return cross_val_score | What the search should make as large as possible
study = … study.optimize | Create the search, with a fixed seed so that you see the same numbers, and spend thirty tries
best = … print("best after | How the best score grew with the number of tries
for name, share | Which dial made the difference between good and bad tries?
:::

The last lines confirm a claim from the previous lesson: one dial matters far more than the others. Here it is the number of leaves.

::: note Is it better than random search here?
Hardly. We repeated this search with three different seeds and 25 tries. TPE reached 0.834, 0.828 and 0.823, random search 0.828, 0.825 and 0.827. One second per try, only three dials, and scores that wobble with every split: cleverness has little to gain. It pays off when a single try takes minutes or hours, and when neighbouring settings really give similar scores.
:::

## Common mistakes

::: mistake Expecting protection from flattery
A clever search finds high scores faster, including the lucky ones. The best score of the search is just as flattering as before, perhaps more. You still need rows that took no part in the choice.
:::

- **Starting without random tries.** With one or two points, the guess of the landscape is worthless. Libraries begin with about ten random tries for this reason.
- **Running everything in parallel.** If 50 tries start at the same moment, none can learn from another. That is random search with extra steps.
- **Too many dials.** Beyond roughly twenty, nearness means little, and a Gaussian process loses its advantage.
- **Ranges that miss the good region.** No method finds what you have not allowed it to try.

## Try it yourself

```exercise
{"id":"read","level":1,"q":"The best score so far is 0.90. A candidate has the guess 0.90 and the doubt 0.02, so $u = 0$. With $\\varphi(0) = 0.399$, what is its expected improvement?","answer":0.00798,"tolerance":0.0002,"slips":[{"value":0,"say":"The first part is zero, but the second is not: the doubt still promises something."},{"value":0.399,"say":"Multiply the height of the bell curve by the doubt."}],"hints":["The first part is $(0.90 - 0.90) \\times \\Phi(0) = 0$.","The second part is $0.02 \\times 0.399$."],"solution":["$0 + 0.02 \\times 0.399 = 0.00798$. A coin toss between better and worse still improves things on average, because the losses do not count."]}
```

```exercise
{"id":"near","level":2,"q":"The reach is $\\ell = 0.1$. How close is a setting at a distance of 0.2 from a try, according to the formula? Use $e^{-2} = 0.135$.","answer":0.135,"tolerance":0.002,"slips":[{"value":0.018,"say":"Check the exponent. $0.2^2 = 0.04$ and $2\\ell^2 = 0.02$, so it is $-2$."},{"value":0.5,"say":"Closeness does not fall in proportion to the distance. Put the numbers into the exponential."}],"hints":["The exponent is $-\\dfrac{0.2^2}{2 \\times 0.1^2}$.","That is $-0.04 / 0.02 = -2$."],"solution":["$e^{-2} = 0.135$. At twice the reach, a try says rather little about this place, so the doubt there is still large."]}
```

```exercise
{"id":"which","level":3,"q":"Best so far: 0.80. Candidate A: guess 0.81, doubt 0.01, so $u = 1$, $\\Phi = 0.841$, $\\varphi = 0.242$. Candidate B: guess 0.78, doubt 0.04, so $u = -0.5$, $\\Phi = 0.309$, $\\varphi = 0.352$. What is the larger expected improvement?","answer":0.01083,"tolerance":0.0003,"slips":[{"value":0.0079,"say":"That is candidate B. Now compute A."},{"value":0.00841,"say":"That is only the first part for A. Add $\\sigma\\varphi(u)$."}],"hints":["A: $0.01 \\times 0.841 + 0.01 \\times 0.242$.","B: $-0.02 \\times 0.309 + 0.04 \\times 0.352$."],"solution":["A: $0.00841 + 0.00242 = 0.0108$. B: $-0.00618 + 0.01408 = 0.0079$.","This time the safe candidate wins. Doubt helps, but it does not always win."]}
```

**A larger challenge.** In the from-scratch code, change the reach to 0.02 and then to 0.5. In which case does the search wander, and in which case does it become overconfident? Explain with the meaning of the reach.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does the search do with the result of a bad try?","options":[
  {"t":"It ignores it","why":"Bad tries are valuable. They show where not to look."},
  {"t":"It lowers the guess around that place, so that it looks elsewhere","ok":true,"why":"Every result, good or bad, changes the picture of the landscape."},
  {"t":"It repeats it, to be sure","why":"It would only do so if the measurements were very noisy."}]},
 {"id":"q2","q":"When is random search the better choice?","options":[
  {"t":"When one try takes ten hours","why":"This is where a clever search shines, because it needs fewer tries."},
  {"t":"When you need the best possible score","why":"The goal is the same for both. The question is the price."},
  {"t":"When tries are cheap and hundreds can run at the same time","ok":true,"why":"Parallel tries cannot learn from each other, and cheap ones do not need to."}]},
 {"id":"q3","q":"A place has a poor guess but very large doubt. Why might it be tried?","options":[
  {"t":"Because the upper end of what is possible there may beat the best so far","ok":true,"why":"Expected improvement counts how good it could be, and not only what is likely."},
  {"t":"Because the search has to visit every place once","why":"There are endlessly many places. It visits only promising ones."},
  {"t":"Because a poor guess is usually wrong","why":"It may well be right. The point is that nobody knows yet."}]}
]
```

## Summary

- Each result improves a guess of the whole landscape, and the guess chooses the next try.
- Expected improvement balances two wishes in one number: a good guess and room for surprise.
- A Gaussian process gives guess and doubt from one assumption: neighbours are alike.
- It is worth it when tries are expensive and few. Cheap tries: random search.
- The winner is still flattered. Keep a test set.

Next, a different kind of honesty: [does the model mean what it says?](#/learn/calibration)

## Further reading

- [Exploring Bayesian Optimization](https://distill.pub/2020/bayesian-optimization/), an interactive article on Distill.
- [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944), Snoek, Larochelle and Adams, 2012.
- [Optuna: Tutorial](https://optuna.readthedocs.io/en/stable/tutorial/index.html), also shows how to stop hopeless tries early.
