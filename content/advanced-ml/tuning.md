## What are we learning?

How to pick the settings of a model, such as the depth of a tree, by trying them out. And how to do it without believing a score that is too good. This is called [[hyperparameter|hyperparameter tuning]].

After this lesson you can:

- run a [[grid-search|grid search]] and a [[random-search|random search]], and say which one fits your budget,
- explain why the best score out of many is flattering,
- report an honest number with [[nested-cross-validation|nested cross-validation]].

## Why does it matter?

Settings can change a result a lot. In the example below, the same algorithm on the same data gains four points from one good search.

But tuning is also the easiest way to fool yourself. Try enough settings and one of them will look brilliant by pure luck. Many “breakthroughs” vanish on the first day of real use for exactly this reason.

## The idea in plain words

A model has two kinds of numbers. The [[parameter|parameters]], such as the weights of a regression, are learned from the data. The hyperparameters are dials that *you* turn before the training starts: how deep a tree may grow, how many neighbours vote, how strong a penalty is.

Nobody can calculate the best position of the dials. You try some and measure.

- **Grid search:** choose a few values for each dial and try every combination. Tidy, but it grows fast. Four dials with five values each make $5 \times 5 \times 5 \times 5 = 625$ training runs.
- **Random search:** draw every combination at random from sensible ranges, and stop whenever your budget is used up.

Random search sounds careless, yet it usually wins. Often only one or two dials matter, and you do not know which. A grid of 16 tries tests only 4 different values of the important dial. Sixteen random tries test 16.

::: analogy Looking for a radio station
An old radio has two dials: the frequency and the tone. Only the frequency decides whether you hear music. Somebody who tries four frequencies with four tones each has listened to four frequencies. Somebody who turns both dials at random sixteen times has listened to sixteen.
:::

::: check You try 100 settings on the same validation data and report the best score. Is this a fair measure of your model?
No. The winner is partly the best and partly the luckiest. You picked it *because* its score was high, so its luck was good. On new data the luck is gone. The second laboratory shows by how much.
:::

## See it happen

Each point of the map is one pair of settings. A try means training a model once.

@lab tuning {"way":"grid","land":"one"}

1. Press **Spend them all** with **Grid**. How many different values of dial 1 were tried?
2. Switch to **Random** and spend the same budget. Compare the two curves below the map.
3. Tick **Show the real landscape**. Only dial 1 matters here, which is why the grid wasted most of its tries.

Now the danger. Here are 60 settings, and all of them are equally good: every one is right 70% of the time.

@lab winner {"tries":60,"rows":100}

4. Look at the score of the winner, then press **Test the winner on fresh rows**.
5. Raise the **Settings tried** to 300. What happens to the winner, although no setting got any better?
6. Give the validation set more rows. The flattery shrinks.

## The mathematics

**How many random tries are enough?** Suppose you would be happy with any setting among the best 5%. One random try misses this group with chance 0.95. If the tries are independent, all $n$ miss it with chance $0.95^n$. So

$$
P(\text{at least one hit}) = 1 - 0.95^{\,n}
$$

::: symbols
$P(\dots)$ | the probability of | how often this happens in the long run, between 0 and 1
$n$ | n | the number of random tries
$0.95^{\,n}$ | 0.95 to the power n | 0.95 multiplied by itself $n$ times: every single try misses
:::

With $n = 59$ this is just above 95%. The number of dials does not appear in the formula. That is the charm of random search.

**Why the winner is flattered.** Write $s_k$ for the true quality of setting $k$, and $\hat s_k$ for the score you measured. Each measurement is right on average, but the maximum is not:

$$
\mathbb E\Big[\max_k \hat s_k\Big] \ \ge\ \max_k s_k
$$

::: symbols
$s_k$ | s k | what setting $k$ can really do, on endless new data
$\hat s_k$ | s hat k | the score it got in your validation, which includes luck
$\max_k$ | the maximum over all k | the largest value among all settings
$\mathbb E[\cdot]$ | the expected value | the average if you repeated the whole experiment many times
:::

The more settings you try and the fewer rows you use, the larger the gap.

**The honest way out** is to judge the winner on rows that played no part in choosing it. Either keep a [[test-set|test set]] locked away, or use nested cross-validation: an *inner* loop chooses the settings, an *outer* loop judges the whole procedure of choosing.

## A worked example

You want to tune three dials with 3, 4 and 5 values, using 5 folds.

- The grid has $3 \times 4 \times 5 = 60$ combinations.
- Each is trained once per fold: $60 \times 5 = 300$ runs. At 2 seconds each that is 10 minutes.
- At the end the winner is trained once more on all the data: 301 runs.

With random search you name the budget instead: 60 tries, whatever the number of dials. The chance of at least one hit among the best 5% is $1 - 0.95^{60} = 95.4\%$.

## Build it from scratch

This is a trap set on purpose. The labels are coin tosses, so no model on earth can be right more than 50% of the time. We tune the number of neighbours anyway.

```python Nested cross-validation catches the flattery
import numpy as np

rng = np.random.default_rng(0)
n, options = 100, [1, 3, 5, 7, 9, 11, 15, 21, 31, 41]

def right(train, test, k):                       # share of test rows that k neighbours get right
    near = np.argsort(D[np.ix_(test, train)], axis=1)[:, :k]
    vote = y[train][near].mean(axis=1) > 0.5
    return np.mean(vote == y[test])

def choose(rows):                                # inner loop: the k with the best average score
    folds = np.array_split(rows, 5)
    scores = [np.mean([right(np.setdiff1d(rows, f), f, k) for f in folds]) for k in options]
    return options[int(np.argmax(scores))], max(scores)

flattered, honest = [], []
for _ in range(30):                              # thirty small tables, so that luck averages out
    X, y = rng.normal(size=(n, 5)), rng.integers(0, 2, n)
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    everyone = rng.permutation(n)
    flattered.append(choose(everyone)[1])
    for fold in np.array_split(everyone, 5):     # outer loop: judge on rows the choice never saw
        rest = np.setdiff1d(everyone, fold)
        k, _ = choose(rest)
        honest.append(right(rest, fold, k))

print(f"best score of the search:     {np.mean(flattered):.1%}")
print(f"nested cross-validation says: {np.mean(honest):.1%}")
```

```output
best score of the search:     55.8%
nested cross-validation says: 50.0%
```

::: lines
n, options = | One hundred rows, and ten values for the number of neighbours
def right … return | Ordinary k-nearest neighbours: find the $k$ closest training rows, let them vote, count the hits
def choose … folds = | The inner loop. It may only use the rows it is given
scores = | For every option, the average score over five folds
return options[int | The winner and its score, luck included
X, y = | Five columns of random numbers and labels tossed with a coin
D = | All distances between rows, computed once per table
flattered.append | What most people would report: the best score of the search
for fold … honest.append | Set one fold aside, choose on the rest, then judge that choice on the fold
:::

There is nothing to learn in this data, and still the search promises almost 56%. Nested cross-validation says what is true: a coin toss.

## The same thing with a library

Now a real use: which customers of a broadband company will leave next month? We compare the default settings, a grid of 9 combinations, and 25 random tries, and judge all three on customers that were set aside at the beginning.

```python Default, grid and random
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/churn.csv")
X = df.drop(columns=["left", "cancellation_call"])       # the call happens after the decision: a leak
X = X.astype({"contract": "category", "pays_automatically": "category"})
X_train, X_test, y_train, y_test = train_test_split(X, df["left"], stratify=df["left"], random_state=0)

model = HistGradientBoostingClassifier(random_state=0)
grid = GridSearchCV(model, {"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [4, 16, 64]},
                    scoring="roc_auc", cv=3)
ranges = {"learning_rate": loguniform(0.01, 0.3), "max_leaf_nodes": randint(2, 65),
          "min_samples_leaf": randint(5, 200)}
luck = RandomizedSearchCV(model, ranges, n_iter=25, scoring="roc_auc", cv=3, random_state=0)

for name, m in [("default", model), ("grid", grid), ("random", luck)]:
    m.fit(X_train, y_train)
    inner = f"{m.best_score_:.3f}" if name != "default" else "  -  "
    print(f"{name:8} in the search {inner}   on the test set {roc_auc_score(y_test, m.predict_proba(X_test)[:, 1]):.3f}")

print("grid chose  ", grid.best_params_)
print("random chose", {k: round(float(v), 3) for k, v in luck.best_params_.items()})
```

```output
default  in the search   -     on the test set 0.813
grid     in the search 0.834   on the test set 0.852
random   in the search 0.826   on the test set 0.840
grid chose   {'learning_rate': 0.1, 'max_leaf_nodes': 4}
random chose {'learning_rate': 0.078, 'max_leaf_nodes': 5.0, 'min_samples_leaf': 108.0}
```

::: lines
X = df.drop | Remove the answer, and a column that only exists once a customer has decided to go
X = X.astype | Text columns become the type `category`, which this model can read directly
X_train, X_test | The test set is locked away before anything is tuned
grid = | Three values for each of two dials, so nine combinations, each trained on three folds
ranges = | For random search you give ranges. `loguniform` draws small and large values equally often on a scale of factors
luck = | Twenty-five random draws from these ranges
m.fit | A search behaves like a model. `fit` runs all tries and then trains the winner on all the training rows
print(f"{name:8} | The score inside the search next to the score on customers it has never seen
:::

The test scores are higher than those of the search, which is luck too: these customers happen to be a little easier. With so few tries there is not much flattery to lose. What counts is the comparison within the last column.

Both searches found the same thing: very small trees. The default allows 31 leaves per tree, which is too many for data with this much chance in it. You could hardly have known that before.

::: note Good ranges save more than good algorithms
Use a scale of factors for anything that multiplies, such as learning rates and penalties: 0.001, 0.01, 0.1. Start wide with few tries, look at the best ten, then search again in a narrower range. If the best value lies at the edge of a range, the range was too small.
:::

## Common mistakes

::: mistake Reporting the best score of the search
`best_score_` is the score of a winner. Use it to choose, never to promise. The number for your report comes from a test set or from `cross_val_score(search, X, y)`, which is nested cross-validation in one line.
:::

- **Looking at the test set more than once.** If you tune, look, tune again and look again, the test set has become a validation set.
- **Preparing the data before the search.** Scaling and choosing columns belong in the pipeline, so that each fold does it by itself.
- **Tuning before the basics work.** Better columns and clean labels usually gain more than the tenth dial.
- **Searching for differences smaller than the noise.** If the folds differ by 0.02, a gain of 0.002 means nothing.

## Try it yourself

```exercise
{"id":"runs","level":1,"q":"A grid has 4 values for one dial and 6 for another, with 5-fold cross-validation. How many training runs does the search need, not counting the final one?","answer":120,"tolerance":0.01,"slips":[{"value":24,"say":"That is the number of combinations. Each is trained once per fold."},{"value":50,"say":"Multiply the values of the two dials, do not add them."}],"hints":["Combinations first: $4 \\times 6$.","Each combination is trained five times."],"solution":["$4 \\times 6 = 24$ combinations, and $24 \\times 5 = 120$ runs."]}
```

```exercise
{"id":"hits","level":2,"q":"You can afford 20 random tries. What is the chance that at least one of them lands among the best 10% of settings? Answer in percent.","answer":87.8,"tolerance":0.6,"slips":[{"value":12.2,"say":"That is the chance that *all* tries miss. Subtract it from 100."},{"value":200,"say":"Chances of independent tries cannot simply be added."}],"hints":["One try misses with chance 0.9.","All twenty miss with chance $0.9^{20} = 0.122$."],"solution":["$1 - 0.9^{20} = 1 - 0.122 = 0.878$, so about 88%."]}
```

```exercise
{"id":"nested","level":3,"q":"Nested cross-validation with 5 outer folds, 3 inner folds and 20 random tries. In each outer fold, the winner is trained once more on all rows of that fold’s training part. How many training runs in total?","answer":305,"tolerance":0.01,"slips":[{"value":300,"say":"Add the final training of the winner in each outer fold."},{"value":61,"say":"That is one outer fold. There are five."},{"value":60,"say":"That is the search inside one outer fold only."}],"hints":["One search costs $20 \\times 3 = 60$ runs, plus 1 for the winner.","This happens once per outer fold."],"solution":["$(20 \\times 3 + 1) \\times 5 = 61 \\times 5 = 305$.","Honesty has a price. That is why people with large models keep one fixed test set instead."]}
```

**A larger challenge.** In the library code, add `l2_regularization` and `max_iter` to the ranges and give the random search 60 tries. Does the score on the test set improve, or only the score in the search?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which of these is a hyperparameter?","options":[
  {"t":"The weights of a linear regression","why":"They are learned from the data. That makes them parameters."},
  {"t":"The strength of the penalty in ridge regression","ok":true,"why":"You choose it before the training starts. The data then decide the weights."},
  {"t":"The average error on the validation set","why":"That is a result, not a setting."}]},
 {"id":"q2","q":"Your budget is 50 training runs and there are six dials. What do you do?","options":[
  {"t":"A grid with two values per dial","why":"That makes 64 combinations, more than the budget, and each dial is tested at two places only."},
  {"t":"Turn one dial after the other and leave the rest alone","why":"Dials influence each other. The best tree depth depends on the learning rate."},
  {"t":"Random search over sensible ranges","ok":true,"why":"Fifty runs give fifty different values of every dial, including the one that matters."}]},
 {"id":"q3","q":"A search over 500 settings reports 0.91. The test set gives 0.86. What is the most likely reason?","options":[
  {"t":"The winner was partly chosen for its luck, and the luck did not carry over","ok":true,"why":"This is normal, and stronger the more settings you try. Report 0.86."},
  {"t":"The test set is broken, so make a new one","why":"Throwing away test sets until you like the number is one more way of fooling yourself."},
  {"t":"The model should have been trained longer","why":"Longer training is just another setting. It does not explain the gap."}]}
]
```

## Summary

- Parameters are learned, hyperparameters are chosen. You choose by trying and measuring.
- With more than two dials, prefer random search, on a scale of factors where that makes sense.
- The best score of a search is flattering. The more tries and the fewer rows, the more so.
- Report a number from rows that took no part in the choice: a locked test set, or nested cross-validation.

Neither search learns from its own tries. The next lesson [changes that](#/learn/bayesian-optimization).

## Further reading

- [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html), Bergstra and Bengio, 2012. The paper with the famous picture of the grid and the important dial.
- [scikit-learn: Tuning the hyper-parameters](https://scikit-learn.org/stable/modules/grid_search.html), including successive halving, which drops bad settings early.
- [On Over-fitting in Model Selection](https://www.jmlr.org/papers/v11/cawley10a.html), Cawley and Talbot, 2010, about the flattered winner.
