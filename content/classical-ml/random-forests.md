## What are we learning?

How to turn many unreliable trees into one reliable model. The recipe is called **[[bagging]]**, and with one extra twist it becomes a **[[random-forest|random forest]]**.

After this lesson you can:

- explain why a crowd of different trees beats a single one,
- use the rows that a tree did not see as free test data,
- say what more trees can do, and what they cannot.

## Why does it matter?

A forest works well almost straight out of the box, needs little preparation of the data, and is hard to break. If you may try only one model on a table, this is a sensible choice. It is also the clearest example of **[[ensemble|ensemble learning]]**: a group can be better than its best member.

## The idea in plain words

A deep tree has low bias and high variance: right on average, but thrown around by the particular rows it saw. Averages of independent guesses are much steadier than single guesses. So:

1. Make a new dataset by drawing rows *with replacement*. Some rows appear twice, some not at all. This is a **[[bootstrap]]** sample.
2. Grow a deep tree on it. At every question, allow only a few randomly chosen features.
3. Repeat a few hundred times, and let all the trees vote.

Why hide features? If one feature is very strong, every tree would start with it, and all trees would make the same mistakes. A crowd is only wise if its members disagree.

::: analogy Guessing the weight of an ox
At a fair, hundreds of visitors guess. Each is off by a lot, some too high and some too low. The average lands remarkably close. It would not work if everyone had copied from the same person.
:::

## See it happen

@lab classifiers {"algorithm":"forest","data":"moons","compare":false,"locked":true}

1. Set **Trees** to 1. The field is blocky and full of accidents.
2. Go to 10, then 80. The blocks average out into something smooth.
3. Try **Heavy overlap**. More trees never make it worse. They only stop helping.

## The mathematics

Suppose each tree’s prediction has variance $\sigma^2$, and any two trees have correlation $\rho$. The average of $B$ trees has variance

$$
\rho\,\sigma^2+\frac{1-\rho}{B}\,\sigma^2
$$

::: symbols
$\sigma^2$ | sigma squared | the variance of a single tree’s prediction
$\rho$ | rho | how alike two trees are: 0 means independent, 1 means identical
$B$ | B | the number of trees
$\rho\,\sigma^2$ | the first part | what all the trees get wrong together
$\frac{1-\rho}{B}\,\sigma^2$ | the second part | what every tree gets wrong in its own way, averaged over the crowd
:::

More trees remove the second part completely. The first stays, however many you add. That is why the forest works so hard to lower $\rho$, by giving each tree different rows and different features.

::: check You train 300 trees on the same rows and allow all features at every question. What have you gained?
Almost nothing. All 300 trees come out the same, so ρ is 1, and the average of 300 equal answers is that answer. The randomness is not a flaw of the method. It *is* the method.
:::

**Free test data.** The chance that a row is missed by $n$ draws is

$$
\left(1-\frac1n\right)^n\approx e^{-1}\approx 0.37
$$

::: symbols
$\frac1n$ | one over n | the chance that a single draw picks this particular row
$\left(1-\frac1n\right)^n$ | one minus one over n, to the power n | the chance that all $n$ draws miss it
$e^{-1}$ | one over e | the value that this approaches as $n$ grows, about 0.37
:::

So every tree has about 37% of the rows it never saw. Predict each row using only the trees that did not see it, and you get the **[[out-of-bag|out-of-bag]]** score: an honest estimate without a separate validation set.

## A worked example

Five independent classifiers are right 70% of the time each. How often is the majority right?

$$
\binom53 0.7^3 0.3^2+\binom54 0.7^4 0.3+0.7^5=0.309+0.360+0.168=0.837
$$

::: symbols
$\binom53$ | five choose three | the number of ways to pick which 3 of the 5 are right: 10
$0.7^3\,0.3^2$ | 0.7 cubed times 0.3 squared | the chance that exactly these three are right and the other two are wrong
:::

From 70% to 84%, with no better member. If all five always agreed, the majority would still be right 70% of the time. Independence is what does the work.

## Build it from scratch

```python Bagging by hand
import numpy as np
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(0)
def sample(n):
    X = rng.normal(size=(n, 6))
    return X, (X[:, 0] * X[:, 1] + X[:, 2] + rng.normal(0, 0.6, n) > 0).astype(int)

X, y = sample(400)
newX, newy = sample(4000)
votes = np.zeros(len(newX))
bag_votes, bag_count = np.zeros(400), np.zeros(400)
for b in range(1, 201):
    rows = rng.integers(0, 400, 400)                               # with replacement
    tree = DecisionTreeClassifier(max_features=2, random_state=b).fit(X[rows], y[rows])
    votes += tree.predict(newX)
    unseen = np.setdiff1d(np.arange(400), rows)
    bag_votes[unseen] += tree.predict(X[unseen]); bag_count[unseen] += 1
    if b in (1, 5, 25, 100, 200):
        print(f"{b:3} trees   new rows {np.mean((votes / b > 0.5) == newy):.3f}")
print("rows missed by the last tree:", round(len(unseen) / 400, 3))
print("out-of-bag estimate:", round(np.mean((bag_votes / bag_count > 0.5) == y), 3))
```

```output
  1 trees   new rows 0.704
  5 trees   new rows 0.751
 25 trees   new rows 0.799
100 trees   new rows 0.812
200 trees   new rows 0.814
rows missed by the last tree: 0.398
out-of-bag estimate: 0.808
```

::: lines
def sample(n): … return X | Invented rows with six features, three of which matter
votes = … bag_votes, bag_count = | Empty counters for the votes
rows = rng.integers | 400 draws from 400 rows, with repetition
tree = | A deep tree that sees only 2 random features at each question
votes += | One more vote for every new row
unseen = … bag_votes[unseen] | The rows that this tree has never seen, and its votes for them
if b in … print(f"{b:3} trees | What the majority says so far
print("rows missed … print("out-of-bag | About 37% are missed by each tree, and together they give the estimate
:::

The out-of-bag estimate was made without the new rows, and comes close to the score on them.

## The same thing with a library

```python A forest on real passengers
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv")
X = df[["pclass", "age", "sibsp", "parch", "fare"]].assign(female=(df["sex"] == "female").astype(int))
y = df["survived"]
forest = RandomForestClassifier(300, min_samples_leaf=3, oob_score=True, random_state=0)
print("one deep tree", cross_val_score(DecisionTreeClassifier(random_state=0), X, y, cv=5).mean().round(3))
print("forest       ", cross_val_score(forest, X, y, cv=5).mean().round(3))
forest.fit(X, y)
print("out-of-bag   ", round(forest.oob_score_, 3))
print(pd.Series(forest.feature_importances_, X.columns).sort_values(ascending=False).round(3).to_dict())
```

```output
one deep tree 0.786
forest        0.831
out-of-bag    0.824
{'female': 0.371, 'fare': 0.228, 'age': 0.201, 'pclass': 0.118, 'sibsp': 0.051, 'parch': 0.033}
```

::: lines
X = … y = | Six features, and who survived
forest = | 300 trees with at least 3 rows in every leaf. `oob_score=True` keeps the out-of-bag estimate
print("one deep tree" … print("forest | Both judged with five folds
forest.fit(X, y) … print("out-of-bag | A single training run, and the free estimate comes close to the five folds
print(pd.Series(forest | How much each feature helped to sort the rows
:::

`feature_importances_` adds up how much impurity each feature removed. Treat it as a hint. It favours features with many different values, such as fare, over features with two. A fairer method follows in the module on feature engineering.

## Common mistakes

::: mistake Tuning the number of trees like other settings
More trees do not overfit in the way that deeper trees or more boosting rounds do. Choose as many as you can afford. Tune `min_samples_leaf` and `max_features` instead.
:::

- **Expecting trends to continue.** A forest averages leaves, so it cannot predict beyond the values it has seen.
- **Reading importance as cause.** It says which features the forest used.
- **Forgetting its size.** Hundreds of deep trees can take hundreds of megabytes and answer slowly.

**Strengths:** strong defaults, no scaling, copes with useless features, free validation. **Weaknesses:** large, and hard to explain in a sentence. **Use it** as the first serious model on a table. **It fails** at extrapolation, and with very many sparse features, such as words.

## Try it yourself

```exercise
{"id":"var","level":1,"q":"Each tree has variance 10, and the correlation between trees is 0.3. What variance remains with an unlimited number of trees?","answer":3,"tolerance":0.001,"slips":[{"value":0,"say":"Only the independent part averages away."},{"value":7,"say":"That is the part that disappears."}],"hints":["The first term, ρσ²"],"solution":["0.3 × 10 = 3"]}
```

```exercise
{"id":"vote","level":2,"q":"Three independent classifiers are each right with probability 0.8. How often is the majority right? Give three decimals.","answer":0.896,"tolerance":0.001,"slips":[{"value":0.512,"say":"That is all three being right. Two are enough."},{"value":0.384,"say":"Add the case in which all three are right."}],"hints":["Exactly two right: 3 × 0.8² × 0.2","All three: 0.8³"],"solution":["0.384 + 0.512 = 0.896"]}
```

```exercise
{"id":"trees","level":3,"q":"Each tree has variance 10, and the correlation between trees is 0.3. How many trees do you need to bring the variance of the average down to 3.5?","answer":14,"tolerance":0.01,"slips":[{"value":20,"say":"Only the independent part, 7, is divided by the number of trees. The other 3 stay."},{"value":2,"say":"3 of the 10 can never be averaged away. Subtract them first."}],"hints":["The variance is $3 + 7/B$.","So $7/B$ has to be 0.5."],"solution":["$3 + 7/B = 3.5$ gives $B = 7/0.5 = 14$.","Going from 14 trees to 1,000 brings it only from 3.5 to 3.007. To get below 3, the trees have to become more different."]}
```

**A larger challenge.** In the notebook, let `max_features` run from 1 to 6 in the bagging program. For each value measure three things: the accuracy of a single tree, how often two trees agree, and the accuracy of the forest. Where is the best balance between good trees and different trees?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why may each split look at only some of the features?","options":[
  {"t":"To save time only","why":"It does save time, but that is a side effect."},
  {"t":"To make the trees less alike","ok":true,"why":"Averaging helps only as far as their errors differ."},
  {"t":"To make each tree more accurate","why":"Single trees become slightly worse."}]},
 {"id":"q2","q":"You go from 500 to 5,000 trees. What should you expect?","options":[
  {"t":"Overfitting","why":"More trees reduce variance, and do not add any."},
  {"t":"A clearly better score","why":"By 500 trees, most of the benefit has usually been collected."},
  {"t":"Nearly the same score, ten times slower","ok":true,"why":"The part of the variance that remains comes from correlation."}]},
 {"id":"q3","q":"What is the out-of-bag score?","options":[
  {"t":"Each row judged only by trees that did not train on it","ok":true,"why":"About 37% of the trees qualify for each row."},
  {"t":"The accuracy on the training set","why":"That would be far too optimistic."},
  {"t":"The score of the worst tree","why":"It uses many trees for every row."}]}
]
```

## Summary

- Average many deep trees, each grown on different rows and features.
- Averaging removes variance, but only the part the trees do not share.
- Out-of-bag rows give an honest score for free.
- Strong default choice for tables.

## Further reading

- [Breiman, Random Forests](https://doi.org/10.1023/A:1010933404324), 2001. Readable, and full of ideas.
- [scikit-learn: Ensembles](https://scikit-learn.org/stable/modules/ensemble.html)
