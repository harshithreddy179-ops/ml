## What are we learning?

How to test a model several times on different parts of the same data, and how to choose a number that says whether it is any good.

After this lesson you can:

- run a five-fold cross-validation by hand,
- report a score together with its spread,
- notice when random folds make a score too good.

## Why does it matter?

A single split is one roll of the dice. With a few hundred rows, a lucky split can make a weak model look strong. **[[cross-validation|Cross-validation]]** uses every row for testing exactly once, and also tells you how much the score wobbles.

## The idea in plain words

Cut the data into $k$ equal parts, called **folds**. Train on all but one, test on the one left out. Repeat until every part has been the test. Then average.

::: analogy A taste test with five cooks
Each cook prepares the dish with the same recipe and is judged by a different guest, one who did not help in that kitchen. You are not judging the five dishes. You are judging the recipe.
:::

That last point is easy to miss. Cross-validation scores the *procedure*, including every repair and every choice you made. Afterwards you train once more on all the data.

::: check After five folds you have five trained models. Which one do you use?
None of them. They were instruments for measuring the recipe. Follow the same recipe once more with *all* the rows, and use that model. The average of the five scores is your estimate of how good it is, and usually a slightly cautious one, because it has seen more data than they had.
:::

## See it happen

@lab folds {"data":"signal"}

1. Change the number of **Parts**. With 2, each model learns from half the data and the scores are lower. With 10, it learns from more, but each test has only 4 rows.
2. Switch the labels to **Coin tosses**. The honest average should sit near 50%.

## The mathematics

With folds $F_1,\dots,F_k$ and a model $\hat f^{(-j)}$ trained without fold $j$:

$$
\text{CV} = \frac1k\sum_{j=1}^{k} \frac{1}{|F_j|}\sum_{i\in F_j}\text{loss}\big(\hat f^{(-j)}(x_i),\,y_i\big)
$$

::: symbols
$F_j$ | fold j | the rows that are left out in round $j$
$\|F_j\|$ | the size of fold j | how many rows those are
$\hat f^{(-j)}$ | f hat without j | the model of round $j$, trained on all the other folds
$\sum_{i\in F_j}$ | sum over i in fold j | add up over the rows in this fold
$\frac1k\sum_{j=1}^{k}$ | the average over j | then average the $k$ rounds
:::

The usual choice is $k=5$ or $10$. The extreme $k=n$ is called leave-one-out. Report the average together with the spread of the folds. The folds share training rows, so the spread is only a rough guide to the true uncertainty.

**Which number to average?** The [[metric]] must match what an error costs.

| Task | Metric | Say it in words |
|---|---|---|
| Regression | MAE | “Wrong by 6 lakh on average” |
| Regression | RMSE | The same, but large errors count extra |
| Regression | R² | Share of the variation explained |
| Classification | Accuracy | Share correct. Misleading if one class is rare |
| Classification | Precision, recall | How many alarms are real, how many cases are found |
| Classification | Log loss | Are the *probabilities* any good? |

You will meet each of these properly in the next two modules.

## A worked example

Five folds give accuracies 0.80, 0.74, 0.78, 0.84 and 0.79.

- Average: $3.95/5 = 0.79$.
- Differences from it: 0.01, −0.05, −0.01, 0.05, 0. Squares add up to 0.0052. Divide by $5-1$ and take the root: a standard deviation of 0.036.

A rival model scores 0.80 on average with a similar spread. That is no reason to switch. Compare the two *fold by fold*, since both saw the same folds. If the rival wins in all five, that is more convincing than the averages alone.

## Build it from scratch

```python Five folds, no library
import numpy as np

rng = np.random.default_rng(0)
n = 60
X = rng.normal(size=(n, 2))
y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.7, n) > 0).astype(int)

def nearest_mean(train_X, train_y, new_X):
    a, b = train_X[train_y == 0].mean(0), train_X[train_y == 1].mean(0)
    return (((new_X - b) ** 2).sum(1) < ((new_X - a) ** 2).sum(1)).astype(int)

order = rng.permutation(n)
folds = np.array_split(order, 5)
scores = []
for j in range(5):
    test = folds[j]
    train = np.concatenate([folds[i] for i in range(5) if i != j])
    scores.append(np.mean(nearest_mean(X[train], y[train], X[test]) == y[test]))
print(np.round(scores, 3))
print("mean", np.mean(scores).round(3), "sd", np.std(scores, ddof=1).round(3))
print("every row tested once:", sorted(np.concatenate(folds).tolist()) == list(range(n)))
```

```output
[0.833 1.    0.833 0.583 0.75 ]
mean 0.8 sd 0.151
every row tested once: True
```

::: lines
rng = … y = | 60 invented examples with two features. The label depends on both, and on a little chance
def nearest_mean … return | A tiny model: find the centre of each class in the training rows, then give every new row the label of the closer centre
order = … folds = | Mix the row numbers and cut them into five parts
for j in range(5): … scores.append | In round `j`, part `j` is the test. The other four are joined for training. Note the share of right answers
print(np.round(scores … print("mean" | Five accuracies, their average, and how much they vary. `ddof=1` divides by $n - 1$
print("every row tested once:" | Put the folds together again and check that every row number occurs once
:::

## The same thing with a library

```python Compare two models on the same folds
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv")
X = df[["pclass", "sibsp", "parch", "fare"]].assign(female=df["sex"] == "female")
y = df["survived"]
folds = StratifiedKFold(5, shuffle=True, random_state=0)

a = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X, y, cv=folds)
b = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(9)), X, y, cv=folds)
print("logistic  ", a.round(3), a.mean().round(3))
print("neighbours", b.round(3), b.mean().round(3))
print("difference", (b - a).round(3))
```

```output
logistic   [0.832 0.86  0.792 0.753 0.742] 0.796
neighbours [0.793 0.809 0.781 0.775 0.775] 0.787
difference [-0.039 -0.051 -0.011  0.022  0.034]
```

::: lines
df = … y = | Five features of the passengers, and who survived
folds = | Five folds with the same share of survivors in each. The fixed seed gives both models the same folds
a = … b = | Five accuracies for each model. The scaler is fitted again in every round
print("difference" | Fold by fold: a positive number means that the neighbours did better there
:::

Logistic regression wins three folds and loses two. That is not enough to call a winner.

Because the scaler sits inside the pipeline, it is fitted again in every round, on that round’s training rows.

## Common mistakes

::: mistake Preparing the data before the folds
Scaling, filling gaps or choosing features on the whole table means that every fold has already been seen. Put all of it inside the pipeline.
:::

- **Tuning and reporting on the same folds.** If you try 200 settings and report the best score, it is too good. Keep a test set, or use nested cross-validation, which comes in a later module.
- **Random folds for time series.** The model would be trained on next week to predict last week.
- **Random folds when rows belong together.** Use `GroupKFold` to keep each patient or customer in one fold.

## Try it yourself

```exercise
{"id":"rows","level":1,"q":"There are 1,000 rows and 10 folds. On how many rows is each model trained?","answer":900,"tolerance":0.01,"slips":[{"value":100,"say":"That is the size of one test part."},{"value":1000,"say":"One part is always left out."}],"hints":["Nine of ten parts."],"solution":["900"]}
```

```exercise
{"id":"fits","level":2,"q":"You try 12 settings with 5-fold cross-validation, then train the winner on all the data. How many models are trained in total?","answer":61,"tolerance":0.01,"slips":[{"value":60,"say":"Plus the final one."},{"value":17,"say":"Every setting needs all five folds."}],"hints":["12 × 5, and then one more."],"solution":["12 × 5 + 1 = 61"]}
```

```exercise
{"id":"both","level":3,"q":"You have 1,200 rows. First you put 20% aside as a test set. On the rest you run 5-fold cross-validation. On how many rows is each of the five models trained?","answer":768,"tolerance":0.5,"slips":[{"value":960,"say":"That is everything outside the test set. In each round one fold of it is left out."},{"value":192,"say":"That is the size of one fold."},{"value":720,"say":"The folds are cut from the 960 rows that remain, not from all 1,200."}],"hints":["After the first cut, 960 rows are left.","Four fifths of them."],"solution":["The test set takes 240 rows, so 960 are left.","Each model is trained on four of five folds: $960 \\times 4/5 = 768$."]}
```

**A larger challenge.** In the notebook, repeat the comparison with twenty different shuffles of the folds. In how many of them does the logistic regression have the higher average? Is that a better argument than a single run, and what does it still not tell you?

## Check your understanding

```quiz
[
 {"id":"q1","q":"After 5-fold cross-validation you have five trained models. Which one do you use?","options":[
  {"t":"The one with the best fold score","why":"It was probably tested on the easiest fold."},
  {"t":"None of them. Train once more on all the data","ok":true,"why":"The folds measured the recipe. The final model may use every row."},
  {"t":"The last one","why":"Nothing makes it special."}]},
 {"id":"q2","q":"Fold scores are 0.95, 0.94, 0.51, 0.96 and 0.95. What do you do?","options":[
  {"t":"Look at the rows of the third fold","ok":true,"why":"Something is different there, such as a site, a date or a broken file. That is worth more than the average."},
  {"t":"Report 0.862","why":"The average hides the most interesting fact."},
  {"t":"Leave the bad fold out","why":"That is throwing away the evidence."}]},
 {"id":"q3","q":"Why use the same folds for both models?","options":[
  {"t":"It is faster","why":"It takes the same time."},
  {"t":"Library functions require it","why":"They do not."},
  {"t":"Easy and hard folds then affect both alike","ok":true,"why":"The difference between the models becomes much clearer than either score."}]}
]
```

## Summary

- Every row is tested once, by a model that never saw it.
- Report the average and the spread.
- Cross-validation scores the whole procedure, so the whole procedure goes inside.
- Pick the metric before you see the results.

## Further reading

- [scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Bengio and Grandvalet, No Unbiased Estimator of the Variance of K-Fold Cross-Validation](https://www.jmlr.org/papers/v5/grandvalet04a.html)
