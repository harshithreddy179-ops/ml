## The problem

Tell three kinds of iris apart from four measurements. It is the most famous small dataset in statistics, and easy to do badly. The task is to compare **K-nearest neighbours**, **a support vector machine** and **naive Bayes** so carefully that your conclusion would survive a sceptical reader.

## What you need

The lessons on [neighbours](#/learn/k-nearest-neighbours), [naive Bayes](#/learn/naive-bayes) and [support vector machines](#/learn/support-vector-machines), and [cross-validation](#/learn/cross-validation).

## The data

150 flowers, 50 of each kind, measured by Edgar Anderson and published by Ronald Fisher in 1936. It comes with scikit-learn: `sklearn.datasets.load_iris`.

## What you will have at the end

A fair comparison of three models with their uncertainty, a picture of their borders, and a list of the flowers that all of them get wrong.

## Step by step

1. Plot petal length against petal width, coloured by kind. How far would a single `if` get you?
2. Hold out 30 flowers, 10 of each kind.
3. For each model, choose its dials with cross-validation on the other 120. Scale first where it matters.
4. Repeat the cross-validation with 20 different shuffles. Report mean and spread.
5. Test the winner once. Then test all three and count: how many flowers separate them?
6. Which flowers do all three get wrong? Plot them.

## The mathematics

With 30 test flowers, one error is 3.3 percentage points. If two models have accuracies of 97% and 93%, they differ by one flower. An approximate 95% interval for accuracy $p$ is

$$
p\pm1.96\sqrt{\frac{p(1-p)}{30}}
$$

For $p=0.95$ that is $\pm 7.8$ points. On this test set, no sensible model can be shown to be better than another. That is worth knowing before you declare a winner.

## Starter code

```starter
def candidates():
    """Return a dictionary: name -> (pipeline, grid of settings) for 'knn', 'svm' and 'bayes'."""
    # your code
    return {}

def compare(X, y, repeats=20):
    """Return a dictionary: name -> (mean accuracy, spread) over repeated 5-fold cross-validation."""
    # your code
    return {}
```

```tests
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
c = candidates()
assert set(c) == {"knn", "svm", "bayes"}
names = [type(step).__name__ for step in c["knn"][0].named_steps.values()]
assert "StandardScaler" in names, "neighbours need scaled features"
r = compare(X, y, repeats=5)
assert set(r) == set(c)
for name, (mean, spread) in r.items():
    assert 0.92 < mean < 0.99, (name, mean)
    assert 0 < spread < 0.1, (name, spread)
print("All tests passed.", {k: f"{m:.3f} ± {s:.3f}" for k, (m, s) in r.items()})
```

## Hints

::: hint How do I repeat cross-validation?
`RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)`, passed as `cv`.
:::
::: hint Where does the tuning belong?
Inside. A `GridSearchCV` is itself a model with `fit` and `predict`, so you can give it to `cross_val_score`. Then every fold is judged by a model tuned without it.
:::
::: hint What does naive Bayes have to tune?
Almost nothing. An empty grid is fine.
:::
::: solution One solution, once you have tried
```python One solution
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def candidates():
    scaled = lambda m: Pipeline([("scale", StandardScaler()), ("model", m)])
    return {
        "knn": (scaled(KNeighborsClassifier()), {"model__n_neighbors": [3, 7, 11, 15]}),
        "svm": (scaled(SVC()), {"model__C": [0.3, 1, 10], "model__gamma": [0.03, 0.1, 0.3]}),
        "bayes": (scaled(GaussianNB()), {}),
    }

def compare(X, y, repeats=20):
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=0)
    result = {}
    for name, (model, grid) in candidates().items():
        scores = cross_val_score(GridSearchCV(model, grid, cv=3), X, y, cv=folds)
        result[name] = (scores.mean(), scores.std())
    return result

X, y = load_iris(return_X_y=True)
for name, (mean, spread) in compare(X, y, repeats=4).items():
    print(f"{name:6} {mean:.3f} ± {spread:.3f}")
```

```output
knn    0.955 ± 0.037
svm    0.960 ± 0.039
bayes  0.953 ± 0.039
```
:::

## Common mistakes

- Reporting the accuracy on all 150 flowers after training on them.
- Announcing a winner because of one flower.
- Drawing the borders from two features while the model uses four. The picture is then a slice, not the model. Say so.

## Take it further

- Remove petal length and petal width. Which model copes best with the two weak features?
- The two species that overlap, *versicolor* and *virginica*: what does the most uncertain flower look like?
