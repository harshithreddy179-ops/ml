## What are we learning?

**K-nearest neighbours**, the algorithm with no training at all: to judge something new, look at the most similar things you already know.

After this lesson you can:

- classify a new point by hand from its nearest neighbours,
- choose $k$, and say what happens when it is too small or too large,
- explain why scaling, and the number of features, decide everything here.

## Why does it matter?

It is the simplest classifier that can draw a curved border, which makes it a good first rival for any clever model. The same idea, finding the nearest vectors, runs behind face recognition, recommendations and the search step of modern AI assistants.

## The idea in plain words

Keep all the training data. When a new point arrives:

1. measure its distance to every known point,
2. take the $k$ closest,
3. let them vote.

For a number instead of a class, take the average of the $k$ neighbours.

::: analogy Asking the neighbours
You want to know what a flat costs. Ask what the five most similar flats nearby were sold for. You need no theory of prices. You need good neighbours, and a good idea of what “similar” means.
:::

## See it happen

@lab classifiers {"algorithm":"knn","data":"moons","compare":false,"locked":true}

1. Set $k=1$. Every point owns an island around itself, and the accuracy on its own points is 100%. That is no achievement: each point’s nearest neighbour is itself.
2. Raise $k$. The border becomes smooth.
3. Go to $k=31$. The border forgets the shape of the crescents.

Small $k$: low bias, high variance. Large $k$: the reverse.

::: check Set $k$ to the size of the whole dataset. What does the model answer?
Always the most common class. Everybody is everybody’s neighbour now, so it no longer matters where you stand. The most flexible model of the lesson has turned into the lazy baseline.
:::

## The mathematics

The usual distance is the straight-line one:

$$
d(a,b)=\sqrt{\sum_j (a_j-b_j)^2}
$$

::: symbols
$a,\; b$ | a and b | two rows of the table, seen as points
$a_j-b_j$ | a j minus b j | how much they differ in feature number $j$
$\sum_j$ | sum over j | add this up over all features
$d(a,b)$ | the distance from a to b | Pythagoras, as in the lesson on [vectors](#/learn/vectors)
:::

The probability of a class is its share among the neighbours $N_k(x)$:

$$
\hat p(y=c\mid x)=\frac1k\sum_{i\in N_k(x)}\mathbf 1[y_i=c]
$$

::: symbols
$N_k(x)$ | the k neighbours of x | the $k$ known points that lie closest to the new one
$\mathbf 1[y_i=c]$ | one if y i is c | 1 for a neighbour of class $c$, and 0 for any other
$\hat p(y=c\mid x)$ | the probability of c, given x | the share of class $c$ among those neighbours
:::

A variation gives close neighbours more weight, for example $1/d$.

**The [[curse-of-dimensionality|curse of dimensionality]].** With many features, everything is far from everything. Suppose data is spread evenly in a cube and you want the box around you to hold 1% of it. The box needs an edge of $0.01^{1/d}$ of the cube:

| Features $d$ | Edge of the box |
|---|---|
| 1 | 1% |
| 2 | 10% |
| 10 | 63% |
| 100 | 95% |

In 100 dimensions your “neighbourhood” is almost the whole world. Real data often lies near a much smaller surface, which is why the method can still work.

## A worked example

A new point at $(3,3)$. Known points: A $(1,2)$ red, B $(4,3)$ blue, C $(3,5)$ red, D $(5,5)$ blue, E $(2,3)$ red.

Squared distances: A 5, B 1, C 4, D 8, E 1. (Comparing squares is enough. The order is the same.)

- $k=1$: B and E are tied, so the answer depends on chance.
- $k=3$: E red, B blue, C red. Red wins with 2 of 3.

## Build it from scratch

```python Neighbours in ten lines
import numpy as np

def knn_predict(X, y, new, k):
    d = ((new[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)     # every new point against every known one
    near = np.argsort(d, axis=1, kind="stable")[:, :k]
    return (y[near].mean(axis=1) > 0.5).astype(int)

rng = np.random.default_rng(0)
def rings(n):
    angle, label = rng.uniform(0, 2 * np.pi, n), np.arange(n) % 2
    r = np.where(label, 3.0, 1.2) + rng.normal(0, 0.55, n)
    return np.column_stack([r * np.cos(angle), r * np.sin(angle)]), label

X, y = rings(200)
newX, newy = rings(2000)
for k in [1, 5, 15, 75, 199]:
    print(f"k = {k:3}   own points {np.mean(knn_predict(X, y, X, k) == y):.3f}   new points {np.mean(knn_predict(X, y, newX, k) == newy):.3f}")
```

```output
k =   1   own points 1.000   new points 0.912
k =   5   own points 0.945   new points 0.933
k =  15   own points 0.955   new points 0.941
k =  75   own points 0.540   new points 0.557
k = 199   own points 0.500   new points 0.500
```

::: lines
d = ((new | One big table with the squared distance from every new point to every known one
near = | For each new point, the positions of the `k` smallest distances
return (y[near] | Their labels are 0 or 1, so the mean is the share of ones. More than half means 1
def rings(n): … return np.column_stack | Invented data: an inner ring with the label 0 and an outer ring with the label 1
X, y = … newX, newy = | 200 points to remember, and 2,000 new ones
for k in … print(f"k = | The same points judged with five different values of `k`
:::

With $k=199$ nearly everybody votes everywhere, and the answer is about the same for all points.

## The same thing with a library

```python Scaling decides who your neighbours are
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv").dropna()
X = df[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]
y = df["species"]
print("raw units ", cross_val_score(KNeighborsClassifier(5), X, y, cv=5).mean().round(3))
print("scaled    ", cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X, y, cv=5).mean().round(3))

search = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15, 31, 61]}, cv=5).fit(X, y)
print("best k", search.best_params_["kneighborsclassifier__n_neighbors"], " accuracy", round(search.best_score_, 3))
```

```output
raw units  0.79
scaled     0.988
best k 3  accuracy 0.988
```

::: lines
X = … y = | Four measurements in millimetres and grams
print("raw units | Five neighbours, five folds, and distances in the raw units
print("scaled | The same with every column scaled first
search = | Try seven values of `k` with five folds each. The long name means: the setting `n_neighbors` of the step `kneighborsclassifier`
:::

In raw units, body mass in grams runs into the thousands and drowns the millimetres of the bill. The “nearest” penguin is then simply the one of the same weight.

## Common mistakes

::: mistake Leaving the features in their own units
The feature with the largest numbers decides who is close. Scale first, unless all features already share a unit.
:::

- **An even $k$ with two classes.** Votes can tie.
- **Hundreds of features.** Most are noise, and noise adds distance. Reduce them first.
- **Forgetting the bill at prediction time.** Training is free, but every prediction searches the data. Libraries use trees or approximate indexes to speed it up.

**Strengths:** no assumptions about the shape of the border, no training, easy to explain by showing the neighbours. **Weaknesses:** slow and memory-hungry at prediction, sensitive to scale and useless features. **Use it** for small to medium data with few, meaningful features. **It fails** in high dimensions, or when one class is so common that it wins every vote.

## Try it yourself

```exercise
{"id":"dist","level":1,"q":"What is the straight-line distance between (1, 2) and (4, 6)?","answer":5,"tolerance":0.001,"slips":[{"value":25,"say":"Take the square root."},{"value":7,"say":"That is the sum of the differences. Square them first."}],"hints":["Differences 3 and 4."],"solution":["$\\sqrt{9+16}=5$"]}
```

```exercise
{"id":"avg","level":2,"q":"The three nearest flats were sold for 60, 72 and 75 lakh. What does 3-nearest-neighbour regression predict?","answer":69,"tolerance":0.001,"slips":[{"value":72,"say":"That is the median. The standard method takes the mean."}],"hints":["Average the three."],"solution":["207 / 3 = 69"]}
```

```exercise
{"id":"weighted","level":3,"q":"Close neighbours should count more, so each gets the weight $1/d$. Three neighbours at the distances 1, 2 and 4 have the values 60, 72 and 80. What is the weighted average?","answer":66.29,"tolerance":0.02,"slips":[{"value":70.67,"say":"That is the plain average. Multiply each value by its weight, and divide by the sum of the weights."},{"value":116,"say":"Now divide by the sum of the weights, 1.75."}],"hints":["The weights are 1, 0.5 and 0.25.","(60 × 1 + 72 × 0.5 + 80 × 0.25) / 1.75"],"solution":["The weighted sum is $60 + 36 + 20 = 116$, and the weights add up to $1.75$.","$116 / 1.75 = 66.29$, closer to the value of the nearest neighbour than the plain average of 70.67."]}
```

**A larger challenge.** In the notebook, add columns of pure noise to the rings: 1, 5, 20 and 100 of them. Plot the accuracy on new points against the number of noise columns. How many does it take until the method is no better than a coin?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why is the training accuracy 100% when $k=1$?","options":[
  {"t":"Every point is its own nearest neighbour","ok":true,"why":"Unless two identical points have different labels. It says nothing about new points."},
  {"t":"The model has found the true pattern","why":"It has only stored the data."},
  {"t":"Small k has low variance","why":"It is the other way round."}]},
 {"id":"q2","q":"In a dataset, 95% of rows are class A. You use $k=101$. What happens to class B?","options":[
  {"t":"It is found more often","why":"Large k strengthens the majority."},
  {"t":"It is almost never predicted","ok":true,"why":"B would need 51 of the 101 neighbours, so it must be very crowded somewhere."},
  {"t":"Nothing changes compared with small k","why":"With small k, small local groups of B can win."}]},
 {"id":"q3","q":"When does K-nearest neighbours do its hard work?","options":[
  {"t":"During training","why":"Training only stores the data."},
  {"t":"Half and half","why":"Some libraries build a search tree first, but that is only an aid."},
  {"t":"When predicting","ok":true,"why":"That is when the distances are measured."}]}
]
```

## Summary

- Store everything, find the $k$ closest, let them vote.
- $k$ sets the balance between bias and variance.
- Scale the features: distance is the model.
- In high dimensions, neighbours stop being near.

## Further reading

- [scikit-learn: Nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
- [Cover and Hart, Nearest Neighbor Pattern Classification](https://doi.org/10.1109/TIT.1967.1053964), 1967.
