## What are we learning?

**[[pca|Principal component analysis]]**, PCA: how to describe data with fewer numbers while losing as little as possible.

After this lesson you can:

- find the direction in which a cloud of points is longest,
- squeeze 64 numbers into 20, and say how much was lost,
- recognise when PCA throws away exactly what you need.

## Why does it matter?

A tiny image of 8 by 8 pixels is a point in 64 dimensions. Nobody can look at that, and many algorithms struggle with it. But neighbouring pixels tend to agree, so there are far fewer than 64 independent things going on. PCA finds them.

## The idea in plain words

Look at a long, tilted cloud of points. If you may keep only one number per point, which one? Not the horizontal position, nor the vertical one, but the position *along the cloud*. That direction is the first **principal component**. The second is the widest direction at right angles to the first, and so on.

::: analogy The shadow of a bicycle
You want to photograph the shadow of a bicycle so that people recognise it. From the front, the shadow is a thin stripe. From the side, you see everything. PCA looks for the side view.
:::

## See it happen

Turn the line. The green shadows are what you keep. The orange gaps are what you lose.

@lab pca {"mode":"line","both":false}

1. Find the direction that keeps the most. Is it also the one with the shortest gaps?
2. Try the round cloud. Every direction is about equally good, so PCA has nothing to offer.

Now the same with 64 dimensions:

@lab pca {"mode":"digits","both":false}

3. How many numbers do you need before you can read the digits?

## The mathematics

Centre the data, so that every feature has mean 0. The spread along a unit direction $u$ is

$$
\frac1n\sum_i (x_i\cdot u)^2=u^\top C\,u,\qquad C=\frac1n X^\top X
$$

::: symbols
$u$ | u | a direction: an arrow of length 1
$x_i\cdot u$ | x i dot u | where point $i$ lies along this direction. This is its shadow
$C$ | the covariance matrix | for every pair of features: how they vary together
$u^\top C\,u$ | u transpose C u | the spread of the shadows, worked out from $C$ alone
:::

where $C$ is the [[covariance]] matrix. Which $u$ makes this largest? The answer comes from the [eigenvectors](#/learn/eigen-and-svd):

$$
C\,u=\lambda\,u
$$

::: symbols
$\lambda$ | lambda | the eigenvalue. Here it is the spread along the direction $u$
:::

The eigenvector with the largest $\lambda$ is the first component, and $\lambda$ *is* the spread along it. The eigenvectors of a covariance matrix are at right angles to each other, which gives the rest.

**Keep most = lose least.** For every point, Pythagoras says

$$
\lVert x\rVert^2=(\text{shadow})^2+(\text{gap})^2
$$

The left side is fixed. So the direction with the longest shadows has the shortest gaps.

::: check All points lie exactly on a tilted straight line in three-dimensional space. How many components do you need, and what is lost?
One, and nothing is lost. Every point is described completely by its position along the line, so all the gaps are zero. The first eigenvalue holds the whole spread, and the other two are 0.
:::

**Share explained** by the first $k$ components, and the code and reconstruction, with the first $k$ directions as columns of $U$:

$$
\frac{\lambda_1+\dots+\lambda_k}{\lambda_1+\dots+\lambda_d},\qquad z=U^\top(x-\mu),\qquad \hat x=\mu+U z
$$

::: symbols
$\lambda_1,\dots,\lambda_d$ | lambda one to lambda d | the spreads along all $d$ components, from large to small
$U$ | U | a table with the first $k$ directions in its columns
$\mu$ | mu | the mean of the data
$z$ | z | the code: the $k$ numbers that we keep for a point
$\hat x$ | x hat | the point, rebuilt from its code
:::

In practice, libraries use the SVD of the centred data, which gives the same directions more accurately.

## A worked example

Four centred points: $(2,1),\ (1,2),\ (-2,-1),\ (-1,-2)$.

$$
C=\frac14\begin{bmatrix}10&8\\8&10\end{bmatrix}=\begin{bmatrix}2.5&2\\2&2.5\end{bmatrix}
$$

Try the diagonal $(1,1)$: $C(1,1)^\top=(4.5,\,4.5)$, so $\lambda=4.5$. Try $(1,-1)$: $\lambda=0.5$.

The first component explains $4.5/5=90\%$. The point $(2,1)$ gets the single number $(2+1)/\sqrt2=2.12$, and comes back as $(1.5,\,1.5)$.

## Build it from scratch

```python PCA in five lines
import numpy as np

X = np.array([[2, 1], [1, 2], [-2, -1], [-1, -2]], dtype=float) + [10, 20]
mean = X.mean(0)
C = (X - mean).T @ (X - mean) / len(X)
values, vectors = np.linalg.eigh(C)                       # smallest first
values, vectors = values[::-1], vectors[:, ::-1]          # largest first
print("spread along each component:", values.round(2))
print("as shares:", (values / values.sum()).round(2))

u = vectors[:, :1] * np.sign(vectors[0, 0])               # the sign is arbitrary, so fix it
z = (X - mean) @ u
print("one number per point:", z.ravel().round(2))
print("rebuilt:\n", (mean + z @ u.T).round(2))
```

```output
spread along each component: [4.5 0.5]
as shares: [0.9 0.1]
one number per point: [ 2.12  2.12 -2.12 -2.12]
rebuilt:
 [[11.5 21.5]
 [11.5 21.5]
 [ 8.5 18.5]
 [ 8.5 18.5]]
```

::: lines
X = … mean = | The four points of the worked example, moved to another place, and their mean
C = | The covariance matrix of the centred data
values, vectors = np.linalg.eigh … values[::-1] | The spreads and their directions, turned round so that the largest comes first
print("spread along … print("as shares:" | The first component holds 90%
u = … z = | Keep only the first direction. Each point becomes one number, its dot product with `u`
print("rebuilt: | Back from one number to two coordinates: close to the originals, but not the same
:::

## The same thing with a library

```python Fewer numbers, almost the same accuracy
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

X, y = load_digits(return_X_y=True)
X = X / 16
print("numbers per image  spread kept  accuracy")
for k in [2, 5, 10, 20, 40, 64]:
    share = PCA(k).fit(X).explained_variance_ratio_.sum()
    score = cross_val_score(make_pipeline(PCA(k, random_state=0), LogisticRegression(max_iter=2000)), X, y, cv=5).mean()
    print(f"{k:17}  {share:11.2f}  {score:8.3f}")
print("components needed for 95%:", PCA(0.95).fit(X).n_components_)
```

```output
numbers per image  spread kept  accuracy
                2         0.29     0.579
                5         0.54     0.825
               10         0.74     0.891
               20         0.89     0.921
               40         0.99     0.927
               64         1.00     0.928
components needed for 95%: 29
```

::: lines
X, y = … X = X / 16 | 1,797 handwritten digits with 64 pixels each
share = | How much of the whole spread the first `k` components keep
score = | The accuracy of a classifier that sees only those `k` numbers
print(f"{k | With 20 numbers instead of 64, hardly any accuracy is lost
print("components needed | Given a share instead of a count, PCA chooses the number of components itself
:::

PCA sits inside the pipeline, so it never sees the test folds.

## Common mistakes

::: mistake Forgetting to scale
PCA chases spread. A feature measured in grams has more of it than the same feature in kilograms, and will become the first component by itself. Standardize, unless all features share a unit, as pixels do.
:::

- **Assuming that a large spread means it matters.** The difference you want to predict may lie in a direction with little spread. PCA never looks at the labels.
- **Giving components grand names.** They are mixtures of all features. Look at the weights first.
- **Expecting it to unroll curves.** PCA only makes flat shadows. For curved shapes, see [the next lesson](#/learn/tsne-and-umap).

**Use it** to compress, to remove noise, to look at data, or before methods that suffer from many dimensions. **It fails** when the structure is curved, or when small differences carry the message.

## Try it yourself

```exercise
{"id":"share","level":1,"q":"The eigenvalues are 6, 3 and 1. What share of the spread do the first two components keep, in percent?","answer":90,"tolerance":0.01,"slips":[{"value":60,"say":"That is the first one alone."},{"value":9,"say":"Divide by the total, which is 10."}],"hints":["(6 + 3) / 10"],"solution":["90%"]}
```

```exercise
{"id":"code","level":2,"q":"The mean is (0, 0) and the first direction is (0.6, 0.8). What single number represents the point (5, 10)?","answer":11,"tolerance":0.001,"slips":[{"value":15,"say":"Weight the coordinates by the direction."}],"hints":["It is a dot product."],"solution":["5 × 0.6 + 10 × 0.8 = 11"]}
```

```exercise
{"id":"gap","level":3,"q":"The mean is (0, 0) and the first direction is (0.6, 0.8). The point (5, 10) has the shadow 11 on it. How far is the point from this line?","answer":2,"tolerance":0.001,"slips":[{"value":4,"say":"That is the squared distance. Take the root."},{"value":14,"say":"Pythagoras works with squares: 125 − 121."}],"hints":["The squared length of the point is 25 + 100.","length² = shadow² + gap²"],"solution":["$5^2 + 10^2 = 125$ and $11^2 = 121$.","The squared gap is $125 - 121 = 4$, so the gap is 2. Of the squared length, only $4/125 = 3\\%$ is lost."]}
```

**A larger challenge.** In the notebook, build data in which two classes differ only along a direction with *little* spread: a long, flat cloud, cut lengthwise. What accuracy is left when PCA keeps one component? Then look for a case in which PCA *improves* a nearest-neighbour model.

## Check your understanding

```quiz
[
 {"id":"q1","q":"You keep all components. What have you lost?","options":[
  {"t":"Nothing, it is a rotation","ok":true,"why":"The same points, described from other axes."},
  {"t":"The noise","why":"Noise goes only when you drop components."},
  {"t":"The mean of the data","why":"The mean is stored and added back."}]},
 {"id":"q2","q":"Your data is a thin spiral in the plane. What does one principal component show?","options":[
  {"t":"The position along the spiral","why":"PCA cannot follow a curve."},
  {"t":"The spiral pressed flat onto a line, turns on top of each other","ok":true,"why":"Points far apart along the spiral land in the same place."},
  {"t":"The distance from the centre","why":"That is not a linear function of the coordinates."}]},
 {"id":"q3","q":"Two features are copies of each other. What does PCA do with them?","options":[
  {"t":"It fails, since the matrix cannot be inverted","why":"PCA does not invert anything."},
  {"t":"It keeps both as separate components","why":"Components are uncorrelated, and copies are not."},
  {"t":"It merges them into one direction, and another component gets zero spread","ok":true,"why":"That is redundancy, removed."}]}
]
```

## Summary

- Find the directions with the most spread, at right angles to each other.
- They are eigenvectors of the covariance matrix.
- Most spread kept is the same as least error in rebuilding.
- Scale first, and remember that spread is not importance.

## Further reading

- [Setosa: PCA explained visually](https://setosa.io/ev/principal-component-analysis/)
- [Shlens, A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100)
