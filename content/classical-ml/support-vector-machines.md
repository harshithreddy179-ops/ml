## What are we learning?

The **[[svm|support vector machine]]**: among all lines that separate two classes, take the one with the widest empty street. Then use **[[kernel|kernels]]** to bend the street, without ever computing the curves.

After this lesson you can:

- say which line a support vector machine chooses, and why,
- work out the hinge loss of a point,
- explain how a kernel bends the border without adding columns.

## Why does it matter?

It is the clearest case in the field of a geometric wish turning into an algorithm. It works well on small datasets, even with more features than rows. And the kernel idea, replacing coordinates by similarities, reaches far beyond this one model.

## The idea in plain words

Many lines may separate the same points. One that nearly touches a point is a bad bet, because a slightly different point would land on the wrong side. So choose the line with the most room: the widest **[[margin]]**.

Only the points at the edge of the street hold it in place. They are the **[[support-vector|support vectors]]**. Remove any other point, and nothing changes.

::: check A new training point lands far behind the street, on its own side. Does the border move?
No. It costs nothing and holds nothing, so the answer stays the same. A logistic regression would move a little, because there every point has a small say, even the ones that are far away and perfectly clear.
:::

::: analogy Laying a road between two villages
You want it as wide as possible without touching a house. Only the houses at the roadside decide where it runs. Those further back might as well not exist.
:::

Real data overlaps, so some points are allowed inside the street or on the wrong side, for a price. The dial $C$ sets the price.

## See it happen

Ringed points are support vectors.

@lab classifiers {"algorithm":"svm","data":"rings","compare":false,"locked":true}

1. This data cannot be separated by a line. The kernel handles it.
2. Raise **Reach γ**. Each point influences only its close surroundings, and the model breaks into islands: overfitting.
3. Lower **Strictness C**. More points become support vectors, and the border gets smoother.

## The mathematics

Labels are $y_i=\pm1$, and the score is $f(x)=w^\top x+b$. The street runs from $f=-1$ to $f=+1$, and its width is $2/\lVert w\rVert$. A wide street means small weights:

$$
\min_{w,b}\ \tfrac12\lVert w\rVert^2+C\sum_i\max\big(0,\ 1-y_i f(x_i)\big)
$$

::: symbols
$\lVert w\rVert^2$ | the squared length of w | small weights mean a wide street
$y_i f(x_i)$ | y i times f of x i | the label times the score. Positive means on the right side, and above 1 means outside the street as well
$\max(0,\ 1-y_i f(x_i))$ | the hinge loss | 0 if all is well, otherwise how far the point is from where it should be
$C$ | C | the price of each unit of hinge loss
:::

The second part is the **[[hinge-loss|hinge loss]]**: zero for a point on its own side and outside the street, growing steadily otherwise. So this is again error plus a penalty on the weights, as in [ridge](#/learn/regularization).

**The kernel trick.** The best $w$ is always a combination of training points, $w=\sum_i\alpha_i y_i x_i$, with $\alpha_i=0$ for everything that is not a support vector. Then

$$
f(x)=\sum_i\alpha_i\,y_i\,(x_i\cdot x)+b
$$

::: symbols
$\alpha_i$ | alpha i | how strongly training point $i$ holds the street. It is 0 for all that are not support vectors
$x_i\cdot x$ | x i dot x | how much the new point resembles training point $i$
:::

The data appears only inside dot products. Replace the dot product by another measure of similarity $K(x_i,x)$, and you have the same method in another, possibly huge, space:

$$
K(a,b)=(a\cdot b+1)^2\qquad\text{or}\qquad K(a,b)=e^{-\gamma\lVert a-b\rVert^2}
$$

::: symbols
$K(a,b)$ | the kernel of a and b | one number for how similar two points are
$\gamma$ | gamma | how quickly the similarity fades with distance
$\lVert a-b\rVert^2$ | the squared distance of a and b | 0 for the same point, which gives the largest similarity, $e^0 = 1$
:::

The first equals a dot product over all squares and pairs of features. The second, called RBF, corresponds to infinitely many features. You never have to write them down.

## A worked example

Does the first kernel really hide extra features? For one feature, $(ab+1)^2=a^2b^2+2ab+1$. That is the dot product of

$$
(a^2,\ \sqrt2\,a,\ 1)\quad\text{and}\quad(b^2,\ \sqrt2\,b,\ 1)
$$

With $a=2$ and $b=3$: the kernel gives $7^2=49$. The long way gives $4\cdot9+2\cdot2\cdot3+1=49$. The same number, with one multiplication instead of three features.

## Build it from scratch

A linear support vector machine, trained by taking a step for one point at a time:

```python Hinge loss and gradient steps
import numpy as np

rng = np.random.default_rng(0)
n = 200
y = np.where(np.arange(n) % 2, 1, -1)
X = rng.normal(size=(n, 2)) + 1.6 * y[:, None] * np.array([1.0, 0.5])

w, b, lam = np.zeros(2), 0.0, 0.01                     # lam plays the role of 1 / (n C)
for t in range(1, 20001):
    i = rng.integers(n)
    rate = 1 / (lam * (t + 100))
    inside = y[i] * (X[i] @ w + b) < 1                 # in the street, or on the wrong side
    w -= rate * (lam * w - inside * y[i] * X[i])
    b += rate * inside * y[i] * 0.1
margin = y * (X @ w + b)
print("weights", w.round(2))
print("street width", round(2 / np.linalg.norm(w), 2))
print("accuracy", np.mean(margin > 0))
print("points that hold the street:", int(np.sum(margin <= 1.001)), "of", n)
```

```output
weights [1.41 0.58]
street width 1.31
accuracy 0.955
points that hold the street: 27 of 200
```

::: lines
y = … X = | 200 invented points in two clouds, with the labels +1 and −1
w, b, lam = | Start without a line. `lam` is the price of large weights
for t in … rate = | 20,000 steps, each for one random point. The steps become smaller and smaller
inside = | Is this point in the street, or even on the wrong side?
w -= … b += | Always shrink the weights a little. If the point is inside, also move the line away from it
margin = … print("points that hold | Above 0 means the right side. At most 1 means that the point holds the street
:::

## The same thing with a library

```python The kernel makes the difference
from sklearn.datasets import make_circles
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_circles(300, factor=0.4, noise=0.15, random_state=0)
print("kernel  accuracy  support vectors")
for kernel in ["linear", "poly", "rbf"]:
    model = make_pipeline(StandardScaler(), SVC(kernel=kernel, degree=2))
    score = cross_val_score(model, X, y, cv=5).mean()
    print(f"{kernel:6}  {score:8.3f}  {model.fit(X, y)[-1].n_support_.sum():15}")

search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1, 10]}, cv=5).fit(X, y)
print(search.best_params_, round(search.best_score_, 3))
```

```output
kernel  accuracy  support vectors
linear     0.550              296
poly       0.957               47
rbf        0.963               62
{'svc__C': 1, 'svc__gamma': 10} 0.98
```

::: lines
X, y = make_circles | One class forms a ring round the other
for kernel in … print(f"{kernel | Three kinds of similarity: the plain dot product, the squared one, and RBF
search = | 16 combinations of `C` and `gamma`, with five folds each
:::

## Common mistakes

::: mistake Not scaling the features
The margin is a distance. A feature in thousands will decide it alone. Always put a scaler in front.
:::

- **Tuning $C$ or $\gamma$ alone.** They work together. Search both on a grid, in powers of ten.
- **Treating the score as a probability.** It is a distance. It can be converted with extra work (`CalibratedClassifierCV`), if you need it.
- **Using kernels on huge data.** Training time grows faster than the square of the number of rows. Beyond some tens of thousands, use a linear version or another model.

**Strengths:** strong on small data and in many dimensions, one best solution, flexible through kernels. **Weaknesses:** slow on large data, sensitive to its dials, no direct probabilities. **Use it** with hundreds to thousands of rows and many features. **It fails** when classes overlap heavily: almost every point becomes a support vector.

## Try it yourself

```exercise
{"id":"hinge","level":1,"q":"A point with label $+1$ has the score $f(x)=0.3$. What is its hinge loss?","answer":0.7,"tolerance":0.001,"slips":[{"value":0,"say":"It is on the right side, but still inside the street."},{"value":1.3,"say":"1 − (+1)(0.3)"}],"hints":["max(0, 1 − 0.3)"],"solution":["0.7"]}
```

```exercise
{"id":"width","level":2,"q":"The weights are $w=(3,4)$. How wide is the street?","answer":0.4,"tolerance":0.001,"slips":[{"value":0.2,"say":"The street runs from −1 to +1, so the numerator is 2."},{"value":10,"say":"Divide 2 by the length. Do not multiply."}],"hints":["$\\lVert w\\rVert = 5$"],"solution":["$2/5 = 0.4$"]}
```

```exercise
{"id":"rbf","level":3,"q":"What is the RBF similarity of the points $(1, 2)$ and $(3, 2)$ for $\\gamma = 0.5$? Give three decimals.","answer":0.135,"tolerance":0.002,"slips":[{"value":0.368,"say":"The formula uses the *squared* distance, which is 4."},{"value":0.018,"say":"Multiply the squared distance by γ first."}],"hints":["The points are 2 apart, so the squared distance is 4.","$e^{-0.5 \\times 4}$"],"solution":["$\\lVert a-b\\rVert^2 = 4$, so the exponent is $-0.5 \\times 4 = -2$.","$e^{-2} = 0.135$. A point at distance 4 would get only $e^{-8} = 0.0003$: with RBF, far points are practically strangers."]}
```

**A larger challenge.** In the notebook, take the two clouds and move a single point, step by step, from deep inside its own side across the street to the far side. Plot how the line of the support vector machine and that of a logistic regression react. When does each of them begin to move?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You delete a training point that is not a support vector and train again. What changes?","options":[
  {"t":"The street gets wider","why":"That point was not limiting it."},
  {"t":"Nothing","ok":true,"why":"Its α was zero, so it did not appear in the model."},
  {"t":"The border moves towards the gap","why":"Only points at or inside the street hold it."}]},
 {"id":"q2","q":"With an RBF kernel, γ is extremely large. What does the model do?","options":[
  {"t":"It becomes a straight line","why":"That is closer to what a very small γ does."},
  {"t":"It refuses to train","why":"It trains, and fits the training data perfectly."},
  {"t":"It memorises: each point influences only itself","ok":true,"why":"Similarity drops to zero a tiny distance away."}]},
 {"id":"q3","q":"What makes the kernel trick possible?","options":[
  {"t":"The data enters only through dot products","ok":true,"why":"So the dot product can be replaced by a similarity in a richer space."},
  {"t":"Kernels reduce the number of features","why":"They usually raise it, even to infinity."},
  {"t":"The hinge loss is convex","why":"True and useful, but not the reason."}]}
]
```

## Summary

- Choose the border with the widest street.
- Only the support vectors matter.
- Hinge loss plus a penalty on the weights.
- Kernels replace dot products by similarities, and bend the border.

## Further reading

- [Cortes and Vapnik, Support-Vector Networks](https://doi.org/10.1007/BF00994018)
- [scikit-learn: Support vector machines](https://scikit-learn.org/stable/modules/svm.html)
