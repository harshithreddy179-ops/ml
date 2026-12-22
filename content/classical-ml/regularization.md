## What are we learning?

How to bend a straight model into curves with **polynomial features**, and how to stop it from bending too much with a penalty on large weights: **[[ridge]]** and **[[lasso]]**.

After this lesson you can:

- bend a straight model with powers of $x$,
- calm it down with a penalty, and say how ridge and lasso differ,
- let cross-validation choose the strength of the penalty.

## Why does it matter?

[[regularization|Regularization]] is the most widely used cure for overfitting. The same penalty as in ridge appears in neural networks under the name *weight decay*. And lasso does something no other simple method does: it tells you which features you can throw away.

## The idea in plain words

**Polynomial regression** is linear regression with extra columns. Give the model $x$, $x^2$ and $x^3$, and a weighted sum of them is a curve. The model is still linear *in its weights*, so nothing new has to be learned to fit it.

The trouble is that wild curves need huge weights that nearly cancel each other. So charge rent for weight:

> total cost = error + λ × size of the weights

A weight is now used only if it earns more than it costs.

::: analogy Packing under a weight limit
Without a limit you pack everything, including three umbrellas. With a fee per kilogram you take what is useful. Ridge makes everything a little lighter. Lasso leaves things at home.
:::

## See it happen

First, calm a wild curve. Move **Penalty** from 0 upwards.

@lab overfit {"degree":12}

Then see why the two penalties behave differently. Drag the blue point, which is the best answer *without* a penalty.

@lab shrink {"kind":"lasso"}

1. With lasso, raise λ. The orange point slides along and then sits exactly on an axis: one weight is zero.
2. Switch to ridge. The point moves towards the centre but never lands on an axis.

The corner of the diamond is the whole secret. Growing rings of equal error tend to touch a pointed shape at its points, and at a point one weight is zero.

## The mathematics

$$
\text{ridge:}\quad \min_w \lVert Xw-y\rVert^2+\lambda\sum_j w_j^2
$$

$$
\text{lasso:}\quad \min_w \lVert Xw-y\rVert^2+\lambda\sum_j |w_j|
$$

::: symbols
$\min_w$ | the minimum over w | choose the weights that make the whole expression as small as possible
$\lVert Xw-y\rVert^2$ | the squared length of X w minus y | the sum of all squared errors
$\lambda$ | lambda | the rent for weight. With 0 there is no penalty at all
$\sum_j w_j^2$ | the sum of the squared weights | what ridge charges
$\sum_j \|w_j\|$ | the sum of the sizes | what lasso charges
:::

Ridge has an exact solution. The penalty adds λ to the diagonal:

$$
w = (X^\top X+\lambda I)^{-1}X^\top y
$$

::: symbols
$I$ | the identity matrix | ones on the diagonal and zeros elsewhere, so $\lambda I$ adds $\lambda$ to every number on the diagonal
$(\ldots)^{-1}$ | the inverse of | the matrix that undoes the one in the brackets
$X^\top y$ | X transpose y | how strongly each feature goes along with the answers
:::

This also repairs [[collinearity]], because $X^\top X+\lambda I$ can always be inverted.

Lasso has no such formula, but one weight at a time it has. If all other weights stay fixed and the column has $\sum x^2 = z$, the best value is

$$
w = \frac{S(\rho,\ \lambda/2)}{z},\qquad S(\rho,t)=\operatorname{sign}(\rho)\,\max(|\rho|-t,\,0)
$$

::: symbols
$\rho$ | rho | how strongly this feature goes along with what the others leave unexplained
$z$ | z | the sum of the squares in its column
$S(\rho,t)$ | S of rho and t | pull $\rho$ towards zero by $t$. If it gets there, it stays at zero
$\operatorname{sign}(\rho)$ | the sign of rho | $+1$ for positive, $-1$ for negative numbers
$\max(\ldots,\,0)$ | the larger of the two | never less than zero
:::

where $\rho$ is what the weight would explain by itself. $S$ is called **soft thresholding**: pull towards zero by $t$, and stop at zero.

The slopes tell the same story. The slope of $w^2$ is $2w$, which fades as $w$ shrinks, so ridge loses interest. The slope of $|w|$ is 1 all the way down, so lasso keeps pushing until the weight is gone.

::: check You set λ to an enormous value. What does the model predict?
The average, for everybody. Every weight is now far too expensive, so all of them end up at zero, or very close to it with ridge. Only the base is free. So λ = 0 is plain regression, a huge λ is “always the average”, and the useful models lie in between.
:::

## A worked example

One weight, with $z=1$ and $\rho = 3$, so without a penalty $w=3$. Take $\lambda=2$.

- Ridge: $w = 3/(1+2) = 1$.
- Lasso: $w = 3-1 = 2$.

Now a weak feature with $\rho=0.8$.

- Ridge: $0.8/3 = 0.27$. Small, but still there.
- Lasso: $|0.8| - 1 < 0$, so $w=0$. Gone.

## Build it from scratch

```python Ridge by formula, lasso one weight at a time
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 6))
true = np.array([3.0, -2.0, 0, 0, 0.4, 0])          # three features do nothing
y = X @ true + rng.normal(0, 1, 60)

def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

def lasso(X, y, lam, sweeps=200):
    w = np.zeros(X.shape[1])
    for _ in range(sweeps):
        for j in range(len(w)):
            rest = y - X @ w + X[:, j] * w[j]                 # what the others leave
            rho, z = X[:, j] @ rest, X[:, j] @ X[:, j]
            w[j] = np.sign(rho) * max(abs(rho) - lam / 2, 0) / z
    return w

np.set_printoptions(suppress=True)
print("truth", true)
print("plain", ridge(X, y, 0).round(2))
print("ridge", ridge(X, y, 40).round(2))
print("lasso", lasso(X, y, 40).round(2) + 0.0)
```

```output
truth [ 3.  -2.   0.   0.   0.4  0. ]
plain [ 3.04 -2.06 -0.14 -0.01  0.4  -0.18]
ridge [ 1.89 -1.18  0.09 -0.06  0.32 -0.07]
lasso [ 2.77 -1.7   0.    0.    0.01  0.  ]
```

::: lines
X = … y = | 60 examples with six features. Three of them do nothing, and one is weak
def ridge … return np.linalg.solve | The formula. `np.eye` makes the identity matrix
def lasso … w = np.zeros | All weights start at zero
for _ in range(sweeps): … rho, z = | Go round the weights again and again. Take one of them out, and look at what is left for it to explain
w[j] = np.sign | Soft thresholding, as in the formula above
np.set_printoptions … print("lasso" | The same data, three answers. `+ 0.0` only turns −0 into 0
:::

Lasso set the useless features to exactly zero. It paid a price: the useful weights are smaller than the truth, and the weak real feature may be lost as well.

## The same thing with a library

In scikit-learn λ is called `alpha`. For lasso it is defined with a factor $\frac{1}{2n}$ in front of the error, so numbers from one source cannot be copied into another.

```python Let cross-validation choose the strength
import numpy as np
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(2)
x = rng.uniform(-1, 1, (30, 1))
y = np.sin(3 * x[:, 0]) + rng.normal(0, 0.25, 30)
grid = np.logspace(-4, 2, 40)

print("       error  largest weight  weights used")
for name, last in [("plain", LinearRegression()),
                   ("ridge", RidgeCV(alphas=grid)),
                   ("lasso", LassoCV(alphas=grid, max_iter=200_000, cv=5))]:
    model = make_pipeline(PolynomialFeatures(12, include_bias=False), StandardScaler(), last)
    error = -cross_val_score(model, x, y, cv=5, scoring="neg_mean_squared_error").mean()
    w = model.fit(x, y)[-1].coef_
    print(f"{name}  {error:5.3f}  {np.abs(w).max():14.1f}  {np.sum(np.abs(w) > 1e-8):12}")
```

```output
       error  largest weight  weights used
plain  0.673            60.7            12
ridge  0.333             1.3            12
lasso  0.073             1.4             5
```

::: lines
x = … y = | 30 noisy points on a wave
grid = | 40 strengths from 0.0001 to 100. Each is the same factor larger than the one before
for name, last in … ("lasso", | Three ways to end the same pipeline. `RidgeCV` and `LassoCV` try every strength and keep the best one
model = make_pipeline | Powers of `x` up to 12, then scaling, then the model
error = | The average over five folds. scikit-learn reports errors as negative numbers, so that larger is always better, and the minus turns that round
w = … print(f"{name} | Train on all points and look at the weights
:::

The same twelve powers of $x$ are available to all three models. Only the penalty differs.

## Common mistakes

::: mistake Not scaling first
A feature measured in kilometres needs a weight a thousand times larger than the same feature in metres, so it pays a thousand times more rent. Standardize, then penalise.
:::

- **Penalising the base.** The constant should be free, otherwise the predictions are pulled towards zero. Libraries leave it out for you.
- **Believing lasso’s choice blindly.** If two features carry the same information, it keeps one, almost at random.
- **Choosing λ on the training error.** The answer would always be 0.

## Try it yourself

```exercise
{"id":"ridge1","level":1,"q":"One feature with $\\sum x^2 = 4$ and $\\sum xy = 12$. What is the ridge weight for $\\lambda = 2$?","answer":2,"tolerance":0.001,"slips":[{"value":3,"say":"That is without a penalty."},{"value":1,"say":"λ is added to the bottom. It is not subtracted from the top."}],"hints":["$\\sum xy\\,/\\,(\\sum x^2+\\lambda)$"],"solution":["$12/(4+2) = 2$"]}
```

```exercise
{"id":"lasso1","level":2,"q":"Same numbers, but lasso with $\\lambda = 8$. What is the weight?","answer":2,"tolerance":0.001,"slips":[{"value":1,"say":"The threshold is λ/2 = 4, not 8."},{"value":3,"say":"That is without a penalty."}],"hints":["Subtract λ/2 from 12, then divide by 4."],"solution":["$(12-4)/4 = 2$"]}
```

```exercise
{"id":"gone","level":3,"q":"For one feature, $z = 4$ and $\\rho = 3$. What is the smallest $\\lambda$ for which lasso sets its weight to exactly zero?","answer":6,"tolerance":0.001,"slips":[{"value":3,"say":"The threshold is λ/2, not λ."},{"value":12,"say":"z only divides the result. It does not decide whether the result is zero."}],"hints":["The weight is zero when $|\\rho|$ is not larger than $\\lambda/2$.","$\\lambda/2 = 3$"],"solution":["The weight becomes zero as soon as $\\lambda/2 \\ge 3$, so at $\\lambda = 6$.","With ridge the weight would be $3/(4+6) = 0.3$. It shrinks for ever and never reaches zero."]}
```

**A larger challenge.** In the notebook, plot all six weights against $\lambda$, from 0.1 to 1,000 on a logarithmic axis, once for ridge and once for lasso. In which order do the lasso weights disappear? This picture is called a regularization path.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Is $y = w_0 + w_1x + w_2x^2$ a linear model?","options":[
  {"t":"No, its graph is a curve","why":"Curved in x, but the word refers to the weights."},
  {"t":"Yes, it is linear in the weights","ok":true,"why":"Treat x and x² as two columns and it is ordinary linear regression."},
  {"t":"Only if $w_2 = 0$","why":"The method of fitting is the same for any w₂."}]},
 {"id":"q2","q":"What happens to a ridge model as λ becomes enormous?","options":[
  {"t":"It predicts about the average for everything","ok":true,"why":"All weights go to zero and only the free constant is left."},
  {"t":"It overfits","why":"That is what happens near λ = 0."},
  {"t":"Its weights grow","why":"The penalty pushes them down."}]},
 {"id":"q3","q":"You have 5,000 features and believe about 20 matter. Which do you try first?","options":[
  {"t":"Plain linear regression","why":"With many features it will fit the noise."},
  {"t":"Ridge","why":"It works, but keeps all 5,000 weights."},
  {"t":"Lasso","ok":true,"why":"It is built for exactly this belief: most weights are zero."}]}
]
```

## Summary

- Extra columns such as $x^2$ let a linear model bend.
- A penalty trades a little bias for much less variance.
- Ridge shrinks every weight. Lasso sets some to zero.
- Scale the features, and choose λ by cross-validation.

## Further reading

- [Tibshirani, Regression Shrinkage and Selection via the Lasso](https://www.jstor.org/stable/2346178), the original paper.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), section 3.4. Free online.
