## What are we learning?

**[[boosting|Boosting]]**: build a strong model from weak ones by letting each new one repair what the others got wrong. We will do it with small trees, as **gradient boosting** does, and see what XGBoost adds.

After this lesson you can:

- carry out a round of boosting by hand,
- say how boosting differs from a forest,
- set the learning rate, the size of the trees and their number in a sensible order.

## Why does it matter?

On tables of data, boosted trees are among the strongest models known, and win a large share of competitions. They rank search results, price insurance and spot fraud. They are also easier to overfit than a forest, so it pays to understand the dials.

## The idea in plain words

Start by predicting the average for everyone. Look at what is left over, the errors. Train a tiny tree to predict *the errors*. Add a small part of its answer to the prediction. Look at what is left over now. Repeat.

::: analogy Sculpting
A forest asks a hundred people to carve the whole statue and averages the results. Boosting passes one statue from hand to hand. Each person fixes only the largest remaining fault, with a few careful strokes.
:::

| | Forest | Boosting |
|---|---|---|
| Trees | Deep, independent | Small, one after another |
| Repairs mainly | Variance | Bias |
| Too many trees | Harmless | Overfits |

## See it happen

Above, the model so far. Below, what is left over, and the tree that will be added next.

@lab boosting {}

1. Press **Add one tree** ten times, slowly. See how each new tree follows the pattern in the leftovers.
2. Move **Trees** to 200. The training error keeps falling. What does the error on new points do?
3. Set the learning rate to 0.05. It needs many more trees, and the best error is usually lower or as good.

## The mathematics

After $m$ rounds the model is $F_m$. The next tree $h$ is added in part:

$$
F_{m+1}(x)=F_m(x)+\eta\,h(x)
$$

::: symbols
$F_m(x)$ | F m of x | the prediction after $m$ trees
$h(x)$ | h of x | the answer of the new tree
$\eta$ | eta | the learning rate: how much of that answer is added
:::

$\eta$ is the **learning rate**. What should $h$ learn? For the squared error $L=\frac12(y-F)^2$, the slope with respect to the prediction is

$$
-\frac{\partial L}{\partial F}=y-F
$$

::: symbols
$F$ | F | the current prediction for one row, treated as something that can be moved
$-\frac{\partial L}{\partial F}$ | minus the slope of L by F | the direction in which the prediction should move to lower the loss
$y-F$ | y minus F | the leftover: truth minus prediction
:::

which is exactly the leftover error. So fitting the leftovers is [gradient descent](#/learn/gradient-descent), with one twist: the steps are not taken in the space of weights, but in the space of *predictions*. Each tree is one step.

::: check After five trees the model predicts 42 for a flat that costs 40. What should the next tree learn for this row?
The leftover, $40 - 42 = -2$. It is negative because the prediction is too high. The model never throws a tree away. It corrects earlier mistakes by adding small opposite ones.
:::

That is what makes it general. Choose another loss, compute its slope for each row, fit a tree to that. For classification with log loss, the slope is $y-\hat p$.

**What XGBoost adds.** It uses the curvature of the loss as well as the slope. With $G$ and $H$ the sums of slopes and curvatures in a leaf, the best value for that leaf and the gain of a split are

$$
w^*=-\frac{G}{H+\lambda}
$$

$$
\text{gain}=\tfrac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\right]-\gamma
$$

::: symbols
$G,\; H$ | G and H | the slopes and the curvatures of all rows in a leaf, added up. For the squared error, $H$ is simply the number of rows
$w^*$ | w star | the best value for this leaf
$G_L,\; G_R$ | G left, G right | the same sums for the two sides of a split
$\lambda$ | lambda | the larger it is, the more the leaf values are pulled towards zero
$\gamma$ | gamma | the price of one more leaf. A split that gains less is not made
:::

$\lambda$ is a ridge penalty on the leaf values, and $\gamma$ is a price for every extra leaf. Add random subsets of rows and columns, a learned direction for missing values, and very careful engineering. LightGBM and CatBoost are close relatives.

## A worked example

Three flats cost 10, 20 and 60. The learning rate is 0.5.

1. Start: the average, 30, for all. Leftovers: −20, −10, 30.
2. The best tree with one question puts the third flat on its own side: −15 for the first two, 30 for the third.
3. Add half: predictions 22.5, 22.5 and 45.
4. New leftovers: −12.5, −2.5 and 15. The squared error fell from 1,400 to 387.5.

## Build it from scratch

```python Boosting with very small trees
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
truth = lambda x: np.sin(2 * x) + 0.5 * (x > 2)
x = rng.uniform(0, 4, (120, 1));  y = truth(x[:, 0]) + rng.normal(0, 0.3, 120)
xv = rng.uniform(0, 4, (1000, 1)); yv = truth(xv[:, 0]) + rng.normal(0, 0.3, 1000)

for rate in [1.0, 0.1]:
    F, Fv = np.full(120, y.mean()), np.full(1000, y.mean())
    history = []
    for m in range(600):
        tree = DecisionTreeRegressor(max_depth=2).fit(x, y - F)      # learn what is left over
        F += rate * tree.predict(x)
        Fv += rate * tree.predict(xv)
        history.append(np.mean((yv - Fv) ** 2))
    best = int(np.argmin(history))
    print(f"rate {rate}: best validation error {history[best]:.3f} after {best + 1} trees, {history[-1]:.3f} after 600 (training {np.mean((y - F) ** 2):.3f})")
```

```output
rate 1.0: best validation error 0.139 after 4 trees, 0.187 after 600 (training 0.000)
rate 0.1: best validation error 0.111 after 45 trees, 0.166 after 600 (training 0.003)
```

::: lines
truth = … xv = | 120 noisy points to learn from, and 1,000 fresh ones to check with
F, Fv = | The start: the average, for everybody
tree = | A small tree learns what is left over
F += … Fv += | Add a part of its answer, for the training points and for the fresh ones
history.append … best = | Note the error on the fresh points after every tree, and find the lowest
:::

The noise has variance 0.09, so no model can do better than that for long.

## The same thing with a library

`HistGradientBoosting` groups the values of each feature into at most 255 bins, the same trick that makes LightGBM and XGBoost fast. It can stop by itself when a held-out part no longer improves.

```python Early stopping
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/houses.csv")   # simulated flats
df = df[df["size_sqft"] > 250]
X, y = df.drop(columns="price_lakh").assign(area=df["area"].astype("category")), df["price_lakh"]
A, B, a, b = train_test_split(X, y, test_size=0.25, random_state=0)

boost = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=2000, early_stopping=True, categorical_features="from_dtype", random_state=0).fit(A, a)
print("boosting  MAE", round(mean_absolute_error(b, boost.predict(B)), 1), " trees used", boost.n_iter_)

numbers = lambda d: pd.get_dummies(d).fillna(d.median(numeric_only=True))
forest = RandomForestRegressor(300, random_state=0).fit(numbers(A), a)
print("forest    MAE", round(mean_absolute_error(b, forest.predict(numbers(B))), 1))
line = LinearRegression().fit(numbers(A), a)
print("line      MAE", round(mean_absolute_error(b, line.predict(numbers(B))), 1))
```

```output
boosting  MAE 9.4  trees used 113
forest    MAE 9.7
line      MAE 9.7
```

::: lines
df = pd.read_csv … A, B, a, b = | Simulated flats. `area` is marked as a category, so that the trees may split it as one
boost = | Up to 2,000 trees, but training stops when a part that was set aside no longer improves
print("boosting | It stopped after 113 trees
numbers = … print("forest | The forest needs plain numbers without gaps: one column for each area, and gaps filled with the median
line = … print("line | The simplest rival of all
:::

XGBoost has the same interface: `from xgboost import XGBRegressor`, then `fit` and `predict`.

## Common mistakes

::: mistake Choosing the number of trees by the training error
It falls for ever. Use early stopping on a validation part. If you change the learning rate, the best number of trees changes with it.
:::

- **Deep trees.** Boosting wants weak members. Depths of 2 to 8 are usual.
- **Tuning ten dials at once.** Fix the learning rate at 0.05 to 0.1, use early stopping, then tune the size of the trees.
- **Outliers with squared error.** Their leftovers are huge, and tree after tree chases them. Use the absolute error or the Huber loss.

**Strengths:** top accuracy on tables, handles missing values and mixed types. **Weaknesses:** more dials, can overfit, cannot extrapolate. **Use it** when you need the last few percent on a table. **It fails** on noisy labels, which it tries to repair for ever, and on images or raw text, where neural networks are better.

## Try it yourself

```exercise
{"id":"update","level":1,"q":"The model predicts 50, the truth is 80. A tree predicts the leftover perfectly. The learning rate is 0.1. What is the new prediction?","answer":53,"tolerance":0.001,"slips":[{"value":80,"say":"Only a tenth of the correction is added."},{"value":58,"say":"Take a tenth of the leftover 30, not of 80."}],"hints":["50 + 0.1 × 30"],"solution":["53"]}
```

```exercise
{"id":"leaf","level":2,"q":"In an XGBoost leaf the slopes add up to $G=-12$, the curvatures to $H=5$, and $\\lambda=1$. What is the leaf value?","answer":2,"tolerance":0.001,"slips":[{"value":-2,"say":"There is a minus sign in the formula."},{"value":2.4,"say":"Add λ to H."}],"hints":["$-G/(H+\\lambda)$"],"solution":["$12/6 = 2$"]}
```

```exercise
{"id":"round","level":3,"q":"Go one round further in the worked example, with the same question and the same learning rate of 0.5. What does the model predict for the *first* flat now?","answer":18.75,"tolerance":0.01,"slips":[{"value":16.25,"say":"The first two flats share a leaf, so the tree gives both the average of their leftovers."},{"value":15,"say":"Only half of the correction is added."}],"hints":["The leftovers of the first two flats are −12.5 and −2.5.","Their average is −7.5. Add half of it to 22.5."],"solution":["The leaf with the first two flats answers $(-12.5 - 2.5)/2 = -7.5$.","$22.5 + 0.5 \\times (-7.5) = 18.75$. The flat costs 10. A single question can never separate it from the second flat, so later trees need another question."]}
```

**A larger challenge.** In the notebook, replace the squared error by the absolute error. The slope for each row is then only the sign of its leftover, +1 or −1. Add five wild outliers to the training points and compare the two versions. Which one chases them?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does the 50th tree in gradient boosting learn to predict?","options":[
  {"t":"The original labels, on a random sample of rows","why":"That is what trees in a forest do."},
  {"t":"What the first 49 trees together still get wrong","ok":true,"why":"More exactly, the downhill slope of the loss at the current predictions."},
  {"t":"The errors of the 49th tree alone","why":"It looks at the error of the whole sum."}]},
 {"id":"q2","q":"You halve the learning rate. What should you do with the number of trees?","options":[
  {"t":"Roughly double it, or use early stopping","ok":true,"why":"Smaller steps need more of them."},
  {"t":"Halve it as well","why":"The model would stop far from the answer."},
  {"t":"Leave it","why":"The model would probably be undertrained."}]},
 {"id":"q3","q":"Some labels in your data are simply wrong. Which model suffers more?","options":[
  {"t":"The random forest","why":"Averaging dampens single wrong labels."},
  {"t":"Both the same","why":"They react to errors in opposite ways."},
  {"t":"Boosting","ok":true,"why":"It concentrates on whatever is still wrong, and wrong labels always stay wrong."}]}
]
```

## Summary

- Each small tree fits what is left over. Add a fraction of it.
- It is gradient descent, with trees as steps.
- Small learning rate, small trees, early stopping.
- Forests lower variance. Boosting lowers bias.

## Further reading

- [Friedman, Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451)
- [XGBoost documentation: Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
