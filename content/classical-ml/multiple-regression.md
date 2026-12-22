## What are we learning?

[Linear regression](#/learn/linear-regression) with one input gave a line. Now there are several inputs at once. You will also learn three ways to measure the error, and what a weight does and does not mean.

## Why does it matter?

Prices, demand, energy use: nearly everything depends on several things together. And a table of weights is one of the few models that people in court, in a hospital or on a board can read.

## The idea in plain words

Every feature gets its own weight. The prediction is a sum:

> price = base + (weight for size × size) + (weight for age × age) + …

Each weight answers a careful question: *if this feature goes up by one and all the others stay the same, how much does the prediction change?*

::: analogy A bill
A bill has a fixed charge and several lines, each a quantity times a rate. Regression sees thousands of quantities and totals, and works out the rates.
:::

The words “all the others stay the same” matter. Bigger flats have more bedrooms. In a table of flats, the weight for bedrooms can even be negative: among flats *of the same size*, the one with more bedrooms has smaller rooms.

## See it happen

In this laboratory there is one input, so that you can see the errors. Compare how a single far-off point pulls the squared error and the absolute error.

@lab regression {"compact":true}

1. Drag one point far from the line. The squared error rises much faster than the absolute error.
2. Watch the fitted line turn towards that single point.

## The mathematics

Put the $n$ rows into a matrix $X$, with a column of ones for the base. Then all predictions at once are

$$
\hat y = Xw
$$

and the weights with the smallest squared error solve the **[[normal-equations|normal equations]]**:

$$
X^\top X\,w = X^\top y
$$

Where does that come from? The [gradient](#/learn/gradients) of $\lVert Xw-y\rVert^2$ is $2X^\top(Xw-y)$. Set it to zero. In words: the errors must be at right angles to every column, so nothing in any feature could still explain them.

**Three measures of error**, with $e_i = \hat y_i-y_i$:

$$
\text{MSE}=\frac1n\sum e_i^2\qquad \text{MAE}=\frac1n\sum|e_i|\qquad R^2 = 1-\frac{\sum e_i^2}{\sum(y_i-\bar y)^2}
$$

- **[[mean-absolute-error|MAE]]** is in the units of the answer and stays calm when a few errors are huge.
- **[[mean-squared-error|MSE]]** punishes large errors. Its root, RMSE, is back in the original units.
- **[[r-squared|R²]]** compares with always predicting the average. 1 is perfect, 0 is no better than the average, and it can be negative on new data.

## A worked example

True values 10, 20, 30. Predictions 12, 18, 33. Errors 2, −2, 3.

- MAE $= (2+2+3)/3 = 2.33$
- MSE $= (4+4+9)/3 = 5.67$, RMSE $= 2.38$
- Around the mean 20, the squares are $100+0+100 = 200$. So $R^2 = 1-17/200 = 0.915$.

If the last prediction had been 40 instead of 33, MAE would rise to 4.67 and MSE to 36. One bad error multiplied MSE by six and MAE by two.

## Build it from scratch

```python Several weights from the normal equations
import numpy as np

rng = np.random.default_rng(0)
size = rng.uniform(500, 2000, 200)                 # square feet
age = rng.uniform(0, 30, 200)
price = 12 + 0.06 * size - 0.8 * age + rng.normal(0, 6, 200)    # we know the truth here

X = np.column_stack([np.ones(200), size, age])
w = np.linalg.solve(X.T @ X, X.T @ price)
print("weights", w.round(3))

error = X @ w - price
print("MAE ", np.abs(error).mean().round(2))
print("RMSE", np.sqrt((error ** 2).mean()).round(2))
print("R2  ", (1 - (error ** 2).sum() / ((price - price.mean()) ** 2).sum()).round(3))
print("errors at right angles to every column:", np.allclose(X.T @ error, 0, atol=1e-6))
```

```output
weights [11.71   0.06  -0.756]
MAE  4.71
RMSE 5.94
R2   0.957
errors at right angles to every column: True
```

The recovered weights are close to 12, 0.06 and −0.8, the numbers that made the data.

## The same thing with a library

```python Flats, with a surprise in the weights
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/houses.csv")   # simulated flats
df = df[df["size_sqft"] > 250].dropna()
y = df["price_lakh"]
for cols in [["bedrooms"], ["bedrooms", "size_sqft"], ["bedrooms", "size_sqft", "age_years", "metro_km"]]:
    A, B, a, b = train_test_split(df[cols], y, test_size=0.25, random_state=0)
    model = LinearRegression().fit(A, a)
    p = model.predict(B)
    print(f"bedrooms weight {model.coef_[0]:6.1f}   MAE {mean_absolute_error(b, p):.1f}   R2 {r2_score(b, p):.2f}")
```

```output
bedrooms weight   28.9   MAE 28.1   R2 0.29
bedrooms weight    3.5   MAE 25.7   R2 0.41
bedrooms weight    4.4   MAE 24.9   R2 0.45
```

These flats are simulated, but the effect is real and common. Alone, a bedroom seems to be worth a great deal. Once size is in the model, little of that is left, because bedrooms were only standing in for size. The remaining error is mostly the neighbourhood, which this model has not been told. You will add it in the [house price project](#/projects/house-prices).

## Common mistakes

::: mistake Reading weights as causes
“Each extra bedroom adds 29 lakh” is a statement about this table, not about what happens if you put up a wall. Weights describe. They do not promise what an action would do.
:::

- **Comparing weights in different units.** 0.06 per square foot is not less important than 0.8 per year. Standardize first.
- **Two features that say the same thing.** With size in square feet and in square metres, the weights can be anything as long as they add up. This is called [[collinearity]].
- **Trusting R² on training data.** Adding any column, even random numbers, never lowers it.

## Try it yourself

```exercise
{"id":"predict","q":"A model says: price = 20 + 0.05 × size − 1.5 × age. What is the price for size 1,200 and age 10?","answer":65,"tolerance":0.001,"slips":[{"value":95,"say":"The age term is subtracted."},{"value":45,"say":"Add the base of 20."}],"hints":["0.05 × 1200 = 60"],"solution":["20 + 60 − 15 = 65"]}
```

```exercise
{"id":"r2","q":"The sum of squared errors is 30, and the sum of squares around the mean is 120. What is R²?","answer":0.75,"tolerance":0.001,"slips":[{"value":0.25,"say":"That is the share left unexplained."},{"value":4,"say":"Divide the errors by the total, not the reverse."}],"hints":["1 − 30/120"],"solution":["1 − 0.25 = 0.75"]}
```

## Check your understanding

```quiz
[
 {"id":"q1","q":"On a test set, R² is −0.3. What does that mean?","options":[
  {"t":"A calculation error, since squares are positive","why":"R² is one minus a ratio, and the ratio can exceed 1."},
  {"t":"The features are negatively correlated with the answer","why":"A negative weight would handle that."},
  {"t":"Predicting the average would have been better","ok":true,"why":"The model’s squared errors are 1.3 times those of the average."}]},
 {"id":"q2","q":"Being 60 minutes late is far more than twice as bad as being 30 minutes late. Which measure fits?","options":[
  {"t":"MSE","ok":true,"why":"Squaring makes the large error count four times as much."},
  {"t":"MAE","why":"It counts 60 as exactly twice 30."},
  {"t":"R²","why":"It is a relative score built on squares, but it does not say how many minutes."}]},
 {"id":"q3","q":"You add a column of random numbers to a linear regression. What happens to R² on the training data?","options":[
  {"t":"It falls","why":"The model can always ignore the column with weight 0, so it cannot get worse."},
  {"t":"It rises slightly or stays the same","ok":true,"why":"Some accidental agreement is always found. That is why the score must come from new data."},
  {"t":"It has no value in this case","why":"Nothing prevents the calculation."}]}
]
```

## Summary

- One weight per feature, plus a base.
- A weight is the effect with the other features held still. It is not a cause.
- MAE speaks in units, MSE fears large errors, R² compares with the average.
- Judge all three on rows the model did not see.

## Further reading

- [An Introduction to Statistical Learning](https://www.statlearning.com/), chapter 3. The book is free.
- [scikit-learn: Linear models](https://scikit-learn.org/stable/modules/linear_model.html)
