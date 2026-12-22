## The problem

A friend wants to sell a flat in Bengaluru and asks what it is worth. Build a model that names a price from size, rooms, age, distance to the metro and area, and that also says how far off it usually is. Then explain its three worst mistakes.

## What you need

The lessons on [several inputs](#/learn/multiple-regression), [preparing features](#/learn/preparing-features) and [cross-validation](#/learn/cross-validation). pandas and scikit-learn.

## The data

900 flats in [houses.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/houses.csv). **These flats are simulated.** The area names are real, the prices are not, so do not use the result to buy anything. Simulated data has one advantage: it contains planted faults, and we can check whether you found them. Prices are in lakh (1 lakh = 100,000 rupees).

## What you will have at the end

A pipeline that turns a raw row into a price, an honest error in lakh, a table comparing three models, and a page explaining the worst errors.

## Step by step

1. Load the data. What is missing? What is the smallest size, and can it be true?
2. Decide what to do with flats of less than 60 square feet per bedroom. Write the reason down.
3. Hold out 20% as a test set. Do not look at it.
4. Baseline: always predict the median price. What is its MAE?
5. Second baseline: the median price per square foot of the *area*, times the size. This is what an estate agent does.
6. Build a pipeline: fill the gaps, one-hot encode the area, fit ridge regression to the **logarithm** of the price.
7. Compare with a boosted tree model by cross-validation.
8. Open the test set once. Then list the three largest errors, and explain each.

## The mathematics

Why the logarithm? Prices multiply: a better area adds a *percentage*, not a fixed amount. The logarithm turns products into sums, and a linear model is a sum:

$$
\ln(\text{price})=\ln(\text{rate})+\ln(\text{size})+\dots
$$

A weight of 0.05 in this model means about 5% more. Undo it at the end with $e^{\hat y}$.

## Starter code

```starter
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/houses.csv"

def load():
    """Return the cleaned table, without impossible sizes."""
    df = pd.read_csv(URL)
    # your code: remove rows whose size cannot be true
    return df

def build():
    """Return an unfitted pipeline with fit(X, y) and predict(X). y is the price in lakh."""
    # your code
    return None
```

```tests
import numpy as np
from sklearn.model_selection import train_test_split
df = load()
assert 880 <= len(df) < 900, "some rows have impossible sizes, but only a few"
assert (df["size_sqft"] / df["bedrooms"]).min() > 60
X, y = df.drop(columns="price_lakh"), df["price_lakh"]
A, B, a, b = train_test_split(X, y, test_size=0.2, random_state=1)
model = build().fit(A, a)
mae = np.abs(model.predict(B) - b).mean()
lazy = np.abs(a.median() - b).mean()
assert mae < 0.35 * lazy, f"MAE {mae:.1f} lakh, the median alone gives {lazy:.1f}"
new = B.iloc[[0]].assign(area="Atlantis")
assert np.isfinite(model.predict(new)[0]), "an unknown area must not break it"
print(f"All tests passed. MAE {mae:.1f} lakh, always-the-median {lazy:.1f} lakh")
```

## Hints

::: hint How do I find impossible sizes?
Divide the size by the number of bedrooms and sort. A handful of values are about eleven times too small. Someone typed square metres.
:::
::: hint Which columns need which treatment?
`area` is a category: `OneHotEncoder(handle_unknown="ignore")`. The rest are numbers: `SimpleImputer(strategy="median")`, then a scaler. Join them with `ColumnTransformer`.
:::
::: hint How do I predict the logarithm without forgetting to undo it?
`TransformedTargetRegressor(regressor=..., func=np.log, inverse_func=np.exp)` does both.
:::
::: hint My linear model on the log price is still poor
The price is proportional to size, so give the model the *logarithm* of size as well.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/houses.csv"

def load():
    df = pd.read_csv(URL)
    return df[df["size_sqft"] / df["bedrooms"] > 60].reset_index(drop=True)

def build():
    prepare = ColumnTransformer([
        ("size", make_pipeline(FunctionTransformer(np.log), StandardScaler()), ["size_sqft"]),
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["bedrooms", "bathrooms", "age_years", "metro_km"]),
        ("area", OneHotEncoder(handle_unknown="ignore"), ["area"]),
    ])
    line = make_pipeline(prepare, RidgeCV(alphas=np.logspace(-3, 3, 13)))
    return TransformedTargetRegressor(regressor=line, func=np.log, inverse_func=np.exp)

df = load()
X, y = df.drop(columns="price_lakh"), df["price_lakh"]
print("rows", len(df), " MAE by cross-validation", round(-cross_val_score(build(), X, y, cv=5, scoring="neg_mean_absolute_error").mean(), 1), "lakh")
```

```output
rows 894  MAE by cross-validation 7.5 lakh
```
:::

## Common mistakes

- Computing the median price per area on all rows, test rows included. That is leakage.
- Judging by R² alone. “0.95” means nothing to the seller. “Usually within 7 lakh” does.
- Deleting every expensive flat as an outlier. Rare is not wrong.

## Take it further

- Give a range instead of a number, with quantile regression (`HistGradientBoostingRegressor(loss="quantile", quantile=0.1)`).
- Which feature could you leave out at almost no cost?
- Repeat it with real data, such as the [Ames housing data](https://www.openml.org/d/42165). What becomes harder?
