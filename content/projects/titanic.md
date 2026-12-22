## The problem

On 15 April 1912 the Titanic sank, and most of the people on board died. Who survived was not only chance. Build a classifier from the passenger list, beat the obvious rule, and say carefully what the result means.

## What you need

[The workflow](#/learn/ml-workflow), [preparing features](#/learn/preparing-features), [logistic regression](#/learn/logistic-regression) and [precision and recall](#/learn/precision-and-recall).

## The data

891 real passengers in [titanic.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv), in the version distributed with seaborn. Columns: `survived`, `pclass` (1 to 3), `sex`, `age`, `sibsp` (siblings and spouses on board), `parch` (parents and children), `fare` and `embarked`.

## What you will have at the end

A clean pipeline, a table of baselines and models, and an answer to “what may you conclude?” in three sentences.

## Step by step

1. How many values are missing in each column? Is the age missing at random? Compare survival with and without a known age.
2. Baseline 1: everyone dies. Baseline 2: women survive.
3. Make a feature for the size of the family, and one for being a child.
4. Fit logistic regression in a pipeline. Compare by 5-fold cross-validation.
5. Fit a random forest on the same folds.
6. For the better one, print the confusion matrix. Who is misjudged most often?
7. Write your three sentences.

## The mathematics

Is your model really better than “women survive”? Compare fold by fold. With differences $d_1,\dots,d_5$, mean $\bar d$ and standard deviation $s$:

$$
t=\frac{\bar d}{s/\sqrt5}
$$

Values around 2 or less are weak evidence. The folds share training data, so even this is optimistic.

## Starter code

```starter
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv"

def add_features(df):
    """Return a copy of df with the new columns 'family' (people travelling together, including this one) and 'child' (age under 13)."""
    df = df.copy()
    # your code
    return df

def build():
    """Return an unfitted pipeline that accepts the raw columns, gaps included."""
    # your code
    return None
```

```tests
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
df = pd.read_csv(URL)
extra = add_features(df)
assert extra.loc[0, "family"] == 2 and extra["family"].min() == 1
assert "family" not in df.columns, "do not change the table you were given"
assert int(extra["child"].sum()) == 69, "unknown ages are not children"
folds = StratifiedKFold(5, shuffle=True, random_state=0)
rule = ((df["sex"] == "female") == df["survived"]).mean()
score = cross_val_score(build(), df.drop(columns="survived"), df["survived"], cv=folds).mean()
assert score > rule + 0.01, f"yours {score:.3f}, the rule 'women survive' {rule:.3f}"
assert score < 0.9, "too good to be true: look for leakage"
print(f"All tests passed. Model {score:.3f}, 'women survive' {rule:.3f}, 'nobody survives' {1 - df['survived'].mean():.3f}")
```

## Hints

::: hint How do I use my own function inside a pipeline?
`FunctionTransformer(add_features)` as the first step.
:::
::: hint What should I do with the class?
It is a number with an order, but the step from 1 to 2 need not equal the step from 2 to 3. One-hot encode it.
:::
::: hint My forest is no better than logistic regression
With 891 rows that is quite normal. Try `min_samples_leaf=3`. A difference of one percentage point is about nine people.
:::
::: solution One solution, once you have tried
```python One solution
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv"

def add_features(df):
    df = df.copy()
    df["family"] = df["sibsp"] + df["parch"] + 1
    df["child"] = (df["age"] < 13).astype(int)          # a missing age compares as False
    return df

def build():
    prepare = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median", add_indicator=True), ["age", "fare", "family", "child"]),
        ("words", OneHotEncoder(handle_unknown="ignore"), ["sex", "pclass", "embarked"]),
    ])
    return make_pipeline(FunctionTransformer(add_features), prepare, RandomForestClassifier(400, min_samples_leaf=3, random_state=0))

df = pd.read_csv(URL)
folds = StratifiedKFold(5, shuffle=True, random_state=0)
scores = cross_val_score(build(), df.drop(columns="survived"), df["survived"], cv=folds)
print(scores.round(3), "mean", scores.mean().round(3))
```

```output
[0.849 0.831 0.848 0.781 0.792] mean 0.82
```
:::

## Common mistakes

- Using columns such as `alive` or `boat` from other versions of this table. They give the answer away.
- Believing public scores of 100%. The list of survivors is known, so such entries were looked up.
- Writing “being a woman causes survival”. The cause was a decision made by people: women and children first, and more so in some classes than in others.

## Take it further

- Is the model equally good for first and third class?
- Pull the title out of the names (Master, Mrs, Dr) in a version that has them. Does it help beyond `child`?
