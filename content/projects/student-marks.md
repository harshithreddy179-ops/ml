## The problem

A school wants to know early who may need help. From habits and earlier marks, predict the final mark in mathematics. Then answer the harder question: which of your findings may the school act on?

## What you need

[Regression with several inputs](#/learn/multiple-regression), [overfitting](#/learn/overfitting) and [cross-validation](#/learn/cross-validation).

## The data

395 students at two Portuguese secondary schools, in [students.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/students.csv). Real data, collected by P. Cortez and A. Silva and published at the UCI Machine Learning Repository (CC BY 4.0). We kept 15 of the 33 columns and renamed them. Marks run from 0 to 20. `mark_1` and `mark_2` are from the first two terms.

## What you will have at the end

Two models, an *early* one without any marks and a *late* one with them, their honest errors, and a paragraph on what the numbers do not allow you to say.

## Step by step

1. Look at the final marks in a histogram. Something odd happens at 0. What could it be?
2. Baseline: predict the average for everyone.
3. Late model: use all columns. How good is it, and how good would `mark_2` be alone?
4. Early model: leave both earlier marks out. This is the one that could help in September. How good is it?
5. Compare the two honestly. Which question does each of them answer?
6. Look at the weights of the early model. For each of the three largest, write down one explanation that is *not* cause and effect.

## The mathematics

How much of the variation is left to explain? Compare the squared error with that of the average:

$$
R^2=1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}
$$

On people, an $R^2$ of 0.1 to 0.3 is common, and is not a failure. People are not flats.

## Starter code

```starter
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/students.csv"

def columns(when):
    """Return the names of the columns that are known at that time: "early" or "late"."""
    names = list(pd.read_csv(URL, nrows=1).columns)
    # your code: what may the model know in September?
    return names

def honest_mae(when):
    """Return (MAE of your model, MAE of predicting the average), both by 5-fold cross-validation."""
    # your code
    return 99.0, 99.0
```

```tests
early, late = columns("early"), columns("late")
assert "final_mark" not in early and "final_mark" not in late, "the answer may not be a feature"
assert "mark_1" not in early and "mark_2" not in early, "in September there are no marks yet"
assert "mark_2" in late
e, lazy = honest_mae("early")
l, _ = honest_mae("late")
assert 3.0 < lazy < 3.8, "check the baseline: always predict the training average"
assert l < 1.6, f"the late model should be within 1.6 marks, yours is {l:.2f}"
assert e < lazy, f"the early model ({e:.2f}) should beat the average ({lazy:.2f})"
print(f"All tests passed. Early {e:.2f}, late {l:.2f}, average {lazy:.2f}")
```

## Hints

::: hint How do I turn yes and no into numbers?
`pd.get_dummies(df, drop_first=True)` is enough here, because every category column has two values.
:::
::: hint What is odd about the zeros?
38 students have a final mark of 0, and many of them had normal marks in the second term. They probably did not sit the exam. A model of *ability* cannot explain that.
:::
::: hint The early model hardly beats the average
That is the finding. Try a random forest with `min_samples_leaf=5`. If it does not get much better either, the columns do not contain the answer.
:::
::: solution One solution, once you have tried
```python One solution
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/students.csv"

def columns(when):
    names = [c for c in pd.read_csv(URL, nrows=1).columns if c != "final_mark"]
    return names if when == "late" else [c for c in names if c not in ("mark_1", "mark_2")]

def honest_mae(when):
    df = pd.read_csv(URL)
    X, y = pd.get_dummies(df[columns(when)], drop_first=True), df["final_mark"]
    folds = KFold(5, shuffle=True, random_state=0)
    score = lambda m: -cross_val_score(m, X, y, cv=folds, scoring="neg_mean_absolute_error").mean()
    return score(RandomForestRegressor(300, min_samples_leaf=5, random_state=0)), score(DummyRegressor())

for when in ["early", "late"]:
    mine, lazy = honest_mae(when)
    print(f"{when:5}  model {mine:.2f}   average {lazy:.2f}")
```

```output
early  model 3.00   average 3.45
late   model 0.97   average 3.45
```
:::

## Common mistakes

- Reporting only the late model. It is accurate because it was told the mark of the second term.
- “Students who go out less get better marks, so forbid going out.” The table cannot show that.
- Using such a model to decide about a single student. An error of three marks is the difference between failing and passing.

## Take it further

- Predict pass or fail instead (10 or more). Which threshold would you choose if extra lessons are cheap?
- Check whether the errors are larger for some groups of students than for others. Why does that matter?
