## What are we learning?

How to turn a real table into numbers a model can use: filling gaps, putting columns on the same scale, and turning words into columns. And how to do it without letting the test set whisper to the model.

After this lesson you can:

- fill gaps, scale numbers, and turn words into columns,
- say which models need scaling, and why,
- keep the test set out of every calculation with a pipeline.

## Why does it matter?

Models see only numbers. They do not know that 1,500 square feet and 3 bedrooms are measured in different units, or that “Pune” is not larger than “Delhi”. If you do not say so, they will draw the wrong conclusion with great confidence.

## The idea in plain words

Three repairs cover most tables.

- **Missing values.** Fill the gap with something harmless, such as the median, and add a column that says “this was missing”. The fact that a value is missing is often information.
- **[[feature-scaling|Scaling]].** Subtract the mean and divide by the standard deviation, so that every column is about the same size.
- **Categories.** One column per category, with 0 or 1. This is called **[[one-hot|one-hot encoding]]**.

::: analogy Judges with different scales
One judge scores from 0 to 10, another from 0 to 100. Add the scores and the second judge decides everything. Not because their opinion is better, but because their numbers are bigger.
:::

There is one rule above all others: **everything you learn from data, you learn from the training part only.** The median, the mean, the list of cities. If you compute them on the whole table, the test rows have taken part in the training.

::: check The training ages have a median of 28, the test ages one of 35. A test row has no age. What do you fill in?
The training median, 28. The number for filling gaps is part of the model, and the model learned it from the training rows. Think of the day the model is in use: a single new row arrives, and it has no median of its own.
:::

## See it happen

Here the labels are coin tosses, so the honest score is 50%. The only thing that changes is *when* the useful columns are chosen.

@lab folds {"data":"noise","early":true}

1. Read the score. Then switch to **Inside each round**.
2. Press **20 more tables** in both settings and compare the two piles.

Nothing was changed in the model. The score came from choosing columns while looking at the rows that were later used for testing. This is called **[[data-leakage|data leakage]]**.

## The mathematics

**[[standardization|Standardization]]** of one column, with $\mu$ and $\sigma$ from the training rows:

$$
z = \frac{x-\mu_{\text{train}}}{\sigma_{\text{train}}}
$$

::: symbols
$x$ | x | a value in the column
$\mu_{\text{train}}$ | mu train | the mean of this column in the training rows
$\sigma_{\text{train}}$ | sigma train | its standard deviation in the training rows
$z$ | z | how many standard deviations the value lies above or below the mean
:::

The new column has mean 0 and standard deviation 1. Which models care?

| Model | Needs scaling? | Why |
|---|---|---|
| Nearest neighbours, K-means, SVM | Yes | They measure distances |
| Ridge, lasso, neural networks | Yes | Penalties and gradient steps treat all weights alike |
| Plain linear regression | Not for its predictions | A weight can absorb any unit |
| Trees and forests | No | They only ask “is x below this value?” |

**One-hot encoding** replaces a column with $k$ categories by $k$ columns, exactly one of which is 1 in each row. Numbering the categories 0, 1, 2 instead would claim that they have an order and equal gaps.

## A worked example

Which house is most like house A?

| House | Size (sq ft) | Bedrooms |
|---|---|---|
| A | 1,000 | 1 |
| B | 1,040 | 4 |
| C | 1,100 | 1 |

By raw distance, A to B is $\sqrt{40^2+3^2}\approx 40.1$ and A to C is 100. So B wins, although it has four bedrooms.

Now divide by typical spreads, 400 sq ft and 1 bedroom. A to B becomes $\sqrt{0.1^2 + 3^2}\approx3.0$, and A to C becomes 0.25. C wins, as any buyer would say.

## Build it from scratch

```python Learn from the training rows, apply to all
def fit_scaler(column):
    mean = sum(column) / len(column)
    sd = (sum((v - mean) ** 2 for v in column) / len(column)) ** 0.5
    return mean, sd

train = [800, 1000, 1200, 1400]
test = [1100, 4000]
mean, sd = fit_scaler(train)                       # training rows only
print(round(mean), round(sd, 1))
print([round((v - mean) / sd, 2) for v in train])
print([round((v - mean) / sd, 2) for v in test])   # same mean, same sd

cities = sorted(set(["Pune", "Delhi", "Pune", "Agra"]))
encode = lambda c: [int(c == name) for name in cities]
print(cities, encode("Pune"), encode("Mumbai"))    # an unknown city becomes all zeros
```

```output
1100 223.6
[-1.34, -0.45, 0.45, 1.34]
[0.0, 12.97]
['Agra', 'Delhi', 'Pune'] [0, 0, 1] [0, 0, 0]
```

::: lines
def fit_scaler … return mean, sd | Learns two numbers from a column: its mean and its standard deviation
train = … mean, sd = fit_scaler(train) | Four training houses and two test houses. The two numbers come from the training houses only
for v in train]) … for v in test]) | The same two numbers are used for both
cities = | The different cities, in alphabetical order
encode = | For each known city: is it this one? 1 for yes and 0 for no
:::

The value 4,000 lands more than 12 standard deviations away. That is not a mistake in the scaling. It is a warning about the house.

## The same thing with a library

A **pipeline** ties the repairs to the model, so that `fit` learns both from the training rows only and leakage becomes hard to do by accident.

```python A pipeline that cannot leak
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv")
print(df.isna().sum()[lambda s: s > 0].to_dict())

numbers, words = ["age", "fare", "sibsp", "parch"], ["sex", "embarked", "pclass"]
prepare = ColumnTransformer([
    ("numbers", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numbers),
    ("words", OneHotEncoder(handle_unknown="ignore"), words),
])
model = make_pipeline(prepare, LogisticRegression(max_iter=1000))

train, test = train_test_split(df, test_size=0.25, stratify=df["survived"], random_state=0)
model.fit(train, train["survived"])
print("columns after preparation:", prepare.fit(train).transform(train).shape[1])
print("train", round(model.score(train, train["survived"]), 3), " test", round(model.score(test, test["survived"]), 3))
```

```output
{'age': 177, 'embarked': 2}
columns after preparation: 14
train 0.811  test 0.789
```

::: lines
df = … print(df.isna() | Load the table and count the gaps: 177 ages and 2 ports are missing
numbers, words = | Which columns get which treatment
prepare = … ("words" | Numbers: fill gaps with the median, note where they were, then scale. Words: one column for each category. A category that never occurred in training becomes all zeros
model = make_pipeline | Preparation and model tied together into one object
train, test = … model.fit(train | A single `fit` learns the medians, the means, the categories and the weights, all from the training rows
print("columns after | Seven columns have become fourteen
print("train" | For the test rows, `score` uses the numbers learned before
:::

Seven columns went in and more came out, because every category received its own. `add_indicator=True` added the “age was missing” column.

## Common mistakes

::: mistake Calling fit on the test set
`scaler.fit_transform(test)` gives the test set its own mean. The same house would then get different numbers in training and in testing. Call `fit` on the training rows and only `transform` on the test rows.
:::

- **Numbering categories.** `Agra = 0, Delhi = 1, Pune = 2` tells a linear model that Pune is twice Delhi.
- **Filling gaps with 0.** An age of 0 is a baby, not an unknown.
- **Dropping every row with a gap.** People who leave a question blank are rarely a random sample.
- **Choosing features before splitting.** It feels like harmless exploration. You have just seen what it does.

## Try it yourself

```exercise
{"id":"z","level":1,"q":"Training incomes have mean 40 and standard deviation 8 (in thousands). What does an income of 52 become after standardization?","answer":1.5,"tolerance":0.001,"slips":[{"value":12,"say":"You subtracted the mean. Now divide by the spread."},{"value":6.5,"say":"Subtract the mean before dividing."}],"hints":["(value − mean) / spread"],"solution":["$(52-40)/8 = 1.5$"]}
```

```exercise
{"id":"onehot","level":2,"q":"A table has 3 number columns and 2 category columns, with 4 and 6 different values. How many columns are there after one-hot encoding, keeping all categories?","answer":13,"tolerance":0.01,"slips":[{"value":5,"say":"Each category value gets its own column."},{"value":10,"say":"Do not forget the 3 number columns."},{"value":27,"say":"The columns add up. They do not multiply."}],"hints":["Numbers stay as they are.","3 + 4 + 6"],"solution":["3 + 4 + 6 = 13"]}
```

```exercise
{"id":"scaled","level":3,"q":"Typical spreads are 400 sq ft and 1 bedroom. Divide by them first: how far apart are a house with 1,000 sq ft and 2 bedrooms, and one with 1,600 sq ft and 4 bedrooms?","answer":2.5,"tolerance":0.01,"slips":[{"value":600,"say":"That is the raw distance, and the bedrooms do not count in it at all. Divide each difference by its spread first."},{"value":3.5,"say":"Combine the two differences with Pythagoras."}],"hints":["The differences are 600 sq ft and 2 bedrooms.","Scaled, they are 1.5 and 2."],"solution":["Scaled differences: $600/400 = 1.5$ and $2/1 = 2$.","$\\sqrt{1.5^2 + 2^2} = \\sqrt{6.25} = 2.5$. Now both columns have a say."]}
```

**A larger challenge.** In the notebook, cause a leak on purpose: fit the median and the scaler on the whole table, and compare the test score with the honest one. The difference will be tiny. Then let the labels be coin tosses, and pick the best 10 of 1,000 random columns before splitting. Why is one leak nearly harmless and the other one fatal?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which model gives the same predictions whether or not you standardize the features?","options":[
  {"t":"K-nearest neighbours","why":"It measures distances, so units matter a great deal."},
  {"t":"Ridge regression","why":"Its penalty treats all weights alike, and their sizes depend on the units."},
  {"t":"A decision tree","ok":true,"why":"Only the order of the values matters to a tree, and scaling keeps the order."}]},
 {"id":"q2","q":"You fill missing ages with the median of the whole table, then split. What is wrong?","options":[
  {"t":"The median came partly from test rows","ok":true,"why":"Often the effect is small, but it is leakage, and the habit is dangerous."},
  {"t":"The median is worse than the mean","why":"The median is usually the safer choice."},
  {"t":"Nothing, medians are harmless","why":"The test rows influenced the preparation of the training rows."}]},
 {"id":"q3","q":"A city appears in the test set that was never in training. What should the encoder do?","options":[
  {"t":"Add a new column","why":"The model has no weight for it, and the shapes would no longer match."},
  {"t":"Use zeros in all city columns","ok":true,"why":"That says “none of the cities I know”. In scikit-learn it is `handle_unknown=\"ignore\"`."},
  {"t":"Pretend it is the most common city","why":"That invents a fact."}]}
]
```

## Summary

- Fill gaps, scale numbers, one-hot encode words.
- Distances, penalties and gradient steps need scaling. Trees do not.
- Learn every statistic from the training rows only.
- A pipeline makes the honest way the easy way.

## Further reading

- [scikit-learn: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Kapoor and Narayanan, Leakage and the Reproducibility Crisis in ML-based Science](https://reproducible.cs.princeton.edu/), a survey of published studies affected by leakage.
