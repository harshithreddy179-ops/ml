## What are we learning?

How to build new columns from the ones you have, so that a simple model can see a pattern it was blind to. This is called [[feature-engineering|feature engineering]].

After this lesson you can:

- turn raw columns such as a date, an amount or a length into numbers that say something,
- explain why a model that only adds things up can still draw a circle,
- tell a helpful new column from one that only adds noise.

## Why does it matter?

A model sees nothing but the columns you hand over. If the answer depends on *how large a payment is compared with someone’s income*, and the table holds the loan, the months and the income in three separate columns, a simple model has to guess at a division it cannot do.

One good column often helps more than a more complicated model. It is also the part of the work where knowing the subject pays off.

## The idea in plain words

A [[linear-model|linear model]] can do two things with a column: multiply it by a weight, and add the result to a total. It cannot divide one column by another, square a column, or notice that Friday evening differs from Friday morning.

You can. Do the calculation yourself, store the result as a new column, and the model only has to weigh it.

::: analogy A recipe for a cook who can only stir
Your cook can only pour things together. Give them whole potatoes and you get whole potatoes. Peel and chop first, and the same simple cook makes a fine soup. Preparing the ingredients is your job.
:::

There are four common ways to make a column:

| Way | Raw columns | New column |
|---|---|---|
| Extract | `2026-03-02 18:40` | hour 18, Monday, rush hour yes |
| Combine | loan, months, income | monthly payment as a share of income |
| Bend | $x$ | $x^2$, or $\log x$ |
| Cross | $x_1$ and $x_2$ | $x_1 \times x_2$ |

The last two have names. Squares and higher powers are [[polynomial-features|polynomial features]]. Products of two columns are [[interaction|interaction features]].

::: check Two people ask for the same loan of 300,000 over 24 months. One earns 30,000 a month, the other 150,000. Which column tells them apart best?
The monthly payment is $300{,}000 / 24 = 12{,}500$. For the first person that is 42% of the income, for the second 8%. The *share* says at once who will struggle. The loan and the months are identical, and the income alone would not know how large the payment is.
:::

## See it happen

The model below can only draw a straight border between circles and crosses. The points form a ring, so a straight border is hopeless. Do not change the model. Change its table.

@lab craft {"shape":"ring"}

1. With only $x_1$ and $x_2$, read the score on new points. It is close to a coin toss.
2. Tick $x_1^2$, then $x_2^2$. What shape does the border take?
3. Choose **Four corners**. Squares do not help here. Tick $x_1 \cdot x_2$ instead.
4. Choose **A plain slope** and tick everything. Extra columns that are not needed bring nothing.

## The mathematics

A linear model with two raw columns computes

$$
z = w_0 + w_1 x_1 + w_2 x_2
$$

::: symbols
$z$ | z, the score | above zero the model says “cross”, below zero “circle”
$w_0$ | w nought | the starting value, before any column is looked at
$w_1, w_2$ | w one, w two | the weights: how much each column adds to the score
$x_1, x_2$ | x one, x two | the values of the two columns in one row
:::

Now add the two squares as new columns:

$$
z = w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_2^2
$$

For the model nothing has changed. It still multiplies and adds. But look at the border, the place where $z = 0$. With $w_1 = w_2 = 0$ and $w_3 = w_4 = 1$ it reads $x_1^2 + x_2^2 = -w_0$, and that is the equation of a circle.

**A product lets one column change the meaning of another.** Put $x_1 x_2$ in the table and collect the parts that contain $x_1$:

$$
z = w_0 + \left(w_1 + w_{12}\, x_2\right) x_1 + w_2 x_2
$$

::: symbols
$w_{12}$ | w one two | the weight of the product column $x_1 x_2$
$w_1 + w_{12}\,x_2$ | the bracket | the slope of $x_1$, which now depends on $x_2$. If $x_2 = 0$, the slope is just $w_1$
:::

**There is a price.** Taking all squares and products of $d$ columns gives $d + \frac{d(d+1)}{2}$ columns. Ten columns become 65. A hundred become 5,150, and most of them are useless. Useless columns do harm, as the lesson on [choosing columns](#/learn/feature-selection) shows.

## A worked example

Three rows from an invented table of loans:

| Loan | Months | Income | Payment per month | Share of income |
|---|---|---|---|---|
| 490,000 | 36 | 29,400 | 13,611 | **0.46** |
| 637,000 | 48 | 54,300 | 13,271 | **0.24** |
| 105,000 | 60 | 34,900 | 1,750 | **0.05** |

First divide the loan by the months, then divide by the income. For the first row: $490{,}000 / 36 = 13{,}611$, and $13{,}611 / 29{,}400 = 0.46$.

The second loan is the largest, yet the first borrower carries the heavier load: almost half of every month’s income.

## Build it from scratch

The same trick as in the laboratory. One training function, two tables.

```python Same model, better table
import numpy as np

rng = np.random.default_rng(0)
n = 300
inner = rng.random(n) < 0.5
radius = np.where(inner, rng.uniform(0, 1.2, n), rng.uniform(1.8, 2.8, n))
angle = rng.uniform(0, 2 * np.pi, n)
x1, x2 = radius * np.cos(angle), radius * np.sin(angle)
y = (~inner).astype(float)                       # 1 = on the outer ring

def train(columns, steps=2000, rate=0.3):
    X = np.column_stack([np.ones(n)] + columns)
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))             # logistic regression
        w -= rate * X.T @ (p - y) / n
    right = np.mean((X @ w > 0) == (y == 1))
    return w, right

for name, columns in [("x1, x2", [x1, x2]), ("plus squares", [x1, x2, x1**2, x2**2])]:
    w, right = train(columns)
    print(f"{name:13} right: {right:.0%}   weights: {w.round(1)}")
```

```output
x1, x2        right: 55%   weights: [ 0.2  0.1 -0. ]
plus squares  right: 100%   weights: [-6.8 -0.  -0.   3.   3.1]
```

::: lines
rng = … n = | Fixed random numbers, so that you get the same points as this page, and 300 of them
inner = … radius = | Half of the points lie near the centre, the others between 1.8 and 2.8 away from it
angle = … x1, x2 = | A random direction, then ordinary coordinates from distance and direction
y = | The label. `~inner` means “not inner”, and `astype(float)` turns True into 1.0
def train … X = | Any list of columns goes in. A column of ones is put in front for $w_0$
w = np.zeros | One weight per column, all starting at zero
for _ in … w -= | Ordinary logistic regression: compute chances, compare with the labels, step downhill
right = | How often is the side of the border ($z > 0$) the correct one?
for name, columns … print | Train twice. Only the list of columns differs
:::

The model did not become cleverer. The two squares carry almost all of the weight, and the two raw columns are nearly ignored.

## The same thing with a library

First the loans. We compare two tables with [[cross-validation]]. The score is the [[auc|area under the ROC curve]]: 0.5 is guessing, 1 is perfect.

```python One new column on loan data
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/loans.csv")
columns = ["income", "amount", "months", "missed_payments", "other_debt"]
X, y = df[columns], df["defaulted"]

def add_share(table):
    payment = table["amount"] / table["months"]
    return table.assign(share=payment / table["income"])

plain = make_pipeline(StandardScaler(), LogisticRegression())
better = make_pipeline(FunctionTransformer(add_share), StandardScaler(), LogisticRegression())
for name, model in [("raw columns", plain), ("plus share", better)]:
    print(f"{name:12} AUC {cross_val_score(model, X, y, cv=5, scoring='roc_auc').mean():.3f}")

share = add_share(X)["share"]
print(y.groupby(pd.cut(share, [0, 0.1, 0.2, 0.4, 9])).mean().round(3).to_string())
```

```output
raw columns  AUC 0.729
plus share   AUC 0.740
share
(0.0, 0.1]    0.073
(0.1, 0.2]    0.083
(0.2, 0.4]    0.124
(0.4, 9.0]    0.321
```

::: lines
df = … X, y = | The invented loan table. `defaulted` is 1 when the loan was not paid back
def add_share … return | Two divisions. `assign` returns a copy of the table with one more column
plain = | Scale the raw columns, then logistic regression
better = | The same, but `FunctionTransformer` runs our function first. Inside the pipeline it is applied to every new row in the same way
for name, model … print | Five-fold cross-validation for both, average AUC
share = … print(y.groupby | Cut the share into four ranges and look at how many loans failed in each
:::

Second, a date. As text it is useless. Split it, and it speaks:

```python What a time stamp knows
import pandas as pd

rides = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/rides.csv", parse_dates=["booked_at"])
hour = rides["booked_at"].dt.hour
workday = rides["booked_at"].dt.day_of_week < 5          # Monday is 0
rush = hour.isin([8, 9, 17, 18, 19])

table = rides["cancelled"].groupby([workday.rename("workday"), rush.rename("rush hour")]).mean()
print(table.unstack().round(3))
```

```output
rush hour  False  True 
workday                
False      0.106  0.125
True       0.125  0.189
```

::: lines
rides = | `parse_dates` turns the text into real dates, so that pandas can take them apart
hour = … workday = | `.dt` opens the date: the hour of day, and the weekday as a number from 0 to 6
rush = | True for the hours in which most people travel to and from work
table = … print | The share of cancelled rides for all four combinations
:::

On workdays the rush hour adds 6 points, at weekends only 2. That is an interaction: what one column means depends on the other.

::: note Hours are a circle
23:00 and 01:00 are two hours apart, but as numbers they are 22 apart. If a model needs the hour itself, give it two columns, $\sin(2\pi h/24)$ and $\cos(2\pi h/24)$. They place the hours on a clock face, so that midnight has neighbours on both sides. Trees usually manage with the plain hour.
:::

## Common mistakes

::: mistake Building a column from the future
“Minutes driven” predicts cancelled rides perfectly, because a cancelled ride has zero minutes. But nobody knows it when the ride is booked. For every column ask: *do I have this number at the moment of the prediction?* If not, it is [[data-leakage|leakage]].
:::

- **Dividing by zero.** A ratio needs a plan for rows in which the lower number is 0.
- **Computing a column by hand in two places.** If the training code and the live system calculate the share differently, the model fails quietly. Put the step in the pipeline.
- **Adding everything you can think of.** Each column is another chance to find a pattern in noise. Test whether it helps on data that the model has not seen.
- **Expecting ratios to help trees as much.** A tree can approximate a ratio with many splits. It usually gains less than a linear model does.

## Try it yourself

```exercise
{"id":"share","level":1,"q":"Someone borrows 240,000 over 24 months and earns 50,000 a month. What share of the income is the monthly payment? Answer as a decimal number.","answer":0.2,"tolerance":0.001,"slips":[{"value":4.8,"say":"You divided the loan by the income. Divide by the months first."},{"value":20,"say":"That is the share in percent. As a decimal number it is a hundred times smaller."}],"hints":["First the payment: 240,000 divided by 24.","Then divide the payment by 50,000."],"solution":["Payment: $240{,}000 / 24 = 10{,}000$.","Share: $10{,}000 / 50{,}000 = 0.2$, a fifth of the income."]}
```

```exercise
{"id":"count","level":2,"q":"A table has 6 columns. You add all squares and all products of two different columns. How many columns are there now, including the 6 you started with?","answer":27,"tolerance":0.01,"slips":[{"value":21,"say":"Those are the new ones. Add the 6 you started with."},{"value":12,"say":"That is only the squares. Count the products of two different columns as well."},{"value":42,"say":"You counted each product twice. $x_1x_2$ and $x_2x_1$ are the same column."}],"hints":["There are 6 squares.","For products, pick 2 of 6 columns: $6 \\times 5 / 2$."],"solution":["Squares: 6. Products: $6 \\times 5 / 2 = 15$.","Together with the originals: $6 + 6 + 15 = 27$. The formula says the same: $6 + 6 \\times 7 / 2 = 27$."]}
```

```exercise
{"id":"slope","level":3,"q":"A model has learned $z = 1 + 2x_1 - x_2 + 3x_1x_2$. In a row where $x_2 = 2$, by how much does $z$ change when $x_1$ rises by 1?","answer":8,"tolerance":0.001,"slips":[{"value":2,"say":"That is the slope only if $x_2$ is 0. The product adds more."},{"value":5,"say":"Multiply the 3 by the value of $x_2$ first."},{"value":6,"say":"That is the part from the product. Add the weight of $x_1$ itself."}],"hints":["Collect everything that contains $x_1$: $(2 + 3x_2)\\,x_1$.","Put in $x_2 = 2$."],"solution":["The slope of $x_1$ is $2 + 3x_2$.","With $x_2 = 2$ it is $2 + 6 = 8$. With $x_2 = -1$ it would be $-1$: the same column now pushes the other way."]}
```

**A larger challenge.** In the loan table, try two more columns of your own, for example the logarithm of the income or missed payments per year in the job. Keep one only if the cross-validated AUC rises by more than the folds differ from each other.

## Check your understanding

```quiz
[
 {"id":"q1","q":"A linear model was given $x$ and $x^2$ and now draws a curve. Is it still a linear model?","options":[
  {"t":"No, because the curve is not straight","why":"The word “linear” is about how the weights are used, not about the picture."},
  {"t":"Yes, it still multiplies each column by a weight and adds","ok":true,"why":"$x^2$ is simply one more column. Training works exactly as before."},
  {"t":"Only if the weight of $x^2$ is small","why":"The size of the weight does not matter."}]},
 {"id":"q2","q":"Shops sell more ice cream on hot days, but only in summer holidays does the effect become huge. Which column helps a linear model?","options":[
  {"t":"The square of the temperature","why":"That bends the effect of the temperature, but in the same way at all times of the year."},
  {"t":"The average temperature of the year","why":"It is the same for every day, so it says nothing about a single day."},
  {"t":"Temperature multiplied by “is it a holiday?”","ok":true,"why":"The product gives the temperature an extra slope on holidays only. That is an interaction."}]},
 {"id":"q3","q":"You predict whether a customer will cancel next month. Which column is a leak?","options":[
  {"t":"Number of calls to the hotline in the last 90 days","why":"It is known today, so it may be used."},
  {"t":"Whether the customer received a goodbye letter","ok":true,"why":"The letter is sent after the cancellation. It gives away the answer and does not exist when you need the prediction."},
  {"t":"Months since the contract began, divided by its length","why":"Both numbers are known today. This is an ordinary combined column."}]},
 {"id":"q4","q":"Why is the function `add_share` placed inside the pipeline?","options":[
  {"t":"So that new rows are prepared in exactly the same way as the training rows","ok":true,"why":"One object now holds the preparation and the model. Nobody can forget a step."},
  {"t":"Because scikit-learn cannot use columns that were made with pandas","why":"It can. The pipeline is about safety, not about permission."},
  {"t":"Because it makes the model more accurate","why":"The same columns give the same model. What you gain is that the steps cannot drift apart."}]}
]
```

## Summary

- A model can only use what stands in its columns. Do the calculation it cannot do, and store the result.
- Extract parts, combine columns, bend them, or cross them. Ratios are the quiet heroes.
- The model stays linear in its weights even when its border becomes a curve.
- Each new column has to earn its place on data the model has not seen, and it must be known at the moment of the prediction.

Next: [columns that hold words](#/learn/encoding-categories), such as a city or a type of contract.

## Further reading

- [scikit-learn: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html), the sections on polynomial features and custom transformers.
- [Feature Engineering and Selection](https://bookdown.org/max/FES/), Kuhn and Johnson, a complete book that is free to read online.
