## What are we learning?

How to turn a [[category]] such as a city, a type of contract or a colour into numbers, without telling the model something false.

After this lesson you can:

- choose between numbering, one column per value, and target encoding,
- explain why an average over two rows should not be trusted, and repair it with smoothing,
- spot the leak that makes target encoding look brilliant in training and useless afterwards.

## Why does it matter?

Models calculate. They cannot multiply “Pune” by a weight. Somebody has to write the names down as numbers, and every way of doing so makes a claim. Numbering cities 1, 2, 3 claims that the third is three times the first. A model will take such a claim seriously, because it has no way of knowing that you did not mean it.

Real tables are full of categories, and some have thousands of values: postcodes, products, shops. The simple method then creates thousands of columns, and you need another idea.

## The idea in plain words

There are three ways to write down a name.

1. **Number them.** Small 1, medium 2, large 3. Right if the values have a true order, wrong if they do not. This is [[ordinal-encoding|ordinal encoding]].
2. **One column each.** Every value gets its own switch: 1 if the row has it, 0 if not. This is [[one-hot|one-hot encoding]], which you met when [preparing features](#/learn/preparing-features). It claims nothing, but it needs many columns.
3. **Write down what the value usually leads to.** Replace the city by the average price in that city. One column, full of information. This is [[target-encoding|target encoding]], and it needs care.

::: analogy A restaurant with one review
One restaurant has 4.6 stars from 800 guests. Another has 5.0 stars from a single guest. You trust the first more, although its number is lower. In your head you pull the lonely 5.0 towards what is normal for restaurants. That is smoothing, and target encoding needs exactly the same caution.
:::

::: check Which of these have a true order: contract length, blood group, school grade, country?
Contract length and school grade do, so numbering them keeps useful information. Blood groups and countries have no order. Numbering them would invent one.
:::

## See it happen

Eight invented cities, each with its own price level. Some have 60 rows, one has a single row. The orange bars show what a simple model says after each way of writing down the names.

@lab encode {"way":"number"}

1. **Numbered** forces the orange bars onto a slanted line. The alphabet decides the price.
2. **One column each** gives every city its own level. Look at the cities on the right, with one to six rows. How far are they from their true level?
3. Choose **Average of the answer** and raise the smoothing slowly. Watch the small cities move towards the middle and the big ones stay.

## The mathematics

Target encoding replaces a value $c$ by the average target of the rows that have it. With smoothing, we pretend that every value also owns $m$ extra rows that are perfectly average:

$$
e_c = \frac{n_c\,\bar y_c + m\,\bar y}{n_c + m}
$$

::: symbols
$e_c$ | e c | the number that replaces the name $c$
$n_c$ | n c | how many training rows have the value $c$
$\bar y_c$ | y bar c | the average target in those rows
$\bar y$ | y bar | the average target in *all* training rows
$m$ | m | how many average rows are added. Larger means more caution
:::

Read it as a tug of war. The city pulls with $n_c$ rows, the overall average pulls with $m$. If $n_c$ is much larger than $m$, the city wins. If the city has one row, the average wins.

**The leak.** The target of a row is part of the average that is written into that same row. If a city has a single row, its encoded value *is* the answer. The model learns to trust the column completely, and on new rows that trust is misplaced.

The cure is to compute the average for each row from *other* rows. Cut the training data into parts. For the rows of one part, take the averages from the other parts. This is called [[out-of-fold|out-of-fold]] encoding, and it is the same idea as cross-validation.

## A worked example

Prices in three cities. The overall average is $\bar y = 60$, and we choose $m = 4$.

| City | Rows | Average | Smoothed |
|---|---|---|---|
| Asker | 36 | 50 | $(36 \times 50 + 4 \times 60)/40 = 51$ |
| Elsby | 4 | 50 | $(4 \times 50 + 4 \times 60)/8 = 55$ |
| Hallin | 1 | 90 | $(1 \times 90 + 4 \times 60)/5 = 66$ |

Asker and Elsby have the same average, but we believe Asker more, so its number moves less. Hallin has one expensive row. Its 90 shrinks to a sober 66.

## Build it from scratch

Here is the leak in its purest form. The label is a coin toss, so the shop says *nothing* about it. A good encoding must find nothing.

```python Finding a pattern in coin tosses
import numpy as np

rng = np.random.default_rng(0)
n, shops = 2000, 500
shop = rng.integers(0, shops, n)       # about four rows per shop
y = rng.integers(0, 2, n)              # a coin toss

def averages(shop, y, m):
    total = np.bincount(shop, weights=y, minlength=shops)
    count = np.bincount(shop, minlength=shops)
    return (total + m * y.mean()) / (count + m)

naive = averages(shop, y, m=1)[shop]   # each row sees its own answer

honest = np.zeros(n)
fold = rng.integers(0, 5, n)
for k in range(5):
    here = fold == k
    honest[here] = averages(shop[~here], y[~here], m=1)[shop[here]]

for name, column in [("naive", naive), ("out of fold", honest)]:
    r = np.corrcoef(column, y)[0, 1]
    print(f"{name:12} correlation with the label: {r:+.2f}")
```

```output
naive        correlation with the label: +0.49
out of fold  correlation with the label: +0.00
```

::: lines
n, shops = … y = | 2,000 rows spread over 500 shops, and a label that has nothing to do with the shop
def averages … return | The smoothed formula for all shops at once. `bincount` adds up the labels, and counts the rows, for each shop number
naive = | Compute the averages from all rows, then write them back into the same rows
fold = | Give every row a random part number from 0 to 4
for k in … honest[here] = | For the rows of one part, use averages from the four other parts only
for name, column … print | How strongly does each column seem to “know” the label?
:::

The naive column looks like a strong [[feature]]. It is pure leakage. The honest one correctly finds nothing.

## The same thing with a library

An invented table with 300 postcodes. Each has its own level, so this time the column really matters. We compare four ways to use it.

```python Four ways to write down 300 postcodes
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

rng = np.random.default_rng(1)
n, places = 6000, 300
level = rng.normal(-1, 0.9, places)
place = rng.integers(0, places, n)
x = rng.normal(size=n)
y = rng.random(n) < 1 / (1 + np.exp(-(level[place] + 0.8 * x)))
table = pd.DataFrame({"x": x, "place": [f"P{i:03}" for i in place]})

ways = {
    "left out": "drop",
    "numbered": OrdinalEncoder(),
    "one column each": OneHotEncoder(handle_unknown="ignore"),
    "target encoding": TargetEncoder(random_state=0),
}
for name, way in ways.items():
    prepare = make_column_transformer((way, ["place"]), remainder="passthrough")
    model = make_pipeline(prepare, LogisticRegression(max_iter=2000))
    auc = cross_val_score(model, table, y, cv=5, scoring="roc_auc").mean()
    print(f"{name:16} {prepare.fit_transform(table, y).shape[1]:4} columns   AUC {auc:.3f}")
```

```output
left out            1 columns   AUC 0.697
numbered            2 columns   AUC 0.697
one column each   301 columns   AUC 0.752
target encoding     2 columns   AUC 0.749
```

::: lines
level = … y = | Every postcode gets a hidden level. The chance of a “yes” depends on it and on one ordinary column `x`
table = | The table as you would receive it: a number, and a name such as P017
ways = … "target encoding" | The candidates. `handle_unknown="ignore"` means that a new postcode becomes all zeros and does not crash the model
prepare = | Encode the postcode, and let `x` pass through unchanged
model = … auc = | Everything sits in a pipeline, so each fold learns its encoding from its own training rows
print | The number of columns the model receives, and how good it is
:::

Numbering is no better than leaving the column out. `TargetEncoder` computes out-of-fold values by itself when you call `fit_transform`, and chooses the smoothing from the data. With a single column it comes within a hair of 300 switches.

::: note Trees can take categories directly
`HistGradientBoostingClassifier` uses pandas columns of the type `category` as they are. LightGBM and CatBoost accept them too, and CatBoost is built around an ordered version of target encoding. If you use one of these, start without encoding anything.
:::

## Common mistakes

::: mistake Encoding before splitting
If you compute the averages on the whole table and split afterwards, the test rows have already told you their answers. Put the encoder in the pipeline, always.
:::

- **Numbering values that have no order.** A linear model will use the invented order. Trees suffer less, but still waste splits.
- **Forgetting values you have never seen.** Next month brings a new postcode. Decide now what happens: all zeros, or the overall average.
- **One column each for thousands of values.** The table becomes huge and most columns are almost empty. Group rare values into “other”, or use target encoding.
- **Mixing up names and identities.** A customer number is not a category. It is different in every row and tells the model nothing it can reuse.

## Try it yourself

```exercise
{"id":"columns","level":1,"q":"A column holds one of 7 weekdays. How many columns does one-hot encoding make from it?","answer":7,"tolerance":0.01,"slips":[{"value":1,"say":"That would be numbering. One-hot makes one switch per value."},{"value":6,"say":"Some statistics programs leave one out because it follows from the others. scikit-learn keeps all of them unless you ask."}],"hints":["One switch for each value."],"solution":["7 switches, one per weekday. In each row exactly one of them is 1."]}
```

```exercise
{"id":"smooth","level":2,"q":"The overall average is 0.10. A shop has 5 sales, and 2 of them were returned, so its own average is 0.40. With $m = 15$, what is its smoothed value? Two decimals.","answer":0.175,"tolerance":0.006,"slips":[{"value":0.4,"say":"That is the raw average. Add the 15 borrowed rows."},{"value":0.25,"say":"That is the middle between the two averages. The weights are 5 and 15, not equal."}],"hints":["The shop contributes $5 \\times 0.40 = 2$.","The borrowed rows contribute $15 \\times 0.10 = 1.5$. Divide the sum by 20."],"solution":["$(5 \\times 0.40 + 15 \\times 0.10) / (5 + 15) = 3.5 / 20 = 0.175$.","The shop still looks worse than average, but not four times as bad."]}
```

```exercise
{"id":"leak","level":3,"q":"Target encoding without smoothing and without folds. In a coin-toss table, a shop has exactly 1 row. What is the share of such shops for which the encoded value equals the label of the row? Answer in percent.","answer":100,"tolerance":0.01,"slips":[{"value":50,"say":"That would be right for a value taken from other rows. Here the average is computed from the row itself."}],"hints":["What is the average of a single number?"],"solution":["The average of one label is the label itself. So the column gives away the answer in all of these rows: 100%.","This is why rare values are the worst source of leakage, and why out-of-fold averages are needed."]}
```

**A larger challenge.** In the postcode example, lower `places` to 10 and then raise it to 2,000. At which size does target encoding begin to beat one column each? Explain why.

## Check your understanding

```quiz
[
 {"id":"q1","q":"A column holds “monthly”, “yearly” and “two years”. Which encoding keeps the most information in one column?","options":[
  {"t":"Numbering them 1, 2, 3 in this order","ok":true,"why":"The values have a true order, and the numbers respect it."},
  {"t":"Numbering them by alphabet","why":"Then “two years” would stand between “monthly” and “yearly”. The order would be false."},
  {"t":"Any numbering, since models find out by themselves","why":"A linear model takes the numbers literally. It cannot reorder them."}]},
 {"id":"q2","q":"With target encoding your training AUC is 0.97 and the AUC on new data is 0.71. What is the most likely reason?","options":[
  {"t":"The model needs more columns","why":"More columns would not explain such a gap."},
  {"t":"The new data is broken","why":"Possible, but look at your own preparation first."},
  {"t":"Each training row saw its own label through the averages","ok":true,"why":"This is the classic leak. Use out-of-fold averages, for example through `TargetEncoder` in a pipeline."}]},
 {"id":"q3","q":"What does raising $m$ do?","options":[
  {"t":"It makes the encoding of common values less precise and leaves rare ones alone","why":"It is the other way round. Rare values move most."},
  {"t":"It pulls rare values towards the overall average and hardly touches common ones","ok":true,"why":"A value with 5,000 rows does not notice 20 borrowed ones. A value with 2 rows does."},
  {"t":"It removes rare values from the table","why":"They stay. They are only trusted less."}]}
]
```

## Summary

- Names must become numbers, and every method makes a claim about them.
- True order: number them. Few values: one column each. Many values: target encoding with smoothing.
- An average over few rows is mostly luck. Let it borrow from the whole.
- Target encoding must never see a row’s own answer. Use out-of-fold averages, inside the pipeline.

## Further reading

- [scikit-learn: Target encoder](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder), including the smoothing formula and the inner folds.
- [CatBoost: unbiased boosting with categorical features](https://arxiv.org/abs/1706.09516), the paper that studies this leak in detail.
