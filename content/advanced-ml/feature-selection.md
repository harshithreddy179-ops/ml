## What are we learning?

How to decide which columns a model should see. This is [[feature-selection|feature selection]].

After this lesson you can:

- explain why a useless column is not harmless,
- choose columns in three ways: by a quick test, by the model itself, or by trying,
- avoid the mistake that makes pure noise look like a discovery.

## Why does it matter?

It feels safe to hand over everything you have. Surely the model will ignore what it does not need? It will not. A model has no way to know that a column is meaningless. If it happens to line up with the answer in your 200 rows, it will be used.

Fewer columns also mean a model that is faster, cheaper to keep alive, and easier to explain. Every column in a live system is one more thing that can break.

## The idea in plain words

Toss a coin 60 times and write the results in a column. Do it again, 50 times over. Now you have 50 columns that mean nothing. Compare each with the exam results of 60 students. Some will match quite well, by luck alone. With enough columns, luck always finds something.

There are three families of methods to fight this:

- A **filter** looks at one column at a time, for example by its [[correlation]] with the target, and keeps the best. Quick, but blind to columns that only work together.
- A **built-in** method lets the training decide. The [[lasso]] charges a price for every weight, so weights that do not pay their way become exactly zero.
- A **wrapper** tries out sets of columns with the real model, adding or removing one at a time. Thorough and slow.

::: analogy Packing for a hike
A filter judges each item alone: is it useful? A built-in method gives you a small rucksack and lets the weight decide. A wrapper takes a test hike for every combination. All three beat taking the whole house with you.
:::

::: check Two columns hold the same information, a temperature in Celsius and in Fahrenheit. What does a filter do with them?
It gives both the same high mark and keeps both. It looks at one column at a time, so it cannot see that the second adds nothing. A wrapper would notice: once the first is in, the second brings no improvement.
:::

## See it happen

Sixty rows. Three columns matter, and you decide how many meaningless ones join them.

@lab junk {}

1. Pull the slider to 50. The blue line falls: on its own rows the model looks better and better. The orange line rises. Which one is the truth?
2. Look at the small bars below. Every orange bar is a meaningless column that the model believes in.
3. Choose **Let the lasso decide**, still with 50 useless columns. Count how many orange bars are left.
4. Press **New data** a few times. The lesson does not depend on one lucky table.

## The mathematics

**How bad can it get?** For plain least squares with $n$ rows, $d$ columns and noise of variance $\sigma^2$, the average squared error on new rows is roughly

$$
\text{error on new rows} \approx \sigma^2\left(1 + \frac{d}{n - d}\right)
$$

::: symbols
$\sigma^2$ | sigma squared | the noise that nobody can predict. No model gets below it
$d$ | d | the number of columns the model may use
$n$ | n | the number of rows it learns from
$\frac{d}{n-d}$ | d over n minus d | the price of the columns. It grows without limit when $d$ gets close to $n$
:::

With 60 rows and 3 columns the extra is $3/57$, about 5%. With 50 columns it is $50/10$: the error is six times the noise. The formula counts columns, not useful columns. A column that brings information pays for itself, a useless one only costs.

**Filter.** The usual measure for a number is the correlation $r$ between the column and the target. For a category use a test such as the F-test. [[mutual-information|Mutual information]] also finds relations that are not straight lines.

**Built-in.** The lasso adds a price for size to the training error:

$$
\min_{w}\ \frac{1}{2n}\sum_{i=1}^{n}\left(y_i - \hat y_i\right)^2 + \alpha\sum_{j=1}^{d}|w_j|
$$

::: symbols
$\min_w$ | minimise over w | find the weights that make the whole expression smallest
$y_i - \hat y_i$ | y i minus y hat i | the miss on row $i$: truth minus prediction
$\alpha$ | alpha | the price per unit of weight. Zero means free, larger means stricter
$\|w_j\|$ | absolute value of w j | the size of the weight of column $j$, without its sign
:::

A weight stays only if it lowers the error by more than its price. Why the absolute value produces exact zeros was the subject of [regularization](#/learn/regularization).

## A worked example

Five rows, two candidate columns, and a target. Which column would a filter keep?

| Target $y$ | A | B |
|---|---|---|
| 1 | 2 | 3 |
| 2 | 1 | 1 |
| 3 | 4 | 2 |
| 4 | 3 | 3 |
| 5 | 5 | 1 |

The average of $y$ is 3, of A is 3, of B is 2. For A, multiply the differences from the averages row by row and add: $(-2)(-1) + (-1)(-2) + 0 \times 1 + 1 \times 0 + 2 \times 2 = 8$. The squared differences add up to 10 for $y$ and 10 for A, so

$$
r_A = \frac{8}{\sqrt{10 \times 10}} = 0.8
$$

For B the products are $(-2)(1) + (-1)(-1) + 0 + (1)(1) + (2)(-1) = -2$. Its squares add up to 4, so $r_B = -2/\sqrt{40} = -0.32$.

The filter keeps A. Note that it compares sizes without the sign: a column with $r = -0.9$ would be just as useful as one with $+0.9$.

## Build it from scratch

This is the most important experiment of the lesson. The table is pure noise: 1,000 columns, 100 rows, and labels from a coin. The honest result is 50%.

```python Choosing columns in the wrong place
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 1000))
y = np.repeat([0, 1], 50)                      # has nothing to do with X

def best_columns(X, y, k=10):
    gap = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
    return np.argsort(-np.abs(gap))[:k]

def predict(train_X, train_y, new_X):          # nearest average wins
    a, b = train_X[train_y == 0].mean(0), train_X[train_y == 1].mean(0)
    return ((new_X - b) ** 2).sum(1) < ((new_X - a) ** 2).sum(1)

def score(choose_inside):
    fold = rng.permutation(100) % 5
    chosen = best_columns(X, y)                # looks at every row
    right = []
    for k in range(5):
        train, test = fold != k, fold == k
        if choose_inside:
            chosen = best_columns(X[train], y[train])
        guess = predict(X[train][:, chosen], y[train], X[test][:, chosen])
        right.append(np.mean(guess == y[test]))
    return np.mean(right)

print(f"columns chosen before the folds: {score(False):.0%}")
print(f"columns chosen inside each fold: {score(True):.0%}")
```

```output
columns chosen before the folds: 81%
columns chosen inside each fold: 51%
```

::: lines
X = … y = | 100 rows with 1,000 columns of noise, and labels that ignore them
def best_columns … return | A filter: keep the ten columns whose average differs most between the two groups
def predict … return | A very simple classifier: which group average is closer?
fold = | Every row gets a part number from 0 to 4, in random order
chosen = best_columns(X, y) | The mistake. This line has seen all 100 rows, including those used for testing later
if choose_inside … chosen = | The repair: choose again in every round, with the training rows only
guess = … right.append | Train on four parts, test on the fifth, and note the share of right answers
print … print | The same data and the same model. Only the moment of choosing differs
:::

The first number would make a fine headline. It is entirely an illusion. The ten columns were picked *because* they matched the test rows. This mistake has been found in published research more than once.

## The same thing with a library

Loan data again. The model may learn from 800 loans only, and is judged on 2,200 others. We add 100 columns of noise and compare the families. All choices happen inside a pipeline, so they use nothing but the 800 rows.

```python Filter, lasso, and no choice at all
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/loans.csv")
share = df["amount"] / df["months"] / df["income"]
real = df[["income", "amount", "months", "missed_payments", "other_debt"]].assign(share=share)
random = np.random.default_rng(0).normal(size=(len(df), 100))
noise = pd.DataFrame(random, columns=[f"noise_{k}" for k in range(100)])
everything, y = pd.concat([real, noise], axis=1), df["defaulted"]

def auc(table, *steps):
    model = make_pipeline(StandardScaler(), *steps).fit(table[:800], y[:800])
    return model, roc_auc_score(y[800:], model.predict_proba(table[800:])[:, 1])

plain = LogisticRegression(max_iter=2000)
lasso = LogisticRegression(l1_ratio=1, alpha=20, solver="saga", max_iter=5000)
best5 = SelectKBest(f_classif, k=5)
for name, table, steps in [("only the 6 real columns", real, [plain]), ("all 106 columns", everything, [plain]),
                           ("filter, best 5", everything, [best5, plain]), ("lasso", everything, [lasso])]:
    model, result = auc(table, *steps)
    print(f"{name:24} AUC {result:.3f}")

print("the lasso kept:", [c for c, w in zip(everything.columns, model[-1].coef_[0]) if w != 0])
```

```output
only the 6 real columns  AUC 0.735
all 106 columns          AUC 0.650
filter, best 5           AUC 0.706
lasso                    AUC 0.728
the lasso kept: ['missed_payments', 'other_debt', 'share', 'noise_33', 'noise_71']
```

::: lines
df = … real = | All 3,000 loans, five raw columns, and the share of income from the first lesson of this module
random = … everything, y = | One hundred columns of random numbers, glued to the real ones
def auc … return | Fit all steps on the first 800 loans, then judge on the 2,200 that were never touched
lasso = | `l1_ratio=1` turns the penalty into the lasso kind, and `alpha` is the price from the formula
best5 = | The filter: an F-test for every column, and the five highest marks stay
for name, table … print(f" | Four attempts. The first is what we would get if we knew the truth
print("the lasso kept | The columns with a weight other than zero
:::

One hundred useless columns cost more than most clever modelling can win back. Both methods repair much of the damage, and here the lasso comes close to knowing the truth. It kept the three columns that matter most, and two that are pure noise. No method is perfect.

A wrapper would be `SequentialFeatureSelector`. It adds one column at a time and trains hundreds of models, so use it when you have few columns.

## Common mistakes

::: mistake Choosing first, testing later
If the choice of columns has seen the test rows, the test is worthless, however carefully you split afterwards. The experiment above scores far above 50% on coin tosses this way. Put the selection inside the pipeline.
:::

- **Dropping a column because its correlation is zero.** Correlation sees straight lines only. In the ring from the [first lesson](#/learn/crafting-features), both coordinates have a correlation near zero and together they decide everything.
- **Reading the chosen list as the truth.** With related columns the choice is unstable. Another sample would pick others. Repeat the choice on several samples and see which columns stay.
- **Selecting for a model that does not need it.** Random forests and boosted trees suffer much less from useless columns than linear models and nearest neighbours do.

## Try it yourself

```exercise
{"id":"lucky","level":1,"q":"You test 200 columns that have nothing to do with the target. Each has a 5% chance of looking “significant” by luck. How many will look significant on average?","answer":10,"tolerance":0.01,"slips":[{"value":5,"say":"That is the percentage. Apply it to 200 columns."},{"value":0,"say":"Luck does not stay away. Each of the 200 has its own chance."}],"hints":["5% of 200."],"solution":["$0.05 \\times 200 = 10$. Ten false discoveries, before you have found anything real."]}
```

```exercise
{"id":"price","level":2,"q":"Use the formula for least squares: noise $\\sigma^2 = 4$, 100 rows, 20 columns. What average squared error do you expect on new rows?","answer":5,"tolerance":0.01,"slips":[{"value":4.8,"say":"You divided by $n$. The formula divides by $n - d$."},{"value":1,"say":"That is only the extra part. Add the noise itself."},{"value":1.25,"say":"Multiply by the noise $\\sigma^2 = 4$."}],"hints":["$d/(n-d) = 20/80$.","Multiply $1 + 0.25$ by 4."],"solution":["$4 \\times (1 + 20/80) = 4 \\times 1.25 = 5$.","A quarter more error than unavoidable. That is the price of 20 columns, useful or not."]}
```

```exercise
{"id":"rounds","level":3,"q":"A forward wrapper starts with no columns and always adds the one that helps most. There are 12 columns and it stops when it has chosen 3. Each candidate set is judged by 5-fold cross-validation. How many models are trained?","answer":165,"tolerance":0.01,"slips":[{"value":33,"say":"That is the number of candidate sets. Each one is trained five times."},{"value":180,"say":"After the first choice only 11 candidates are left, then 10."},{"value":60,"say":"That is only the first round."}],"hints":["Round one has 12 candidates, round two 11, round three 10.","Every candidate costs five trainings."],"solution":["$12 + 11 + 10 = 33$ candidate sets, times 5 folds: 165 models.","This is why wrappers are slow, and why filters are still useful as a first cut."]}
```

**A larger challenge.** In the noise experiment, change the number of columns from 1,000 to 20 and then to 10,000. How does the false score change? Then explain to a friend why more columns make the illusion stronger.

## Check your understanding

```quiz
[
 {"id":"q1","q":"You add ten random columns to a small table. The training error of a linear model goes down. What does this show?","options":[
  {"t":"Some of the random columns contain hidden information","why":"They were made by a random number generator. There is nothing in them."},
  {"t":"Nothing useful. Training error falls with any extra column","ok":true,"why":"A model with more freedom can always fit its own rows at least as well. Only new rows can judge."},
  {"t":"The model was trained incorrectly before","why":"It was fine. It simply has more ways to bend towards the noise now."}]},
 {"id":"q2","q":"A team picks the 20 genes most related to a disease, using all 90 patients. Then they run 10-fold cross-validation with those genes and report 94%. What is wrong?","options":[
  {"t":"Ten folds are too many for 90 patients","why":"Ten folds are fine. The trouble started earlier."},
  {"t":"Nothing, since cross-validation was used","why":"Cross-validation only protects the steps that happen inside it."},
  {"t":"The genes were chosen with the help of the patients used for testing","ok":true,"why":"The choice has to be repeated inside each fold. Otherwise even random genes score well."}]},
 {"id":"q3","q":"You have 5,000 columns, 300 rows and an afternoon. What is a sensible first step?","options":[
  {"t":"A filter or the lasso inside a pipeline","ok":true,"why":"Both are quick and cope with more columns than rows. A wrapper can follow on the few that remain."},
  {"t":"A wrapper with a neural network","why":"That means training thousands of networks on 300 rows."},
  {"t":"Ordinary least squares on all columns","why":"With more columns than rows it fits the noise perfectly and predicts badly."}]}
]
```

## Summary

- Useless columns do harm, because the model cannot tell luck from meaning.
- Filter: quick, one column at a time. Lasso: chooses while it learns. Wrapper: tries sets, slowly.
- The choice of columns is part of the training. It belongs inside every fold.
- If a result looks too good and you chose columns first, repeat it with the choice inside.

Next: a model is trained and works. [Which columns does it rely on?](#/learn/feature-importance)

## Further reading

- [scikit-learn: Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html)
- [An Introduction to Variable and Feature Selection](https://www.jmlr.org/papers/v3/guyon03a.html), Guyon and Elisseeff, a classic and readable overview.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), section 7.10.2, “The wrong and right way to do cross-validation”.
