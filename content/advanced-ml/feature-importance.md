## What are we learning?

How to ask a trained model which columns it relies on, with a method that works for every kind of model: [[permutation-importance|permutation importance]].

After this lesson you can:

- measure the importance of a column by spoiling it,
- explain why the importances that come with a random forest can mislead you,
- recognise the trap of two columns that say the same thing.

## Why does it matter?

You will be asked “What drives the prediction?” by colleagues, by customers, and in some countries by law. You need to know it yourself as well. If the model leans on a column that should not matter, such as the row number, you have found a bug before it cost anything.

## The idea in plain words

Want to know how much a football team depends on one player? Send in somebody at random for that player and see how the results change.

Do the same with a column. Take the trained model and a table of new rows. Shuffle the values of one column, so that every row gets a value that belongs to some other row. Everything else stays. Now let the model predict again.

- If it gets much worse, it was relying on that column.
- If nothing changes, it was not using it.

The model is not trained again. You only spoil its input.

::: analogy Mixed-up name tags
At a party, everyone wears a tag with their profession. If you mix up the tags, the host who introduces people by profession fails completely. A host who knows everyone’s face does not even notice. Whether the tags matter depends on the host, not only on the tags.
:::

::: check Why shuffle the column, and not simply set it to zero?
Zero may be a value that never occurs, such as a flat of 0 square metres, and the model would react to nonsense. Shuffling keeps all the usual values. Only the link between the value and its row is broken.
:::

## See it happen

A model has learned the prices of 320 invented flats. The dots show its predictions for 150 others. Press a column to shuffle it.

@lab shuffle {}

1. Shuffle the **Size**. The dots scatter. The average error grows by a large amount, and that number is the importance.
2. Shuffle the **Door number**. Nothing moves, because the model learned to ignore it.
3. Tick **Add a twin**. The size now stands in the table twice, once in square metres. Shuffle each of the two. Both look less important than the size did on its own.

## The mathematics

Let $E$ be the error of the model on a table of new rows. Shuffle column $j$, measure again, and repeat this $R$ times with different shuffles:

$$
I_j = \frac{1}{R}\sum_{r=1}^{R} E\!\left(X^{(j,r)}\right) - E(X)
$$

::: symbols
$I_j$ | I j | the importance of column $j$: how much worse the model gets without it
$X$ | X | the untouched table of new rows
$X^{(j,r)}$ | X with column j shuffled, round r | the same table after shuffle number $r$ of column $j$
$E(\cdot)$ | the error of | any error you care about. With a score such as AUC, turn the subtraction around
$\frac1R\sum$ | the average over rounds | one shuffle can be lucky, so we average several
:::

Three things follow from this definition.

- The importance is measured in the units of the error. “Shuffling the size costs 15 lakh” is a sentence everyone understands.
- It describes *this model*. Another model may lean on other columns and be just as good.
- It can be slightly below zero. That is luck, and means: not important.

**The trap.** Suppose two columns carry the same information. When you spoil one, the other still helps the model out. Both look unimportant, although together they decide everything. For columns that belong together, shuffle them together.

## A worked example

A model predicts three rows with an average error of 2. We shuffle the column “rooms” three times and get errors of 5, 6 and 4. The column “colour” gives 2, 3 and 1.

- Rooms: the average is $(5 + 6 + 4)/3 = 5$, so the importance is $5 - 2 = 3$.
- Colour: the average is $(2 + 3 + 1)/3 = 2$, so the importance is $2 - 2 = 0$.

One lucky shuffle of the colour gave an error of 1, lower than without shuffling. If you had stopped after that one, you might have thought that the colour does harm.

## Build it from scratch

Eight lines are enough, and they work for every model with a `predict` function.

```python Spoil one column at a time
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(0)
n = 600
size = rng.uniform(40, 200, n)               # square metres
metro = rng.uniform(0, 5, n)                 # kilometres
door = rng.integers(1, 90, n)                # the number on the door
price = 20 + 0.6 * size - 8 * metro + rng.normal(0, 6, n)
X = np.column_stack([size, metro, door])

model = GradientBoostingRegressor(random_state=0).fit(X[:400], price[:400])
new_X, new_y = X[400:], price[400:]

def error(table):
    return np.mean(np.abs(model.predict(table) - new_y))

before = error(new_X)
print(f"error with every column intact: {before:.1f}")
for j, name in enumerate(["size", "metro", "door"]):
    worse = []
    for _ in range(20):
        spoiled = new_X.copy()
        spoiled[:, j] = rng.permutation(spoiled[:, j])
        worse.append(error(spoiled))
    print(f"{name:6} importance {np.mean(worse) - before:5.1f}")
```

```output
error with every column intact: 5.4
size   importance  24.6
metro  importance   9.1
door   importance  -0.0
```

::: lines
size = … X = | Invented flats. The price depends on the size and the distance to the metro. The door number is there to test the method
model = … new_X, new_y = | Train on 400 flats and keep 200 for asking questions
def error … return | The average miss on the new flats, for any version of their table
before = … print | The starting point. Everything is compared with this number
for j, name … worse = | Take one column after the other
for _ in … worse.append | Twenty times: copy the table, shuffle one column in the copy, measure the error
print(f"{name:6} | The average error with the column spoiled, minus the error before
:::

## The same thing with a library

`permutation_importance` does the same. We compare it with the numbers that a random forest delivers for free, called [[impurity-importance|impurity importance]]. To test both, one column is filled with random numbers.

```python Two rankings, one of them fooled
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/loans.csv")
X = df[["income", "amount", "months", "missed_payments", "other_debt"]]
X = X.assign(share=df["amount"] / df["months"] / df["income"])
X = X.assign(random=np.random.default_rng(0).normal(size=len(X)))
y = df["defaulted"]
X_train, X_new, y_train, y_new = train_test_split(X, y, stratify=y, random_state=0)

forest = RandomForestClassifier(300, random_state=0).fit(X_train, y_train)
spoil = permutation_importance(forest, X_new, y_new, scoring="roc_auc", n_repeats=20, random_state=0)

table = pd.DataFrame({
    "impurity": forest.feature_importances_,
    "permutation": spoil.importances_mean,
    "plus or minus": spoil.importances_std,
}, index=X.columns)
print(table.sort_values("permutation", ascending=False).round(3))
```

```output
                 impurity  permutation  plus or minus
share               0.232        0.062          0.016
missed_payments     0.073        0.044          0.015
other_debt          0.138        0.030          0.010
income              0.168        0.018          0.008
amount              0.177        0.010          0.015
months              0.048        0.006          0.008
random              0.164       -0.003          0.009
```

::: lines
X = X.assign(random | The spy: a column that cannot have any influence
X_train, X_new | A quarter of the loans is kept for the questions
forest = | A random forest with 300 trees
spoil = | Shuffle each column 20 times on the new rows and note how far the AUC falls
table = … index | Both kinds of importance side by side
print | Sorted by the permutation importance
:::

Look at the last row. The forest’s own importance places the random column above missed payments and close to the income. Shuffling says that it is worth nothing, which is the truth.

Why is the free number fooled? It adds up how much each column helped to split the *training* rows. A column with thousands of different values offers thousands of places to split, so by luck one of them always looks good. Deep trees use it again and again.

::: note How do I read the last column?
The importance of the amount is smaller than its own wobble. Treat such a column as “perhaps a little, perhaps nothing”. Only differences that are clearly larger than the wobble deserve an explanation.
:::

## Common mistakes

::: mistake Reading importance as cause
“Missed payments are the most important column” means that this *model* uses them. It does not mean that missed payments *cause* a default. Perhaps both come from a third thing, such as losing a job. The model knows patterns in a table and nothing about the world behind it.
:::

- **Measuring on the training rows.** There, a column that was only memorised looks important. Use rows the model has not seen.
- **Trusting a small importance when columns are related.** Look at the correlations first. Then shuffle related columns as a group, or remove one and train again.
- **Explaining a bad model.** If the model is not better than guessing, its importances explain nothing worth knowing. Check the score first.

## Try it yourself

```exercise
{"id":"warm","level":1,"q":"A model has an average error of 7.5. With the column “age” shuffled, the errors are 8.5, 9.0 and 9.5. What is the importance of the age?","answer":1.5,"tolerance":0.001,"slips":[{"value":9,"say":"That is the average after shuffling. Subtract the error before."},{"value":2,"say":"Take the average of all three shuffles, not the worst one."}],"hints":["Average the three errors.","Subtract 7.5."],"solution":["$(8.5 + 9.0 + 9.5)/3 = 9.0$, and $9.0 - 7.5 = 1.5$."]}
```

```exercise
{"id":"score","level":2,"q":"Now the measure is a score, where larger is better. The AUC is 0.81. After shuffling a column it is 0.74 and 0.76. What is the importance?","answer":0.06,"tolerance":0.0011,"slips":[{"value":-0.06,"say":"For a score, turn the subtraction around: before minus after. Then important columns get a positive number."},{"value":0.75,"say":"That is the average after shuffling. Compare it with 0.81."}],"hints":["With a score, importance is *before* minus *after*.","The average after shuffling is 0.75."],"solution":["$0.81 - 0.75 = 0.06$. The model loses six points of AUC without this column."]}
```

```exercise
{"id":"twins","level":3,"q":"A model uses $\\hat y = 3a + 3b$, and the columns $a$ and $b$ are identical, both between 0 and 10. A colleague builds an equally good model $\\hat y = 6a$ and leaves $b$ out. By what factor is the average size of the error caused by shuffling $a$ larger in the colleague’s model?","answer":2,"tolerance":0.01,"slips":[{"value":1,"say":"The two models predict the same, but they react differently when only $a$ is spoiled."},{"value":4,"say":"That would be the factor for *squared* errors. Here we look at the size of the error."}],"hints":["If a shuffle changes $a$ by some amount $d$, the first model changes by $3d$.","The second model changes by $6d$."],"solution":["First model: a change $d$ in $a$ moves the prediction by $3d$, because $b$ still holds the right value. Second model: $6d$.","The factor is $6d / 3d = 2$. So $a$ looks twice as important in the second model, although both models are equally good and use the same information."]}
```

**A larger challenge.** Add a copy of `share` to the loan table, plus a tiny amount of noise. Train again and compare the permutation importance of the pair with the value above. Then shuffle both together.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Shuffling a column changes nothing in the error. What may you conclude?","options":[
  {"t":"The column has no relation to the target","why":"It may have one. Perhaps another column carries the same information."},
  {"t":"This model can do without the column, given the other columns","ok":true,"why":"That is exactly what was measured. No more."},
  {"t":"The model has a bug","why":"A model that ignores a useless or redundant column does the right thing."}]},
 {"id":"q2","q":"A customer number is the most important column in your forest’s own ranking. What happened?","options":[
  {"t":"Customer numbers predict behaviour","why":"Unless numbers were given out in some meaningful order, they cannot."},
  {"t":"The forest needs more trees","why":"More trees would make the ranking more stable, but equally wrong."},
  {"t":"The number has a different value in every row, which offers many chances for lucky splits","ok":true,"why":"Impurity importance favours columns with many values. Check with shuffling on new rows, and remove the number."}]},
 {"id":"q3","q":"Why are the importances computed on rows that the model has not seen?","options":[
  {"t":"Because on training rows a memorised column also looks important","ok":true,"why":"A deep forest knows its training rows by heart, using any column at hand. New rows show what really generalises."},
  {"t":"Because shuffling is not allowed on training rows","why":"It is possible. The answer would only be less useful."},
  {"t":"Because it is faster","why":"Speed depends on the number of rows, not on which ones."}]}
]
```

## Summary

- Spoil a column by shuffling it. How much worse the model gets is its importance.
- It works with any model and any error, needs no retraining, and speaks in the units of the error.
- The free importances of tree models favour columns with many different values.
- Columns that say the same thing hide each other. Shuffle them together.
- Importance is about the model, not about causes.

So far we know what matters *overall*. The next lesson explains [one single prediction](#/learn/shap).

## Further reading

- [scikit-learn: Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html), with a clear section on correlated features.
- [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/), Christoph Molnar, free online. The best next book on this topic.
- [Random Forests](https://link.springer.com/article/10.1023/A:1010933404324), Leo Breiman, 2001, where the idea first appeared.
