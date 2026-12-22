## What are we learning?

The order in which a machine learning project is done: from a question, to a table, to a score you can believe. Along the way you will meet **features**, **labels**, and the three piles that every dataset is split into.

After this lesson you can:

- tell a feature from a label,
- split a table into three parts, and say what each part is for,
- judge a score by its baseline and by its own uncertainty.

## Why does it matter?

Most failed projects do not fail inside the algorithm. They fail because the question was vague, because the test was too easy, or because nobody checked what doing nothing would have scored. All three mistakes are free to avoid.

## The idea in plain words

A **[[feature]]** is something you know at the moment of prediction. A **[[label]]** is the thing you want to know. One row is one example.

Then comes the most important habit in the field: hide some rows before you begin.

::: check You compared ten models on the validation set. Why is the winner’s score there not an honest number to report?
Because you picked it *for* that score. Among ten models some are lucky on exactly these rows, and the winner is often one of the lucky ones. The test set took no part in the choice, so luck cannot have been selected there.
:::

- The **[[training-set|training set]]** is what the model learns from.
- The **[[validation-set|validation set]]** is what *you* learn from. You compare models on it and choose.
- The **[[test-set|test set]]** is opened once, at the end, to find out the truth.

::: analogy Homework, a practice exam, and the exam
Homework is where you learn, so a good mark there proves little. A practice exam tells you whether to study more. If you have seen the real exam in advance, its mark means nothing.
:::

## See it happen

In this laboratory a model is always scored on the orange part, which it did not see during training. Each round uses a different part.

@lab folds {"data":"signal","leak":true}

1. Look at the scores of single rounds. The model and the data are the same kind each time, yet the scores jump. One small test set is a noisy measurement.
2. Press **20 more tables** and look at how far whole experiments spread.

## The mathematics

What you want is a low error on data that does not exist yet:

$$
R(f) = \mathbb{E}_{(x,y)}\big[\,\text{loss}(f(x),\,y)\,\big]
$$

::: symbols
$f$ | f | the model
$\text{loss}(f(x),\,y)$ | the loss of f of x and y | how wrong the model is on one example
$\mathbb{E}_{(x,y)}$ | the expectation over x and y | the average over all examples that could ever come, not only the ones in your table
$R(f)$ | the risk of f | the error you will have to live with once the model is in use
:::

You cannot compute it. A test set of $n$ rows estimates it. For accuracy $p$ the estimate has a standard error of

$$
\text{SE} = \sqrt{\frac{p(1-p)}{n}}
$$

::: symbols
$\text{SE}$ | the standard error | how much the accuracy would vary from one test set to the next
$p$ | p | the accuracy, as a number between 0 and 1
$1-p$ | one minus p | the share of errors
$n$ | n | the number of test rows
:::

With 100 test rows and an accuracy of 80%, that is $\sqrt{0.8\cdot0.2/100} = 0.04$. The honest statement is “about 80%, give or take 8 points”. A model that scores 82% on the same rows is not clearly better.

## A worked example

891 passengers of the Titanic. Label: did this person survive? 38% did.

- **Baseline:** always answer “no”. It is right 62% of the time. Any model has to beat 62%, not 50% and not 0%.
- **A rule:** answer “yes” for women. This needs no learning at all, and it is right for about 79% of passengers.
- **A model** must now beat 79% on hidden rows to be worth its trouble.

Without the first two lines, a model with 78% would have looked like a success.

## Build it from scratch

```python Split a table by hand
import random

rows = list(range(20))          # stand-ins for 20 examples
random.seed(3)
random.shuffle(rows)            # the file may be sorted, so shuffle first

train, valid, test = rows[:12], rows[12:16], rows[16:]
print(train)
print(valid, test)
print("overlap:", set(train) & set(valid) | set(train) & set(test) | set(valid) & set(test))
```

```output
[8, 3, 6, 5, 15, 16, 2, 12, 0, 1, 13, 10]
[19, 9, 14, 11] [4, 17, 18, 7]
overlap: set()
```

::: lines
rows = | Twenty examples, represented by their row numbers
random.seed(3) … random.shuffle(rows) | Mix them. The seed makes the mixing repeatable
train, valid, test = | Twelve, four and four rows
print("overlap:" | `&` finds what two sets share, and `|` puts sets together. An empty set means that no row stands in two parts
:::

Shuffle, cut, and check that nothing is in two piles. That is all a split is.

## The same thing with a library

`stratify` keeps the share of survivors equal in both parts, which matters when one class is rare.

```python From question to honest score
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv")
X = pd.DataFrame({"female": df["sex"] == "female", "class": df["pclass"], "fare": df["fare"]})
y = df["survived"]

rest_X, test_X, rest_y, test_y = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
train_X, valid_X, train_y, valid_y = train_test_split(rest_X, rest_y, test_size=0.25, stratify=rest_y, random_state=0)
print(len(train_X), len(valid_X), len(test_X))

print("always no      ", round((valid_y == 0).mean(), 3))
print("women survive  ", round((valid_X["female"] == valid_y).mean(), 3))
for depth in [1, 3, 6, 20]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(train_X, train_y)
    print(f"tree, depth {depth:2}  train {model.score(train_X, train_y):.3f}  validation {model.score(valid_X, valid_y):.3f}")

final = DecisionTreeClassifier(max_depth=3, random_state=0).fit(rest_X, rest_y)
print("test, opened once:", round(final.score(test_X, test_y), 3))
```

```output
534 178 179
always no       0.618
women survive   0.809
tree, depth  1  train 0.783  validation 0.809
tree, depth  3  train 0.811  validation 0.820
tree, depth  6  train 0.848  validation 0.820
tree, depth 20  train 0.918  validation 0.809
test, opened once: 0.799
```

::: lines
df = … y = | Three features that were known before the ship sank, and the label: 1 for survived, 0 for not
rest_X, test_X … train_X, valid_X | Two cuts. First 20% go aside as the test set. Then a quarter of the rest becomes the validation set. That makes 60, 20 and 20 percent
print("always no | The first baseline: how often is “no” the right answer?
print("women survive | The second one, a rule without any learning
for depth in … print(f"tree | Four trees that may ask 1, 3, 6 or 20 questions in a row. `score` gives the accuracy
final = … print("test, opened | The choice is made. Train once more on everything outside the test set, and only then open it
:::

Read the training column, then the validation column. A deeper tree always looks better on the rows it has studied. That gap is the subject of [the next lessons](#/learn/overfitting).

## Common mistakes

::: mistake Looking at the test set more than once
Each time you change the model because of the test score, a little of the test set leaks into your choices. After twenty rounds it is just another validation set, and you have no honest number left.
:::

- **No baseline.** 95% accuracy is worthless if 95% of the rows share one label.
- **Splitting rows when you should split people.** If one patient has ten scans, all ten must fall on the same side. Otherwise the model can recognise the patient.
- **Shuffling time.** To predict next month, train on the past and test on the future. Never the reverse.
- **A label nobody checked.** “Did not pay” may mean “paid by another route”. Ask where the label comes from.

## Try it yourself

```exercise
{"id":"baseline","level":1,"q":"In a table of 500 transactions, 20 are fraud. What accuracy, in percent, does a program get that always answers “not fraud”?","answer":96,"tolerance":0.01,"slips":[{"value":4,"say":"That is the share it gets wrong."},{"value":0.96,"say":"Give the answer in percent."}],"hints":["It is right for every row that is not fraud.","480 of 500"],"solution":["480/500 = 96%. And it finds no fraud at all, so accuracy is the wrong measure here."]}
```

```exercise
{"id":"se","level":2,"q":"A model has 90% accuracy on 900 test rows. What is the standard error of that accuracy, in percentage points?","answer":1,"tolerance":0.01,"slips":[{"value":0.01,"say":"Correct as a fraction. In percentage points, multiply by 100."},{"value":0.0001,"say":"You forgot the square root."}],"hints":["$\\sqrt{p(1-p)/n}$ with $p = 0.9$.","0.09 / 900 = 0.0001"],"solution":["$\\sqrt{0.9\\cdot0.1/900} = \\sqrt{0.0001} = 0.01$, so 1 percentage point."]}
```

```exercise
{"id":"rows","level":3,"q":"How many test rows do you need so that an accuracy of 80% has a standard error of only half a percentage point?","answer":6400,"tolerance":1,"slips":[{"value":1600,"say":"That gives a standard error of one whole point."},{"value":32,"say":"Square the standard error before dividing."}],"hints":["Turn the formula round: $n = p(1-p)/\\text{SE}^2$.","Half a point is 0.005."],"solution":["$n = 0.8 \\times 0.2 / 0.005^2 = 0.16 / 0.000025 = 6400$ rows.","To halve the error you need four times the rows. That is why leaderboards that differ in the third decimal place rarely mean much."]}
```

**A larger challenge.** In the notebook, repeat both splits with twenty different values of `random_state`, and collect the validation accuracy of the tree with depth 3. How far apart are the best and the worst? What would you have believed if you had seen only the best one?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You want to predict whether a customer will cancel next month. Which column may not be a feature?","options":[
  {"t":"Months since joining","why":"Known today, so it is allowed."},
  {"t":"Date of the cancellation call","ok":true,"why":"It exists only after the event. Using it is leakage."},
  {"t":"Number of complaints last month","why":"Known at the time of prediction."}]},
 {"id":"q2","q":"What is the validation set for?","options":[
  {"t":"Fitting the weights","why":"That is the training set."},
  {"t":"Reporting the final result","why":"You chose the winner because it did well there, so its score is too optimistic."},
  {"t":"Choosing between models and settings","ok":true,"why":"It guides your decisions, which is why the final number must come from elsewhere."}]},
 {"id":"q3","q":"Your data has 10 photos of each of 200 people. How do you split it?","options":[
  {"t":"Put all photos of a person on the same side","ok":true,"why":"The test must show people the model has never met."},
  {"t":"Shuffle the 2,000 photos and take 20%","why":"Nearly every test person would also be in training."},
  {"t":"Use the first photo of each person for testing","why":"The model has then seen nine photos of everyone in the test."}]}
]
```

## Summary

- Features are known when you predict. The label is what you want.
- Train to learn, validate to choose, test once to report.
- Score a trivial baseline before you score a model.
- A test score is an estimate with an error of its own.

## Further reading

- [scikit-learn: Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html)
- [Domingos, A Few Useful Things to Know About Machine Learning](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf), nine readable pages.
