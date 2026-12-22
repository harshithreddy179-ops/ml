## What are we learning?

How to explain one single prediction: how much did each column push it up or down? The fair way to share the credit is called the [[shapley-value|Shapley value]], and the popular tool that computes it is called SHAP.

After this lesson you can:

- share out a prediction by hand for three columns,
- read a SHAP explanation and say it in plain words,
- say clearly what such an explanation does *not* prove.

## Why does it matter?

A bank refuses a loan. The customer asks: why me? “Because of the most important column in general” is no answer. This person may have been refused for an entirely different reason than the person before.

The same question helps you while building. If a prediction is wrong, its explanation often shows at once which column led the model astray.

## The idea in plain words

Three friends share a taxi. Driving Asha alone costs 100, Ben alone 120. Together, on a shared route, 150. Who saved the money, and how should the bill be split? It depends on who you imagine getting in first.

A prediction has the same problem. Start with the average flat and its average price. Now tell the model the facts about *your* flat one at a time: first the size, then the distance to the metro, then the area. The price moves with every fact. Write down how much each one moved it.

But the order matters. In a popular area every square metre is worth more. If the model hears the area first, the size will later move the price by more. So there is no single right order.

The solution is simple and fair: **use every possible order, and take the average.** That average is the Shapley value of a column.

::: analogy A choir and its applause
A choir gets more applause than any singer alone. To find out what the alto adds, let the singers enter the stage in every possible order and note how much the applause grows each time the alto walks in. The average growth is the alto’s fair share.
:::

::: check If the columns simply add up, with no influence on each other, does the order still matter?
No. If each square metre is worth the same everywhere, the size moves the price by the same amount whether it comes first or last. All orders give the same share. The orders only differ when columns work together.
:::

## See it happen

One flat, four facts, one predicted price. The upper bars run from the average price to the price of this flat.

@lab credit {}

1. Press **Join in a random order** a few times. Each dot below is what a column added in one order. Why do the dots of the size not fall on one spot?
2. Press **All 24 orders**. The white line is the average, and that is the Shapley value.
3. Switch the model to **Features only add**. What happens to the dots now?

## The mathematics

First we need to know what a prediction is worth when only *some* facts are known. Take a set $S$ of known columns. Give them the values of your flat, take all other columns from many ordinary flats, and average the predictions. Call this average $v(S)$.

Then the Shapley value of column $j$ is the average gain when $j$ joins:

$$
\phi_j = \frac{1}{d!}\sum_{\text{orders}} \Big[v\big(S\cup\{j\}\big) - v\big(S\big)\Big]
$$

::: symbols
$\phi_j$ | phi j | the Shapley value: the fair share of column $j$ in this one prediction
$d!$ | d factorial | the number of orders of $d$ columns. For 4 columns: $4\times3\times2\times1 = 24$
$S$ | S | the columns that joined before $j$ in this order
$S\cup\{j\}$ | S together with j | the same set after $j$ has joined
$v(S)$ | v of S | the average prediction when only the columns in $S$ are fixed to our values
:::

The shares always add up exactly:

$$
f(x) = \phi_0 + \phi_1 + \phi_2 + \dots + \phi_d
$$

::: symbols
$f(x)$ | f of x | the prediction for our flat
$\phi_0$ | phi nought | the starting point: the average prediction, before any fact is known
:::

It has been proved that no other way of sharing keeps all of these promises at once: the shares add up, equal contributions get equal shares, and a column that never changes anything gets nothing. The economist Lloyd Shapley showed this in 1953, long before anyone thought of explaining a model with it.

**The price is time.** With 20 columns there are $20!$ orders, more than two billion billion. The SHAP library uses shortcuts. For trees there is an exact one that takes fractions of a second, for other models it estimates from a sample of orders.

## A worked example

Two columns, size and area. The average price is 60. We ask the model four questions:

| Known facts | Average prediction |
|---|---|
| nothing | 60 |
| only the size | 80 |
| only the area | 70 |
| both | 100 |

There are two orders.

- **Size first:** the size adds $80 - 60 = 20$, then the area adds $100 - 80 = 20$.
- **Area first:** the area adds $70 - 60 = 10$, then the size adds $100 - 70 = 30$.

The averages: the size gets $(20 + 30)/2 = 25$, the area $(20 + 10)/2 = 15$. Check: $60 + 25 + 15 = 100$. The bill is paid in full.

## Build it from scratch

Exact Shapley values for a small model, by trying every order.

```python Every order, then the average
from itertools import permutations
import numpy as np

def price(size, metro, popular):                # in a popular area, size is worth more
    return 20 + 0.5 * size - 6 * metro + 0.2 * size * popular

ordinary = np.array([[60, 3, 0], [90, 1, 1], [120, 2, 0], [80, 4, 1]], float)
flat = np.array([150, 1, 1], float)             # the flat we want to explain
names = ["size", "metro", "popular"]

def worth(known):                               # average price if only these facts are known
    mixed = ordinary.copy()
    mixed[:, known] = flat[known]
    return np.mean([price(*row) for row in mixed])

shares = np.zeros(3)
orders = list(permutations([0, 1, 2]))
for order in orders:
    known = []
    for j in order:
        before = worth(known)
        known.append(j)
        shares[j] += worth(known) - before
shares /= len(orders)

print(f"average price {worth([]):.1f}")
for name, share in zip(names, shares):
    print(f"{name:8} {share:+6.1f}")
print(f"together {worth([]) + shares.sum():.1f}, prediction {price(*flat):.1f}")
```

```output
average price 57.2
size      +40.8
metro      +9.0
popular   +12.0
together 119.0, prediction 119.0
```

::: lines
def price … return | The model. The last part is the interaction: it only counts in a popular area
ordinary = … flat = | Four ordinary flats that stand for “the average”, and the one we want to explain
def worth … return | Copy the ordinary flats, write our values into the known columns, predict, and average. This is $v(S)$
orders = | All six orders of three columns
for order … known = | Each order begins with no facts known
for j in order … shares[j] | A column joins. What it adds is the difference between after and before
shares /= | From the sum over all orders to the average
print(f"together | The test: average plus shares must equal the prediction
:::

## The same thing with a library

A boosted model for loans, with 750 new ones to explain. We ask for shares in chance, so they read as percentage points.

```python Two risky loans, two different reasons
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/loans.csv")
X = df[["income", "amount", "months", "missed_payments", "other_debt"]]
X = X.assign(share=df["amount"] / df["months"] / df["income"])
X_train, X_new, y_train, y_new = train_test_split(X, df["defaulted"], stratify=df["defaulted"], random_state=0)
model = GradientBoostingClassifier(n_estimators=80, random_state=0).fit(X_train, y_train)

background = X_train.sample(100, random_state=0)
explainer = shap.TreeExplainer(model, data=background, model_output="probability")
shares = pd.DataFrame(explainer(X_new).values * 100, columns=X.columns)      # percentage points

for i in [651, 414]:
    print(f"loan {i}: chance of default {model.predict_proba(X_new[i:i+1])[0, 1]:.0%}")
    table = pd.DataFrame({"value": X_new.iloc[i], "points": shares.iloc[i]})
    print(table.to_string(float_format="{:,.2f}".format))

print("\naverage size of the shares, all 750 loans")
print(shares.abs().mean().sort_values(ascending=False).round(1).to_string())
```

```output
loan 651: chance of default 54%
                     value  points
income           30,600.00    2.68
amount          286,000.00    8.40
months               12.00   -0.45
missed_payments       1.00    7.54
other_debt            0.10   -1.77
share                 0.78   28.38
loan 414: chance of default 36%
                     value  points
income           42,200.00    3.65
amount          216,000.00   -0.96
months               36.00    0.08
missed_payments       3.00   24.02
other_debt            0.23    0.86
share                 0.14   -1.30

average size of the shares, all 750 loans
share              3.5
missed_payments    2.8
amount             2.0
other_debt         1.7
income             1.2
months             0.3
```

::: lines
X = X.assign … model = | The loan table with the share of income, and a boosted model trained on three quarters of it
background = | One hundred ordinary loans. They stand for “nothing is known yet”
explainer = … shares = | The exact method for trees. Times 100 gives percentage points
for i in … print(table | Two loans from the new ones: the values that were filled in, and what each one did to the chance
print(shares.abs() | Forget the signs and average over all loans. This gives an overall importance
:::

Read the first loan aloud: “The average chance is about 8%. The monthly payment would eat 78% of this income, and that alone adds 28 points.” The second is risky for another reason: three missed payments add 24 points, while the payment is no problem at all.

Same model, two people, two different explanations. An overall ranking could never show that.

## Common mistakes

::: mistake Turning an explanation into advice
“Missed payments add 24 points” does not promise that paying on time will lower *this* person’s chance by 24 points. The shares describe how the model combined the columns. They say nothing about what would happen if a person changed something in real life.
:::

- **Forgetting the starting point.** Shares are relative to the background you chose. Compared with other refused loans the explanation would look different.
- **Splitting hairs between related columns.** The loan and the share of income carry overlapping information. The credit is split between them, so read them together.
- **Mixing up units.** By default, explanations of a classifier are often in [[logits|log-odds]] and not in chances. Look at what the numbers add up to.
- **Trusting a clean picture.** A perfect explanation of a bad model is still a bad model.

## Try it yourself

```exercise
{"id":"sum","level":1,"q":"The average prediction is 40. The Shapley values of a row are +12, −5, +3 and 0. What does the model predict for this row?","answer":50,"tolerance":0.001,"slips":[{"value":10,"say":"That is the sum of the shares. Add the starting point."},{"value":60,"say":"Mind the minus sign in front of the 5."}],"hints":["Average plus all shares."],"solution":["$40 + 12 - 5 + 3 + 0 = 50$."]}
```

```exercise
{"id":"two","level":2,"q":"Average prediction 10. Only A known: 16. Only B known: 12. Both known: 24. What is the Shapley value of A?","answer":9,"tolerance":0.001,"slips":[{"value":6,"say":"That is A joining first. Average with the case in which B joined before."},{"value":12,"say":"That is A joining second. Average with the case in which A joins first."},{"value":5,"say":"That is the share of B."}],"hints":["A first: $16 - 10$. A second: $24 - 12$.","Take the average of the two."],"solution":["A first adds 6, A second adds 12. The average is 9.","B gets $(2 + 8)/2 = 5$. Check: $10 + 9 + 5 = 24$."]}
```

```exercise
{"id":"orders","level":3,"q":"To compute exact values you need $v(S)$ for every set of known columns, once each. How many different sets are there for 10 columns?","answer":1024,"tolerance":0.01,"slips":[{"value":100,"say":"Each column is either known or unknown. That doubles the number of sets for every column."},{"value":3628800,"say":"That is the number of orders, 10 factorial. Many orders pass through the same sets."},{"value":1023,"say":"Count the empty set too. It is the average prediction."}],"hints":["Every column has two states: known or not.","$2 \\times 2 \\times \\dots$, ten times."],"solution":["$2^{10} = 1024$ sets. That is far less than the 3,628,800 orders, and it still doubles with every further column. With 30 columns it is already over a billion."]}
```

**A larger challenge.** In the from-scratch code, give all four ordinary flats the same values as our flat. What are the shares now? Explain it in one sentence.

## Check your understanding

```quiz
[
 {"id":"q1","q":"A column has a Shapley value of 0 for one particular prediction. What does that mean?","options":[
  {"t":"The model never uses this column","why":"For another row it may matter a lot. Shapley values belong to one prediction."},
  {"t":"For this row, knowing the column moved the prediction by nothing on average","ok":true,"why":"Perhaps the value is simply an ordinary one."},
  {"t":"The value of the column is zero","why":"The value of the column and its share are different things."}]},
 {"id":"q2","q":"Why is one order of joining not enough?","options":[
  {"t":"One order gives shares that do not add up","why":"In every single order the shares add up. That is not the problem."},
  {"t":"Computers need several runs to be exact","why":"One order can be computed exactly."},
  {"t":"What a column adds can depend on which columns are already known","ok":true,"why":"Averaging over all orders removes the advantage or disadvantage of being early."}]},
 {"id":"q3","q":"A SHAP chart says that “postcode” raised a refusal by 15 points. What should worry you most?","options":[
  {"t":"The model may be using the postcode as a stand-in for something it must not use","ok":true,"why":"Postcodes can carry income, origin or age. The explanation has shown you where to look, and now people have to decide."},
  {"t":"Fifteen is an odd number","why":"Its size is a matter of the model and the background."},
  {"t":"SHAP cannot handle postcodes","why":"It handles whatever the model handles."}]}
]
```

## Summary

- A Shapley value is the average change of the prediction when a column joins, over every order.
- The shares plus the average prediction give exactly the prediction.
- They explain one row. Averaging their sizes over many rows gives an overall ranking.
- They describe the model, not the world. An explanation is a starting point for questions.

This was the last lesson of the module. Try the project [Predict loan defaults](#/projects/loan-approval), where you will need all of it.

## Further reading

- [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874), Lundberg and Lee, 2017, the paper behind SHAP.
- [The SHAP documentation](https://shap.readthedocs.io/en/latest/), with many pictures and how to read them.
- [Interpretable Machine Learning: Shapley values](https://christophm.github.io/interpretable-ml-book/shapley.html), Christoph Molnar.
