## What are we learning?

How a program can invent its own flowchart: a **[[decision-tree|decision tree]]**. It asks one yes-or-no question after another until the answer is clear.

After this lesson you can:

- measure how mixed a group is,
- find the best question for a small table by hand,
- stop a tree before it begins to memorise.

## Why does it matter?

A small tree can be printed and followed by anyone, with no mathematics. And hundreds of trees together, which are the subject of the next two lessons, are still the strongest tool for most tables of data.

## The idea in plain words

Start with all examples in one mixed heap. Look for the question that sorts it best, such as “is the fare below 15?”. Now you have two heaps, each a little purer. Do the same with each heap. Stop when a heap is pure, or too small to bother with.

::: analogy Twenty questions
You are guessing an animal. “Is it bigger than a dog?” is a good first question. “Is it a zebra?” is a bad one, because the answer is nearly always no and tells you little. A good question splits what is still possible.
:::

## See it happen

You are the algorithm. Drag the dashed line and press **Ask this**.

@lab tree {"data":"clouds"}

1. Find the question with the largest gain by hand, then press **Best question** to compare.
2. Choose **Opposite corners**. No first question helps much, and yet two questions in a row solve it. The algorithm cannot see that far ahead.
3. Grow to depth 10. Look at the last two numbers.

## The mathematics

How mixed is a heap? Let $p_c$ be the share of class $c$. Two measures are common. **[[entropy|Entropy]]**, in bits:

$$
H=-\sum_c p_c\log_2 p_c
$$

::: symbols
$H$ | the entropy | how mixed the heap is, in bits. One bit is the answer to one fair yes-or-no question
$p_c$ | p c | the share of class $c$ in the heap
$\log_2$ | the logarithm to base 2 of | it answers the question: 2 to which power gives this number? $\log_2 8 = 3$ and $\log_2 \tfrac12 = -1$
$-$ | minus | shares are below 1, so their logarithms are negative. The minus makes $H$ positive
:::

and **[[gini|Gini impurity]]**, the chance that two random draws have different labels:

$$
G=1-\sum_c p_c^2
$$

::: symbols
$p_c^2$ | p c squared | the chance that two random draws both belong to class $c$
$1-\sum_c p_c^2$ | one minus the sum | the chance that they belong to different classes
:::

Both are 0 for a pure heap and largest for an even mixture: 1 bit, or 0.5, for two classes.

The **[[information-gain|information gain]]** of a question is the impurity before, minus the average impurity after, weighted by size:

$$
\text{gain}=H(\text{all})-\left(\frac{n_L}{n}H(L)+\frac{n_R}{n}H(R)\right)
$$

::: symbols
$H(L),\; H(R)$ | H of L, H of R | the entropy of the left heap and of the right heap
$\frac{n_L}{n}$ | n L over n | the share of all rows that go to the left
:::

The algorithm tries every feature and every cut between neighbouring values, and takes the best. It is **greedy**: it never reconsiders. For regression, the variance of the heap takes the place of entropy, and a leaf predicts the average.

::: check A question splits 100 rows into 1 and 99. The heap with a single row is perfectly pure. Is this a good question?
Hardly ever. The pure heap counts with a weight of only 1/100, so the average impurity hardly changes. The weights in the formula are there to stop such questions from winning.
:::

## A worked example

10 loans: 5 repaid, 5 not. $H=1$ bit.

Question 1, “has a job?”: yes gives 4 repaid and 1 not, no gives 1 and 4.

$$
H = -0.8\log_2 0.8-0.2\log_2 0.2 = 0.722
$$

on both sides, so the gain is $1-0.722=0.278$.

Question 2, “owns a car?”: 3 and 3 on one side, 2 and 2 on the other. Both sides are as mixed as before. The gain is 0. Ask about the job.

## Build it from scratch

```python Grow a tree with recursion
import numpy as np

def entropy(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def best_split(X, y):
    best = (0.0, None, None)
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        for cut in (values[1:] + values[:-1]) / 2:              # halfway between neighbours
            left = X[:, j] < cut
            after = left.mean() * entropy(y[left]) + (~left).mean() * entropy(y[~left])
            if entropy(y) - after > best[0] + 1e-12:
                best = (entropy(y) - after, j, cut)
    return best

def grow(X, y, depth, names, space=""):
    gain, j, cut = best_split(X, y) if depth else (0, None, None)
    if j is None:
        print(f"{space}-> {np.bincount(y).argmax()}   {np.bincount(y, minlength=2)}")
        return
    print(f"{space}{names[j]} < {cut:.2f} ?   gain {gain:.3f}")
    left = X[:, j] < cut
    grow(X[left], y[left], depth - 1, names, space + "   yes ")
    grow(X[~left], y[~left], depth - 1, names, space + "   no  ")

rng = np.random.default_rng(1)
X = rng.uniform(0, 10, (60, 2))
y = ((X[:, 0] > 4) & (X[:, 1] < 6)).astype(int)                  # the rule to be rediscovered
grow(X, y, 3, ["income", "debt"])
```

```output
debt < 5.85 ?   gain 0.394
   yes income < 4.28 ?   gain 0.935
   yes    yes -> 0   [13  0]
   yes    no  -> 1   [ 0 24]
   no  -> 0   [23  0]
```

::: lines
def entropy(y): … return float | Count the classes, turn the counts into shares, leave out the zeros, and apply the formula
def best_split … return best | Try every feature, and every cut halfway between two neighbouring values. Remember the one with the largest gain
def grow … gain, j, cut = | Called once for every heap. `space` only makes the printed tree look like a tree
if j is None: … return | No question helps any more, or the depth is used up. This is a leaf, and it answers with its most frequent class
print(f"{space}{names[j]} … grow(X[~left] | Print the question, divide the rows, and let the function call itself for both heaps
rng = … grow(X, y, 3 | 60 invented people. The hidden rule: income above 4 *and* debt below 6
:::

It rediscovered the rule from 60 examples, with cuts close to 4 and 6.

## The same thing with a library

```python A tree you can read, and one you should not trust
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv")
X = pd.DataFrame({"female": (df["sex"] == "female").astype(int), "class": df["pclass"], "age": df["age"], "fare": df["fare"]})
y = df["survived"]
print(export_text(DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y), feature_names=list(X.columns)))
print("depth  own rows  unseen rows  leaves")
for depth in [1, 2, 3, 5, 8, None]:
    m = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
    unseen = cross_val_score(m, X, y, cv=5).mean()
    print(f"{str(depth):>5}  {m.score(X, y):8.3f}  {unseen:11.3f}  {m.get_n_leaves():6}")
```

```output
|--- female <= 0.50
|   |--- age <= 6.50
|   |   |--- class: 1
|   |--- age >  6.50
|   |   |--- class: 0
|--- female >  0.50
|   |--- class <= 2.50
|   |   |--- class: 1
|   |--- class >  2.50
|   |   |--- class: 0

depth  own rows  unseen rows  leaves
    1     0.787        0.787       2
    2     0.796        0.773       4
    3     0.822        0.808       8
    5     0.841        0.804      26
    8     0.883        0.805      69
 None     0.980        0.780     204
```

::: lines
X = … y = | Four features of the passengers, and who survived
print(export_text | A tree that asks two questions in a row, printed as text. `class: 1` means survived
for depth in … print(f"{str(depth) | Deeper and deeper trees, judged on the rows they studied and on rows left out. `None` means no limit
:::

There are missing ages here, and nothing was filled in. In scikit-learn, trees can learn which side the rows with a gap should go to.

## Common mistakes

::: mistake Letting it grow until every leaf is pure
It then memorises. Limit `max_depth`, ask for `min_samples_leaf`, or grow it fully and cut back the branches that do not pay for themselves (`ccp_alpha`, called pruning).
:::

- **Trusting the exact shape.** Change a few rows and the first question can change, and with it everything below.
- **Features with many different values.** They offer more cuts, so they look good by luck.
- **Expecting it to extend a trend.** A leaf predicts an average it has seen. It will never predict a price above the highest one in the data.

**Strengths:** readable, no scaling, handles mixed data and combinations of features. **Weaknesses:** unstable, and poor at smooth or diagonal borders. **Use it** alone when people must follow the reasoning. **It fails** on diagonal borders, which it has to imitate with a staircase.

## Try it yourself

```exercise
{"id":"gini","level":1,"q":"A leaf holds 3 circles and 1 cross. What is its Gini impurity?","answer":0.375,"tolerance":0.001,"slips":[{"value":0.625,"say":"Subtract that from 1."},{"value":0.25,"say":"That is the share of crosses."}],"hints":["$1-(0.75^2+0.25^2)$"],"solution":["$1-0.5625-0.0625 = 0.375$"]}
```

```exercise
{"id":"gain","level":2,"q":"Entropy before is 1.0. A question sends 40% of the rows to a pure heap and 60% to one with entropy 0.9. What is the gain?","answer":0.46,"tolerance":0.001,"slips":[{"value":0.55,"say":"Weight the two sides by their size."},{"value":0.54,"say":"That is the entropy after. Subtract it from 1."}],"hints":["After: 0.4 × 0 + 0.6 × 0.9"],"solution":["1 − 0.54 = 0.46"]}
```

```exercise
{"id":"variance","level":3,"q":"Trees can predict numbers too. A heap holds the values 10, 12, 30 and 32. A question sends 10 and 12 to the left, 30 and 32 to the right. By how much does the average variance fall?","answer":100,"tolerance":0.01,"slips":[{"value":101,"say":"That is the variance before. Subtract what is left in the two new heaps."},{"value":99,"say":"The two heaps have a variance of 1 each. Their weighted average is 1, not 2."}],"hints":["The mean before is 21, and the distances from it are 11, 9, 9 and 11.","In each new heap the values lie 1 away from their mean."],"solution":["Before: $(121 + 81 + 81 + 121)/4 = 101$.","After: both heaps have the variance 1, so the weighted average is 1.","The variance falls by $101 - 1 = 100$. The left leaf will predict 11, the right one 31."]}
```

**A larger challenge.** In the notebook, draw 20 samples of the passengers with repetition (`df.sample(frac=1, replace=True)`), grow a tree of depth 2 on each, and write down its first two questions. How often are they the same? What does that say about sentences that begin with “the model has found that …”?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You replace every income by its logarithm. What happens to the tree’s predictions on the training rows?","options":[
  {"t":"They become more accurate","why":"No new information was added."},
  {"t":"They stay the same","ok":true,"why":"The order of the values is unchanged, so the same groups can be formed."},
  {"t":"They get worse for high incomes","why":"The tree only asks which side of a cut a value is on."}]},
 {"id":"q2","q":"Why does a greedy tree struggle at first with the opposite corners?","options":[
  {"t":"No single question reduces the mixture, although two together would","ok":true,"why":"It judges one question at a time and cannot plan ahead."},
  {"t":"The border is curved","why":"It consists of straight lines along the axes, which suits a tree."},
  {"t":"Entropy cannot be computed there","why":"It is simply close to 1 on both sides."}]},
 {"id":"q3","q":"A regression tree is trained on house prices up to 300. What can it predict for a palace?","options":[
  {"t":"Any number, following the trend","why":"A tree does not extend trends."},
  {"t":"An error message","why":"Every input ends in some leaf."},
  {"t":"At most 300","ok":true,"why":"Every leaf is an average of prices it has seen."}]}
]
```

## Summary

- Ask the question that reduces the mixture most, then repeat.
- Entropy and Gini measure the mixture. Gain is the drop.
- Deep trees memorise, so limit them.
- One tree is readable but unstable. Many trees fix that.

## Further reading

- [R2D3: A visual introduction to machine learning](https://r2d3.us/visual-intro-to-machine-learning-part-1/)
- [scikit-learn: Decision trees](https://scikit-learn.org/stable/modules/tree.html)
