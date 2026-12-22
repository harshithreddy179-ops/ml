## What are we learning?

How to turn a weighted sum into a probability, and a probability into a decision. This is **logistic regression**. Despite its name, it is a classifier.

## Why does it matter?

It is the first model to try on almost any yes-or-no question, and often it is hard to beat. It also is exactly one [[neuron]]. Everything in deep learning is built by stacking it.

## The idea in plain words

Give each feature a weight and add up the evidence. A positive total speaks for “yes”, a negative one for “no”. But a total such as 3.7 is not a probability. So squeeze it: very negative becomes nearly 0, zero becomes exactly one half, very positive becomes nearly 1.

The function that squeezes is the **[[sigmoid]]**, an S-shaped curve.

::: analogy A jury that adds up evidence
Each witness adds or removes some points. Near zero, the jury is undecided and one more witness changes a lot. At plus ten, another witness changes almost nothing.
:::

Where the total is exactly zero, the model is undecided. Those places form a straight line, the **[[decision-boundary|decision boundary]]**.

## See it happen

Drag the line until few digits are ringed. Then let the machine try.

@lab boundary {"compact":true}

1. The colour is the probability. It is pale near the line and strong far away.
2. Change **How quickly it gets sure**. The line stays where it is, but the colours sharpen. That is the *length* of the weight vector.
3. Choose the crescents. No straight line can do it.

## The mathematics

$$
z = w^\top x+b,\qquad \hat p = \sigma(z)=\frac{1}{1+e^{-z}}
$$

Solve for $z$ and you find what the weights are measured in:

$$
z = \ln\frac{\hat p}{1-\hat p}
$$

This is the **log-odds**. Adding 1 to a feature adds $w$ to the log-odds, which multiplies the odds by $e^{w}$.

**The loss.** [Maximum likelihood](#/learn/estimation) says: make the observed labels as probable as possible. For one row, that gives the **[[log-loss|log loss]]**:

$$
L=-\big[y\ln\hat p+(1-y)\ln(1-\hat p)\big]
$$

Say 0.99 when the answer is “no” and you pay 4.6. Say 0.6 and you pay only 0.92. Confident mistakes are expensive.

**The gradient** turns out to be beautifully simple:

$$
\frac{\partial L}{\partial w}=(\hat p-y)\,x
$$

Error times input: the same as in linear regression. It works out this way because $\sigma'=\sigma(1-\sigma)$ cancels the fractions that the logarithm produces. The loss is convex, so there is only one valley.

## A worked example

Will a student pass? $z = -4 + 1.5\cdot\text{hours}$.

- 2 hours: $z=-1$, $\hat p = 1/(1+e^{1}) = 0.27$.
- 3 hours: $z=0.5$, $\hat p = 0.62$.
- The boundary: $z=0$ at $4/1.5 = 2.67$ hours.

One more hour multiplies the *odds* by $e^{1.5}=4.5$. Check it: the odds go from $0.27/0.73 = 0.37$ to $0.62/0.38=1.65$. The ratio is 4.5.

## Build it from scratch

```python Gradient descent on the log loss
import numpy as np

rng = np.random.default_rng(0)
hours = rng.uniform(0, 6, 100)
passed = (rng.random(100) < 1 / (1 + np.exp(4 - 1.5 * hours))).astype(float)

w, b = 0.0, 0.0
for step in range(5001):
    p = 1 / (1 + np.exp(-(w * hours + b)))
    if step in (0, 10, 100, 1000, 5000):
        loss = -np.mean(passed * np.log(p) + (1 - passed) * np.log(1 - p))
        print(f"step {step:4}  loss {loss:.4f}  w {w:5.2f}  b {b:5.2f}")
    w -= 0.2 * np.mean((p - passed) * hours)
    b -= 0.2 * np.mean(p - passed)

print("accuracy", np.mean((p > 0.5) == passed))
print("undecided at", round(-b / w, 2), "hours")
```

```output
step    0  loss 0.6931  w  0.00  b  0.00
step   10  loss 0.5317  w  0.35  b -0.15
step  100  loss 0.4284  w  0.70  b -1.44
step 1000  loss 0.3925  w  1.15  b -3.01
step 5000  loss 0.3925  w  1.16  b -3.04
accuracy 0.83
undecided at 2.63 hours
```

The first loss is 0.6931, which is $\ln 2$: the price of knowing nothing. The weights end up in the neighbourhood of the 1.5 and −4 that produced the data, not on them. A hundred students are a small sample. The point where the model is undecided, 2.63 hours, is very close to the true 2.67.

## The same thing with a library

```python Weights you can read
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/titanic.csv")
X = pd.DataFrame({"female": (df["sex"] == "female") * 1.0, "third class": (df["pclass"] == 3) * 1.0, "child under 10": (df["age"] < 10) * 1.0})
y = df["survived"]
A, B, a, b = train_test_split(X, y, stratify=y, random_state=0)
model = LogisticRegression().fit(A, a)
for name, w in zip(X.columns, model.coef_[0]):
    print(f"{name:15} weight {w:5.2f}   odds multiplied by {np.exp(w):.2f}")
print("test accuracy", round(model.score(B, b), 3))
print(model.predict_proba(pd.DataFrame([[1, 0, 0], [0, 1, 0]], columns=X.columns))[:, 1].round(2))
```

```output
female          weight  2.53   odds multiplied by 12.58
third class     weight -1.58   odds multiplied by 0.21
child under 10  weight  1.06   odds multiplied by 2.89
test accuracy 0.78
[0.86 0.09]
```

The last line gives a woman outside third class and a man in third class. The model reports what happened in 1912. It does not say why, or what ought to happen.

## Common mistakes

::: mistake Perfectly separable data
If a line splits the classes without a single error, the model can always lower the loss by becoming surer. The weights grow without end. A little [[regularization]] stops this, and scikit-learn applies some by default.
:::

- **Using squared error instead.** With a sigmoid it is no longer convex, and confident mistakes produce almost no slope.
- **Treating 0.5 as a law.** The threshold is your decision, and depends on what mistakes cost. See [thresholds](#/learn/roc-and-thresholds).
- **Reading a weight as a change in probability.** It is a change in log-odds.

## Try it yourself

```exercise
{"id":"sig","q":"The weighted sum is $z = 0$. What probability does the model give?","answer":0.5,"tolerance":0.001,"slips":[{"value":0,"say":"Zero evidence means undecided, not impossible."},{"value":1,"say":"$e^0 = 1$, but the formula is $1/(1+1)$."}],"hints":["Any number to the power 0 is 1, so $e^{0} = 1$."],"solution":["$1/(1+e^{0}) = 1/(1+1) = 0.5$. No evidence either way, so the model is undecided."]}
```

```exercise
{"id":"grad","q":"The model says $\\hat p = 0.9$, the truth is $y = 0$, and the feature is $x = 2$. What is the gradient of the loss for the weight?","answer":1.8,"tolerance":0.001,"slips":[{"value":-1.8,"say":"It is prediction minus truth."},{"value":0.9,"say":"Multiply by the input."}],"hints":["(0.9 − 0) × 2"],"solution":["1.8. Positive, so gradient descent lowers the weight."]}
```

## Check your understanding

```quiz
[
 {"id":"q1","q":"A weight is 0.7, and $e^{0.7}\\approx2$. What does one more unit of that feature do?","options":[
  {"t":"It doubles the probability","why":"A probability of 0.8 cannot double."},
  {"t":"It doubles the odds","ok":true,"why":"0.8 means odds of 4 to 1. They become 8 to 1, which is 0.89."},
  {"t":"It adds 0.7 to the probability","why":"It adds 0.7 to the log-odds."}]},
 {"id":"q2","q":"All weights and the constant are multiplied by 10. What happens to the decisions at threshold 0.5?","options":[
  {"t":"They all stay the same, only the confidence changes","ok":true,"why":"z changes size but not sign."},
  {"t":"More points are classified as “yes”","why":"The boundary z = 0 has not moved."},
  {"t":"The boundary moves ten times as far out","why":"Multiplying the equation z = 0 by 10 does not change its solutions."}]},
 {"id":"q3","q":"Which prediction costs the most log loss?","options":[
  {"t":"0.5 when the truth is yes","why":"This costs 0.69."},
  {"t":"0.1 when the truth is no","why":"This costs 0.11."},
  {"t":"0.02 when the truth is yes","ok":true,"why":"This costs 3.9. It was sure, and wrong."}]}
]
```

## Summary

- Weighted sum, then sigmoid: evidence becomes probability.
- The boundary is where the sum is zero, and it is straight.
- Log loss punishes confident mistakes. Its gradient is error times input.
- Weights speak in log-odds.

## Further reading

- [Stanford CS229 notes](https://cs229.stanford.edu/main_notes.pdf), part II.
- [scikit-learn: Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
