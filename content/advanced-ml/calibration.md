## What are we learning?

Whether you can take the chances of a model literally. If it says “70%” a hundred times, does it happen about seventy times? A model that keeps this promise is called [[calibration|calibrated]].

After this lesson you can:

- check the promises of a model with a simple picture,
- measure how far off they are, in one number,
- repair a model that is too sure or too timid, without training it again.

## Why does it matter?

A weather service that says “90% rain” and is right half of the time is useless, even if it always gives higher numbers on wet days than on dry ones. You could not decide whether to cancel the picnic.

It is the same whenever a chance goes into a calculation. Should a bank lend 200,000 at a 6% chance of loss? Should a hospital call back everyone above 3%? If the 6% is really 20%, every sum built on it is wrong.

## The idea in plain words

Two different things can be good about a model that gives chances:

- **The order.** Risky cases get higher numbers than safe ones. That is what [[auc]] measures.
- **The size.** The numbers themselves are true.

A model can have a perfect order and wrong sizes. Double every chance and cap it at 100%: the order is the same, the numbers are nonsense.

To check the size, do what you would do with a weather forecaster. Collect all days on which they said “about 70%” and count how often it rained. Then do the same for “about 10%”, “about 20%”, and so on. If the count matches the promise in each group, you can trust the numbers.

::: analogy A friend who exaggerates
Your friend says “I am a hundred percent sure” and is right four times out of five. You do not stop listening. You learn to translate: “a hundred percent” means about 80. Repairing a model is exactly this translation.
:::

::: check A model says 50% for every single coin toss. Is it calibrated? Is it useful?
It is perfectly calibrated, since half of the tosses are heads. It is also useless, because it never tells one toss from another. You want both: numbers that are true, and numbers that differ from case to case.
:::

## See it happen

Each dot groups predictions of similar size. On the dashed diagonal, every promise is kept.

@lab promises {}

1. Read the status line. How often does a claim of about 95% come true?
2. Set **Confidence** to *too timid*. The curve tips the other way.
3. Choose the repair **Platt**. Watch the average gap fall while the AUC stays the same.

## The mathematics

Sort the predictions into groups, for example 0 to 10%, 10 to 20%, and so on. The [[calibration-error|expected calibration error]] is the average gap between promise and reality, where large groups count more:

$$
\text{ECE} = \sum_{b} \frac{n_b}{n}\,\big|\,\bar p_b - \bar y_b\,\big|
$$

::: symbols
$b$ | b | one group of predictions of similar size
$n_b$ | n b | how many predictions fall into this group, out of $n$ in total
$\bar p_b$ | p bar b | the average promise in the group
$\bar y_b$ | y bar b | how often it really happened in the group
$\|\dots\|$ | absolute value | the size of the gap, without its sign
:::

The [[brier-score|Brier score]] needs no groups. It is the mean squared difference between the chance and what happened, and it rewards both good order and true size:

$$
\text{BS} = \frac1n\sum_{i=1}^{n}(p_i - y_i)^2
$$

::: symbols
$p_i$ | p i | the chance that the model gave in case $i$
$y_i$ | y i | 1 if it happened, 0 if not
:::

**The repair.** [[platt-scaling|Platt scaling]] translates each claim $p$ into a better one with just two numbers, $a$ and $c$:

$$
p_{\text{new}} = \sigma\!\left(a\,\ln\frac{p}{1-p} + c\right)
$$

::: symbols
$\ln\frac{p}{1-p}$ | the log-odds of p | the claim on a scale without borders: 0 for 50%, large for near certainty
$a$ | a | below 1 it calms a model that is too sure, above 1 it encourages a timid one
$c$ | c | shifts everything towards yes or no
$\sigma$ | sigma | the [[sigmoid]] function, which leads back to a number between 0 and 1
:::

The two numbers are learned with logistic regression on **separate cases**. Because the translation never changes the order, the AUC stays exactly the same.

A more flexible repair is *isotonic regression*: a staircase that may only go up. It can fix any shape of curve, but it needs more data, roughly a thousand cases or more.

## A worked example

A model made 20 predictions, and we use two groups.

| Group | Predictions | Average promise | Happened | Reality | Gap |
|---|---|---|---|---|---|
| low | 12 | 0.15 | 3 | 0.25 | 0.10 |
| high | 8 | 0.85 | 5 | 0.625 | 0.225 |

$$
\text{ECE} = \tfrac{12}{20}\times 0.10 + \tfrac{8}{20}\times 0.225 = 0.06 + 0.09 = 0.15
$$

On average the promises are off by 15 percentage points. This model is too sure of itself in both directions: low claims are too low, high claims too high.

## Build it from scratch

We simulate a model that always exaggerates, check it, and repair it.

```python Check the promises, then repair them
import numpy as np

rng = np.random.default_rng(1)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def cases(n):                                    # a model that is far too sure of itself
    z = rng.normal(0, 1.5, n)
    happened = rng.random(n) < sigmoid(z)        # reality follows z
    return sigmoid(2.5 * z), happened            # the claim exaggerates z

def average_gap(p, happened, groups=10):         # the ECE
    group = np.minimum((p * groups).astype(int), groups - 1)
    gap = 0
    for g in range(groups):
        mine = group == g
        if mine.any():
            gap += mine.mean() * abs(p[mine].mean() - happened[mine].mean())
    return gap

p, happened = cases(5000)
sure = p > 0.9
print(f"claims above 90%: average claim {p[sure].mean():.0%}, came true {happened[sure].mean():.0%}")

old, truth = cases(1000)                         # separate cases for the repair
x, a, c = np.log(old / (1 - old)), 1.0, 0.0
for _ in range(3000):                            # logistic regression with one column
    miss = sigmoid(a * x + c) - truth
    a, c = a - 0.1 * np.mean(miss * x), c - 0.1 * np.mean(miss)

better = sigmoid(a * np.log(p / (1 - p)) + c)
print(f"learned translation: a = {a:.2f}, c = {c:.2f}")
for name, q in [("before", p), ("after", better)]:
    print(f"{name:7} average gap {average_gap(q, happened):.3f}   Brier score {np.mean((q - happened)**2):.3f}")
```

```output
claims above 90%: average claim 97%, came true 83%
learned translation: a = 0.45, c = 0.03
before  average gap 0.128   Brier score 0.199
after   average gap 0.031   Brier score 0.180
```

::: lines
def cases … return | We make reality ourselves, so we know the truth: the model multiplies everything by 2.5
def average_gap … group = | Which of the ten groups does each prediction belong to? The `minimum` puts a claim of exactly 100% into the last one
gap = 0 … return gap | Add up the gaps, each weighted by the share of predictions in its group
p, happened = … print(f"claims | Take every claim above 90% and count how many came true
old, truth = | A thousand fresh cases that serve only for the repair
x, a, c = | Claims as log-odds, and the starting point “change nothing”: $a = 1$, $c = 0$
for _ in … a, c = | Gradient descent for two numbers
better = … print | Translate the first 5,000 claims and measure again
:::

The perfect answer would be $a = 1/2.5 = 0.4$, because the model multiplied by 2.5. From a thousand examples alone, the repair came close.

## The same thing with a library

[[naive-bayes|Naive Bayes]] is famous for being too sure, because it counts related evidence twice. Here it predicts which customers will leave.

```python Naive Bayes promises too much
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/churn.csv")
X = pd.get_dummies(df.drop(columns=["left", "cancellation_call"])).astype(float)
X_train, X_new, y_train, y_new = train_test_split(X, df["left"], stratify=df["left"], random_state=0)

plain = GaussianNB().fit(X_train, y_train)
repaired = CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5).fit(X_train, y_train)

for name, model in [("plain", plain), ("repaired", repaired)]:
    p = model.predict_proba(X_new)[:, 1]
    group = pd.cut(p, [0, 0.2, 0.4, 0.6, 0.8, 1], include_lowest=True)
    table = pd.DataFrame({"claim": p, "left": y_new}).groupby(group, observed=True).agg(
        customers=("left", "size"), claimed=("claim", "mean"), really=("left", "mean"))
    print(f"{name}: AUC {roc_auc_score(y_new, p):.3f}, Brier score {brier_score_loss(y_new, p):.3f}")
    print(table.round(2).to_string(), "\n")
```

```output
plain: AUC 0.766, Brier score 0.199
               customers  claimed  really
(-0.001, 0.2]        444     0.02    0.04
(0.2, 0.4]            49     0.31    0.06
(0.4, 0.6]           138     0.52    0.11
(0.6, 0.8]           142     0.68    0.27
(0.8, 1.0]           102     0.90    0.26 

repaired: AUC 0.765, Brier score 0.095
               customers  claimed  really
(-0.001, 0.2]        794     0.10    0.10
(0.2, 0.4]            80     0.23    0.29
(0.4, 0.6]             1     0.51    0.00
```

::: lines
X = pd.get_dummies | The customer table with text columns turned into switches, without the answer and without the leak
plain = | Naive Bayes as it comes
repaired = | The same model with Platt scaling. `cv=5` makes sure that the repair is learned on rows that this copy of the model has not seen
group = … table = | Cut the claims into five groups, then compare the average claim with what really happened
print(f"{name} | AUC for the order, Brier score for order and size together
:::

Look at the first table. When plain naive Bayes says 90%, only about a quarter of those customers leave. After the repair the order is practically the same, but the claims are honest. They are also much smaller, because leaving is rare.

::: note Which models need this?
Logistic regression is usually well calibrated by itself, since its training rewards true chances. Naive Bayes, support vector machines and large neural networks often are not. A model trained with [class weights](#/learn/imbalanced-data) never is, because you told it that rare cases are more common than they are. For neural networks, one number that calms everything down, called temperature scaling, is often enough.
:::

## Common mistakes

::: mistake Repairing on the training data
On its own training rows a model looks far better than it is, so the repair would learn that the exaggerated claims are true. Use separate cases, or `cv=5` as above.
:::

- **Treating a score as a chance.** Some models return a number between 0 and 1 that was never meant to be a chance. Check before you calculate with it.
- **Trusting an ECE from a few hundred cases.** With ten groups and 200 cases, some groups hold five. Their gaps are mostly luck. Use fewer groups and look at the picture.
- **Calibrating once and forgetting.** If the world changes and twice as many people leave, the old promises break. Check again regularly.

## Try it yourself

```exercise
{"id":"brier","level":1,"q":"Three forecasts of rain: 0.9, 0.2 and 0.6. It rained on the first day only. What is the Brier score? Give three decimals.","answer":0.137,"tolerance":0.002,"slips":[{"value":0.41,"say":"That is the sum. Divide by the number of days."},{"value":0.3,"say":"Square each difference before you add them up."}],"hints":["The differences are $-0.1$, $0.2$ and $0.6$.","Squares: 0.01, 0.04 and 0.36."],"solution":["$(0.01 + 0.04 + 0.36)/3 = 0.41/3 = 0.137$."]}
```

```exercise
{"id":"ece","level":2,"q":"100 predictions fall into two groups. 70 of them claim 0.1 on average, and 14 of those came true. 30 claim 0.7, and 15 came true. What is the ECE?","answer":0.13,"tolerance":0.001,"slips":[{"value":0.15,"say":"That is the plain average of the two gaps. Weight each gap by the share of its group."},{"value":0.3,"say":"That is the sum of the gaps. Weight them with 0.7 and 0.3."}],"hints":["Reality: $14/70 = 0.2$ and $15/30 = 0.5$.","The gaps are 0.1 and 0.2."],"solution":["$0.7 \\times 0.1 + 0.3 \\times 0.2 = 0.07 + 0.06 = 0.13$."]}
```

```exercise
{"id":"platt","level":3,"q":"Platt scaling has learned $a = 0.5$ and $c = 0$. The model claims $p = 0.9$, so its log-odds are $\\ln 9 = 2.197$. What is the repaired chance?","answer":0.75,"tolerance":0.003,"slips":[{"value":0.45,"say":"Do not multiply the chance itself by $a$. Multiply the log-odds, then go back with the sigmoid."},{"value":0.9,"say":"That is unchanged. Apply $a = 0.5$ to the log-odds first."}],"hints":["Half of 2.197 is 1.0986.","$\\sigma(1.0986) = 1/(1 + e^{-1.0986})$, and $e^{-1.0986} = 1/3$."],"solution":["$\\sigma(0.5 \\ln 9) = \\sigma(\\ln 3) = \\dfrac{3}{1 + 3} = 0.75$.","A claim of 90% should be read as 75%. And 50% stays 50%, because its log-odds are 0."]}
```

**A larger challenge.** In the library code, replace `method="sigmoid"` by `"isotonic"`. Then train on only 300 rows. Which of the two repairs copes better with little data, and why?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Two models have the same AUC. Model A has a much smaller calibration error. What follows?","options":[
  {"t":"Model A finds more of the risky cases","why":"The order is equally good, so at a matching threshold both find about the same."},
  {"t":"The chances of model A can be used in a calculation, those of B cannot without a repair","ok":true,"why":"Same order, but only A means what it says."},
  {"t":"Model B must be trained again","why":"A translation with two numbers may be all it needs."}]},
 {"id":"q2","q":"Why does Platt scaling leave the AUC unchanged?","options":[
  {"t":"Because it is learned on separate cases","why":"That protects against optimism. It is not the reason."},
  {"t":"Because it only changes predictions near 50%","why":"It changes all of them, most of all the extreme ones."},
  {"t":"Because it never swaps the order of two predictions, and AUC only looks at the order","ok":true,"why":"A curve that always rises keeps the higher claim higher."}]},
 {"id":"q3","q":"You train on data in which rare cases were copied until both classes were equally common. What happens to the chances?","options":[
  {"t":"They are far too high for the rare class","ok":true,"why":"The model has learned a world in which half of all cases are positive. Repair the chances on data with the true mix."},
  {"t":"They become better calibrated, because the classes are balanced","why":"Balanced training data is not the real world."},
  {"t":"Nothing changes","why":"The training data tell the model how common the class is."}]}
]
```

## Summary

- Order and size are two different virtues. AUC sees only the order.
- Group the predictions by size and compare promise with reality. The ECE is the average gap, the Brier score needs no groups.
- Platt scaling translates claims with two numbers and keeps the order. Isotonic regression is more flexible and hungrier for data.
- Always learn the repair on cases the model has not seen.

Honest chances are the key to the next topic: [rare cases, and what a mistake costs](#/learn/imbalanced-data).

## Further reading

- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html), with comparison pictures for many models.
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), Guo and others, 2017. Why large networks are too sure, and temperature scaling.
- [Predicting Good Probabilities with Supervised Learning](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf), Niculescu-Mizil and Caruana, 2005.
