## What are we learning?

How to go from a sample back to the truth behind it, and how to say honestly how unsure you are: maximum likelihood, confidence intervals and hypothesis tests.

After this lesson you can:

- say what a 95% interval promises, and what it does not,
- work out how far you can trust an accuracy measured on 200 examples,
- test whether one model is really better than another.

## Why does it matter?

Model A scores 91% and model B scores 92% on 200 test examples. Is B better? Quite possibly it is luck. Anyone who reads or writes results in machine learning needs a way to tell.

## The idea in plain words

**[[maximum-likelihood|Maximum likelihood]].** You find a coin and toss it ten times: seven heads. Which kind of coin makes *that result* most probable? One that lands heads 70% of the time. So 0.7 is your estimate. Choose the setting under which the data you saw is least surprising.

**[[confidence-interval|Confidence interval]].** Seven out of ten could easily come from a fair coin. So give a range instead of one number.

**[[hypothesis-test|Hypothesis test]].** Suppose nothing is going on. How often would luck alone look at least this impressive?

::: analogy Throwing hoops
The truth is a peg that does not move. Each survey throws a hoop. A 95% method lands around the peg 95 times in 100. Once your hoop is on the ground it either holds the peg or it does not, and you cannot see which.
:::

## See it happen

A hundred surveys of the same population, each with its own interval. Orange ones missed.

@lab intervals

1. Go from 10 to 100 people. The intervals become about three times narrower, not ten.
2. Run it again and again. The share settles near 95%.
3. Choose 3 people and always use 1.96. Now far fewer than 95% succeed, because three values say little about the spread.

## The mathematics

**Likelihood.** For independent data the probabilities multiply. Products of many small numbers vanish on a computer, so we take logarithms and minimise the negative:

$$
\hat\theta = \arg\min_\theta\ -\sum_{i=1}^{n}\ln p(x_i;\theta)
$$

::: symbols
$\theta$ | theta | the setting we want to know, such as how often a coin lands heads
$\hat\theta$ | theta hat | our estimate of it
$p(x_i;\theta)$ | p of x i, with setting theta | how probable the value number $i$ would be if this were the setting
$\ln$ | the natural logarithm of | turns a long product into a sum, and tiny numbers into handy ones
$\arg\min_\theta$ | arg min over theta | the setting that makes the following as small as possible
:::

This is where the familiar losses come from:

::: check A coin lands heads three times in three tosses. What is the maximum likelihood estimate, and do you believe it?
The estimate is 1: a coin that always lands heads makes this result certain. You should not believe it. The method takes the data at its word, and three tosses are not much of a word. This is why an estimate needs an interval beside it.
:::

- Errors with a bell curve: minus log-likelihood is the **squared error** plus a constant.
- Yes or no with probability $\hat p$: it is exactly the **[[log-loss|log loss]]**.

**[[standard-error|Standard error]]**: how much an average varies from sample to sample, $\text{SE} = s/\sqrt n$. For large samples a 95% interval for the mean is

$$
\bar x \pm 1.96\,\frac{s}{\sqrt n}
$$

::: symbols
$\bar x$ | x bar | the mean of your sample
$\pm$ | plus or minus | go this far to both sides
$1.96$ | one point nine six | so many standard errors to each side cover 95% of a bell curve
$s$ | s | the standard deviation of the values in your sample
$n$ | n | how many values you have
:::

For small samples 1.96 is replaced by a larger number from Student’s $t$ distribution: 2.26 for ten values, 4.30 for three.

**Hypothesis test.** State the dull explanation, called the null hypothesis: “both models are equally good”. The **[[p-value]]** is the probability of a difference at least as large as yours *if the null hypothesis were true*. It is **not** the probability that the null hypothesis is true.

## A worked example

A model gets 184 of 200 test examples right: $\hat p = 0.92$.

$$
\text{SE} = \sqrt{\frac{0.92\times0.08}{200}} \approx 0.0192,\qquad 0.92 \pm 1.96\times0.0192 \approx [0.882,\ 0.958]
$$

::: symbols
$\text{SE}$ | the standard error | how much this accuracy would vary from one set of 200 examples to the next
$0.92\times0.08$ | p times one minus p | for a yes-or-no result, the variance is the share of yes times the share of no
$200$ | n | the number of test examples
:::

So the true accuracy is plausibly anywhere from 88% to 96%. A rival with 91% on another 200 examples is not shown to be worse. To shrink the interval to ±1 point you would need about $0.92\cdot0.08\cdot(1.96/0.01)^2 \approx 2{,}830$ examples.

## Build it from scratch

```python Likelihood of a coin, then the bootstrap
import math
import random

heads, tosses = 7, 10
def nll(p):
    return -(heads * math.log(p) + (tosses - heads) * math.log(1 - p))

grid = [i / 100 for i in range(1, 100)]
best = min(grid, key=nll)
print("most likely p:", best)
print("a fair coin is", round(math.exp(nll(0.5) - nll(best)), 2), "times less likely")

# Bootstrap: resample your own data to see how much an estimate wobbles
random.seed(0)
correct = [1] * 184 + [0] * 16
scores = sorted(sum(random.choices(correct, k=200)) / 200 for _ in range(5000))
print("95% interval:", scores[125], "to", scores[4874])
```

```output
most likely p: 0.7
a fair coin is 2.28 times less likely
95% interval: 0.885 to 0.955
```

::: lines
def nll(p): … return -(heads | Minus the log-likelihood of the ten tosses. The less surprising the tosses would be for this `p`, the smaller it is
grid = … best = | Try 0.01, 0.02, up to 0.99, and keep the best
print("most likely p:" … print("a fair coin | `exp` undoes the logarithm, so that we can compare probabilities
correct = | The 200 test examples: 184 right and 16 wrong
scores = sorted | 5,000 times: draw 200 of them with repetition, and note the accuracy. Then sort the results
print("95% interval:" | Cut off the lowest and the highest 2.5%
:::

The [[bootstrap]] draws new samples from your own sample, with repetition, and watches the estimate move. It needs no formula and works for medians, F1 scores and anything else you can compute. It agrees with the calculation above.

## The same thing with a library

```python Is model B really better?
import numpy as np
from scipy import stats

rng = np.random.default_rng(3)
n = 200
a = rng.random(n) < 0.90             # which test examples model A gets right
b = np.where(rng.random(n) < 0.7, a, rng.random(n) < 0.92)
print("accuracy", a.mean(), b.mean())

only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
print("only A right:", only_a, " only B right:", only_b)
print("p-value", round(stats.binomtest(only_b, only_a + only_b, 0.5).pvalue, 3))

x = np.array([5.1, 4.9, 5.6, 5.0, 5.3])
low, high = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
print(f"mean {x.mean():.2f}, 95% interval {low:.2f} to {high:.2f}")
```

```output
accuracy 0.925 0.94
only A right: 1  only B right: 4
p-value 0.375
mean 5.18, 95% interval 4.84 to 5.52
```

::: lines
a = … b = | One true or false for each test example: did the model get it right? B often agrees with A, as real models do
print("accuracy" | The mean of true and false is the share of true
only_a, only_b = | The examples that only one of the two gets right
print("p-value" | If both were equally good, each disagreement would be a coin toss. How often would five tosses split at least as unevenly as 1 to 4?
x = … low, high = | An interval for a mean from only five values. `sem` is the standard error
print(f"mean | The interval is wide, because five values say little
:::

Both models saw the same examples, so compare them example by example. Cases where both are right, or both wrong, say nothing about which is better. If the models were equal, the disagreements would split like fair coin tosses. This is an exact form of McNemar’s test.

## Common mistakes

::: mistake Reading p = 0.03 as “97% sure it works”
It says: if there were no effect, a result this extreme would appear 3% of the time. How likely the effect is also depends on how plausible it was before. That is [Bayes](#/learn/probability-and-bayes) again.
:::

- **Trying twenty ideas and reporting the one with p < 0.05.** With twenty useless ideas you expect one such result by luck.
- **Confusing significant with important.** With ten million users, a difference nobody would notice is “significant”.
- **Taking “not significant” as proof of no difference.** You may simply have had too little data.

## Try it yourself

```exercise
{"id":"mle","level":1,"q":"Five waiting times are 2, 4, 1, 6 and 7 minutes. For an exponential distribution, the maximum likelihood estimate of the rate is $1/\\bar x$. What is it?","answer":0.25,"tolerance":0.001,"slips":[{"value":4,"say":"That is the mean waiting time. The rate is one over it."}],"hints":["First find the mean.","20 / 5 = 4 minutes."],"solution":["$\\bar x = 4$, so $\\hat\\lambda = 1/4 = 0.25$ events per minute."]}
```

```exercise
{"id":"width","level":2,"q":"A survey of 100 people gives an interval 8 units wide. About how many people do you need for one 2 units wide?","answer":1600,"tolerance":1,"slips":[{"value":400,"say":"The width shrinks with the square root. Four times narrower needs more than four times the people."}],"hints":["The width goes like $1/\\sqrt n$.","Four times narrower means 4² times the data."],"solution":["$100\\times4^2 = 1600$. Precision is expensive."]}
```

```exercise
{"id":"twenty","level":3,"q":"You test 20 useless ideas, each at the 5% level. What is the probability, in percent, that at least one of them looks “significant”?","answer":64.15,"tolerance":0.3,"slips":[{"value":100,"say":"Adding up 20 times 5% would make it certain, and it is not. Work out the chance that none of them does."},{"value":5,"say":"That is the chance for a single idea."},{"value":35.85,"say":"That is the chance that none looks significant. We want the opposite."}],"hints":["The chance that one useless idea does *not* look significant is 0.95.","The chance that none of the 20 does is $0.95^{20}$."],"solution":["None of them: $0.95^{20} \\approx 0.3585$.","At least one: $1 - 0.3585 = 0.6415$, about 64.15%. Whoever tries twenty things and reports only the winner will usually have something to report."]}
```

**A larger challenge.** In the notebook, use the bootstrap to find a 95% interval for the *median* body mass of each penguin species. Do the intervals of Adelie and Chinstrap overlap? What may you conclude from that, and what not?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does a 95% confidence level describe?","options":[
  {"t":"95% of the data lie in the interval","why":"The interval is about the mean, and is usually much narrower than the spread of the data."},
  {"t":"How often the method captures the truth, over many repetitions","ok":true,"why":"It is a property of the procedure, like a success rate."},
  {"t":"A 95% chance that this experiment was done correctly","why":"It says nothing about bias or mistakes in the experiment."}]},
 {"id":"q2","q":"Minimising squared error is maximum likelihood when the errors are","options":[
  {"t":"normally distributed with the same spread","ok":true,"why":"The exponent of the bell curve is a squared distance."},
  {"t":"all positive","why":"The sign disappears in the square anyway."},
  {"t":"uniform","why":"Then all fits within the range would be equally likely."}]},
 {"id":"q3","q":"You test 40 random features against a target with a threshold of 0.05. None of them matters. How many look significant, on average?","options":[
  {"t":"0","why":"That would need a perfect test."},
  {"t":"20","why":"That would be a threshold of 0.5."},
  {"t":"2","ok":true,"why":"5% of 40. Correct for the number of tests, or confirm on new data."}]}
]
```

## Summary

- Maximum likelihood picks the setting that makes the data least surprising. Squared error and log loss both follow from it.
- Uncertainty shrinks like $1/\sqrt n$.
- 95% confidence is a success rate of the method.
- A p-value assumes there is no effect. It is not the chance that there is none.

## Further reading

- [The ASA statement on p-values](https://www.tandfonline.com/doi/full/10.1080/00031305.2016.1154108), short, and written because so many people got it wrong.
- [Computer Age Statistical Inference](https://hastie.su.domains/CASI/), Efron and Hastie, free as a PDF.
- [SciPy statistics](https://docs.scipy.org/doc/scipy/tutorial/stats.html).
