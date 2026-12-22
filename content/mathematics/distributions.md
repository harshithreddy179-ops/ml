## What are we learning?

How to describe a quantity that varies: its shape, its centre, its spread, and how it moves together with another. And why the bell curve turns up everywhere.

## Why does it matter?

Every dataset is a sample from something larger. Choosing a loss function is choosing a distribution for the errors, though few people say so. Squared error, for example, assumes that errors follow a bell curve.

## The idea in plain words

A [[distribution]] lists the possible values and how likely each one is. Think of a pile of sand spread along a line, with one kilogram in total. More sand means more likely.

- The **[[expectation|mean]]** is the point where the line would balance.
- The **[[variance]]** says how far the sand lies from there.

::: analogy Two bus lines
Both arrive every 10 minutes on average. One comes every 9 to 11 minutes. The other comes twice in a row, then not for half an hour. The mean is the same. The variance is what makes you late.
:::

## See it happen

Turn the dials, then press **Draw 1,000**. Bars are what you drew, the line is what the formula promises.

@lab distributions {"kind":"normal"}

1. Draw only 10 values. Could you have guessed the shape?
2. Choose **Exponential**: most waits are short, a few very long. The mean is not the most common value.
3. Now switch to **Averages of 30**. The skew is gone.

That last effect is the [[central-limit-theorem|central limit theorem]]. Averages of many independent values form a bell shape, whatever the original looked like, provided its variance is finite.

## The mathematics

**Expectation**: every value weighted by its probability.

$$
\mathbb{E}[X] = \sum_x x\,P(x)\qquad\text{or}\qquad \int x\,p(x)\,dx
$$

It is linear: $\mathbb{E}[aX + b] = a\,\mathbb{E}[X] + b$, and $\mathbb{E}[X+Y] = \mathbb{E}[X]+\mathbb{E}[Y]$ even when $X$ and $Y$ are dependent.

**Variance**: the average squared distance from the mean.

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X-\mu)^2\big] = \mathbb{E}[X^2]-\mu^2
$$

Its square root $\sigma$ is the [[standard-deviation|standard deviation]], in the original units.

**The normal, or Gaussian:**

$$
p(x) = \frac{1}{\sigma\sqrt{2\pi}}\;e^{-\frac12\left(\frac{x-\mu}{\sigma}\right)^2}
$$

About 68% lies within $1\sigma$ of the mean, 95% within $2\sigma$, 99.7% within $3\sigma$. For a continuous quantity, $p(x)$ is a **density**. It can exceed 1. Only areas under it are probabilities.

**[[covariance|Covariance]] and [[correlation]].** Do two quantities rise together?

$$
\operatorname{Cov}(X,Y) = \mathbb{E}\big[(X-\mu_X)(Y-\mu_Y)\big],\qquad \rho = \frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}
$$

$\rho$ lies between −1 and 1. It measures only *straight-line* agreement. For $y = x^2$ on a symmetric range it is 0, although $y$ is completely determined by $x$.

## A worked example

A game costs 10. A fair die is rolled, and a six pays 50.

$$
\mathbb{E}[\text{payout}] = \tfrac16\cdot50 + \tfrac56\cdot0 \approx 8.33
$$

You lose 1.67 per game on average. Variance of the payout: $\mathbb{E}[X^2] - \mu^2 = \tfrac{2500}{6} - 69.4 \approx 347.2$, so $\sigma\approx18.6$. The spread is far larger than the average loss, which is why a few games do not reveal that you are losing.

After 100 games the *average* result has a spread of only $18.6/\sqrt{100} = 1.86$, and after 10,000 it is 0.19. Then the house wins with near certainty.

## Build it from scratch

```python Mean, variance, covariance and correlation
import math

def mean(v):
    return sum(v) / len(v)

def cov(a, b):
    ma, mb = mean(a), mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / len(a)

def corr(a, b):
    return cov(a, b) / math.sqrt(cov(a, a) * cov(b, b))

hours = [1, 2, 3, 4, 5]
score = [52, 55, 66, 70, 82]
print(mean(score), cov(score, score))
print(cov(hours, score), round(corr(hours, score), 3))

x = [-2, -1, 0, 1, 2]
print("y = x squared:", corr(x, [v * v for v in x]))
```

```output
65.0 116.8
15.0 0.981
y = x squared: 0.0
```

The variance is the covariance of a thing with itself.

## The same thing with a library

```python Averages become normal
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
waits = rng.exponential(scale=2.0, size=(100_000, 30))

print("single waits: mean", waits.mean().round(2), "sd", waits.std().round(2), "skew", stats.skew(waits[:, 0]).round(2))
means = waits.mean(axis=1)
print("means of 30:  mean", means.mean().round(2), "sd", means.std().round(3), "skew", stats.skew(means).round(2))
print("predicted sd ", round(2 / np.sqrt(30), 3))

inside = stats.norm.cdf([1, 2, 3]) - stats.norm.cdf([-1, -2, -3])
print(inside.round(4))
print(np.cov([1, 2, 3, 4, 5], [52, 55, 66, 70, 82]).round(2))
```

```output
single waits: mean 2.0 sd 2.0 skew 2.0
means of 30:  mean 2.0 sd 0.364 skew 0.36
predicted sd  0.365
[0.6827 0.9545 0.9973]
[[  2.5   18.75]
 [ 18.75 146.  ]]
```

`np.cov` divides by $n-1$, so it prints 18.75 where our function gave 15. Using $n-1$ corrects for having estimated the mean from the same data. For large $n$ it hardly matters.

## Common mistakes

::: mistake Assuming everything is a bell curve
Incomes, city sizes and file sizes have long tails. There, one value can outweigh thousands, and the mean describes nobody. Plot first, and consider the median.
:::

- **Reading correlation as cause.** Ice cream sales and drownings rise together because of summer.
- **Forgetting `ddof`.** NumPy’s `std` divides by $n$, pandas’ `std` by $n-1$. Same data, different answers.
- **Thinking zero correlation means unrelated.** Look at the scatter plot.

## Try it yourself

```exercise
{"id":"sem","q":"Single values have a standard deviation of 12. What is the standard deviation of averages of 36 independent values?","answer":2,"tolerance":0.001,"slips":[{"value":0.333,"say":"Divide by the square root of 36, not by 36."},{"value":12,"say":"Averages vary less than single values."}],"hints":["The spread shrinks by the square root of the sample size.","12 / 6"],"solution":["$12/\\sqrt{36} = 2$."]}
```

```exercise
{"id":"z","q":"Heights have mean 165 cm and standard deviation 8 cm. How many standard deviations above the mean is 181 cm?","answer":2,"tolerance":0.001,"slips":[{"value":16,"say":"That is the difference in centimetres."}],"hints":["Subtract the mean, then divide by σ."],"solution":["$(181-165)/8 = 2$. If heights are normal, only about 2.3% of people are taller. This number is called a z-score, and it is the same calculation as feature scaling."]}
```

## Check your understanding

```quiz
[
 {"id":"q1","q":"A density has $p(0) = 3$. Is that possible?","options":[
  {"t":"No, probabilities cannot exceed 1","why":"A density is not a probability. Areas are."},
  {"t":"Yes, if the region is narrow enough","ok":true,"why":"A uniform density on an interval of length 1/3 is 3 everywhere in it, and its area is 1."},
  {"t":"Only for discrete variables","why":"Those have probabilities, which never exceed 1."}]},
 {"id":"q2","q":"What does the central limit theorem say about a very skewed quantity?","options":[
  {"t":"With enough data its histogram becomes a bell","why":"The histogram of single values keeps its skewed shape for ever."},
  {"t":"It cannot be averaged","why":"It can, if the variance is finite."},
  {"t":"Averages of large samples are approximately normal","ok":true,"why":"The averages become normal. The values do not."}]},
 {"id":"q3","q":"The correlation is 0. What can you conclude?","options":[
  {"t":"There is no straight-line trend","ok":true,"why":"A curved relationship may still be present."},
  {"t":"The variables are independent","why":"Independence implies zero correlation, not the reverse."},
  {"t":"The data are wrong","why":"Zero is a perfectly ordinary value."}]}
]
```

## Summary

- Mean is the balance point, variance the average squared distance from it.
- Averages of $n$ values spread $\sqrt n$ times less, and look normal.
- Correlation measures straight-line agreement only, and never cause.
- Plot the data before you summarise it.

## Further reading

- [3Blue1Brown: But what is the central limit theorem?](https://www.3blue1brown.com/lessons/clt)
- [Blitzstein and Hwang: Introduction to Probability](https://projects.iq.harvard.edu/stat110/home), the Harvard course, with free lectures.
