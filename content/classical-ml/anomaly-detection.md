## What are we learning?

How to find what does not fit: the strange payment, the failing pump, the typing error. This is **[[anomaly-detection|anomaly detection]]**, and it usually has to work without examples of what you are looking for.

After this lesson you can:

- find an extreme value that hides itself in the mean,
- find rows whose values are odd only in combination,
- judge a detector by the rows that somebody has time to check.

## Why does it matter?

The rows that matter most are often the rarest. There may be three known cases of a fault in a million readings, far too few to train a classifier, and the next fault may be of a new kind. But you have plenty of examples of *normal*. So learn normal, and report what is far from it.

## The idea in plain words

Four ways to be strange, each with its own method:

- **Far from the average.** Count standard deviations.
- **In an improbable place.** Fit a density, and flag low values.
- **Less crowded than its neighbours.** Compare local densities.
- **Easy to isolate.** Cut the space at random. A lonely point is alone after a few cuts, and one in a crowd needs many.

::: analogy Hiding in a photograph
Ask someone to describe one person in a crowd so that you can find them. “The one in the clown costume” is enough for some. For others you need ten sentences. The fewer questions it takes to single someone out, the more unusual they are.
:::

## See it happen

DBSCAN marks what belongs to no crowd. Here those are the small plus signs.

@lab density {"data":"uneven","eps":0.8}

1. There are strays between the groups. Find the reach that marks them, and little else.
2. No single reach is perfect, because the groups differ in density. A point can be normal for one group and strange for another.

## The mathematics

**One feature.** The [[z-score]] counts standard deviations: $z=(x-\mu)/\sigma$. But extreme values inflate $\sigma$ and so hide themselves. A sturdier version uses the median, and the median of the distances from it (MAD):

$$
z^*=\frac{x-\text{median}}{1.4826\cdot\text{MAD}}
$$

::: symbols
$\text{median}$ | the median | the value in the middle of the sorted list
$\text{MAD}$ | the median absolute deviation | sort the distances from the median, and take the one in the middle
$1.4826$ | a fixed factor | makes the MAD comparable with a standard deviation when the data is bell-shaped
:::

The constant makes it agree with the ordinary $z$ for bell-shaped data.

**Several features together.** 190 cm is not strange, and 50 kg is not strange, but the combination is. The **[[mahalanobis-distance|Mahalanobis distance]]** measures distance after removing the correlations:

$$
d(x)=\sqrt{(x-\mu)^\top\Sigma^{-1}(x-\mu)}
$$

::: symbols
$x-\mu$ | x minus mu | how far the row is from the mean, feature by feature
$\Sigma^{-1}$ | sigma inverse | the inverse of the covariance matrix. It takes out the units and the correlations
$d(x)$ | d of x | the distance, measured in “how unusual is this direction”
:::

**Isolation forest.** Build random trees: pick a random feature and a random cut, and repeat until each point is alone. If $h(x)$ is the average depth at which $x$ is isolated, and $c(n)$ the depth expected for $n$ ordinary points, the score is

$$
s(x)=2^{-h(x)/c(n)}
$$

::: symbols
$h(x)$ | h of x | how many cuts it takes on average until the row is alone
$c(n)$ | c of n | how many cuts an ordinary row among $n$ would need
$s(x)$ | s of x | the score. Few cuts give a value near 1
:::

Near 1 means very easy to isolate. Around 0.5 or lower means ordinary.

## A worked example

Seven readings: 10, 11, 9, 10, 12, 10, 40.

- The mean is 14.6, the standard deviation 10.4. So $z(40)=2.4$. With the usual limit of 3, **40 is not reported.** It has hidden itself.
- The median is 10. The distances from it are 0, 1, 1, 0, 2, 0 and 30, with median 1. So $z^*(40)=30/1.48=20$.

Same data, one calculation blind and the other not.

::: check In one of 1,000 rows somebody typed 1,000,000 instead of 100. What happens to the mean, and what to the median?
The mean jumps up by about 1,000. The median does not move at all, or only to the value next to it. Everything that is built on the median goes on working until nearly half of the data is broken.
:::

## Build it from scratch

```python A sturdy z-score, and a tiny isolation forest
import numpy as np

x = np.array([10, 11, 9, 10, 12, 10, 40.0])
mad = np.median(np.abs(x - np.median(x)))
print("z  ", ((x - x.mean()) / x.std()).round(1))
print("z* ", ((x - np.median(x)) / (1.4826 * mad)).round(1))

rng = np.random.default_rng(0)
def cuts_until_alone(X, i):
    rows, depth = np.arange(len(X)), 0
    while len(rows) > 1 and depth < 30:
        j = rng.integers(X.shape[1])
        cut = rng.uniform(X[rows, j].min(), X[rows, j].max())
        rows = rows[(X[rows, j] < cut) == (X[i, j] < cut)]
        depth += 1
    return depth

height = rng.normal(170, 8, 200)
weight = 0.9 * (height - 100) + rng.normal(0, 4, 200)
X = np.column_stack([height, weight])
X[0] = [188, 52]                                       # each value possible, the pair is not
for i in [0, 1, 2]:
    print(X[i].round(0), "average cuts:", np.mean([cuts_until_alone(X, i) for _ in range(300)]).round(1))
```

```output
z   [-0.4 -0.3 -0.5 -0.4 -0.2 -0.4  2.4]
z*  [ 0.   0.7 -0.7  0.   1.3  0.  20.2]
[188.  52.] average cuts: 4.4
[169.  60.] average cuts: 13.0
[175.  61.] average cuts: 11.4
```

::: lines
x = … mad = | The seven readings and their MAD
print("z  " … print("z* " | The reading 40 gets 2.4 from one formula and 20.2 from the other
def cuts_until_alone … return depth | Cut at random, keep only the rows on the same side as row `i`, and count the cuts until it is alone
height = … X[0] = | 200 invented people. Taller ones are heavier. The first is 188 cm tall and weighs 52 kg
for i in … print(X[i] | The average over 300 random attempts for three people
:::

## The same thing with a library

```python Finding planted errors in flats
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/houses.csv").dropna()   # simulated flats
wrong = df["size_sqft"] < 60 * df["bedrooms"] + 90       # sizes typed in square metres by mistake
X = StandardScaler().fit_transform(np.column_stack([df["size_sqft"] / df["bedrooms"], df["price_lakh"] / df["size_sqft"], df["metro_km"], df["age_years"]]))
print("planted errors:", int(wrong.sum()), "among", len(df))

forest = -IsolationForest(n_estimators=300, random_state=0).fit(X).score_samples(X)
local = -LocalOutlierFactor(20).fit(X).negative_outlier_factor_
print("planted errors among the 10 strangest rows")
for name, score in [("isolation forest", forest), ("local outlier factor", local)]:
    top = np.argsort(-score)[:10]
    print(name, int(wrong.to_numpy()[top].sum()))
```

```output
planted errors: 6 among 798
planted errors among the 10 strangest rows
isolation forest 6
local outlier factor 6
```

::: lines
df = … wrong = | We know the answer here, because the flats are simulated and the errors were planted
X = StandardScaler() | Size per bedroom, price per square foot, distance to the metro and age, all scaled
forest = … local = | Two scores for each row, turned round so that a large number means strange
for name, score in … print(name | Sort by the score, and look at the ten strangest rows
:::

Notice the features: size *per bedroom* and price *per square foot*. A size of 110 is only a small number, but 37 per bedroom is impossible. Choosing how to look is half the work.

## Common mistakes

::: mistake Reporting accuracy
If 0.1% of rows are strange, a silent detector is 99.9% accurate. Ask instead: of the 50 rows we have time to check, how many were real? That is precision at 50.
:::

- **Training on data that contains the anomalies.** A few are harmless, many become the new normal.
- **Confusing rare with wrong.** A palace is a rare flat, not a mistake. Somebody has to look.
- **A fixed limit for ever.** What is normal changes with the season and the customer.

## Try it yourself

```exercise
{"id":"p50","level":1,"q":"You check the 50 rows with the highest scores and find 12 real cases. What is the precision at 50, in percent?","answer":24,"tolerance":0.01,"slips":[{"value":12,"say":"Give it as a share of the 50."}],"hints":["12 / 50"],"solution":["24%"]}
```

```exercise
{"id":"z","level":2,"q":"The median is 50 and the MAD is 4. How large is the sturdy z-score of 80? Give one decimal.","answer":5.1,"tolerance":0.06,"slips":[{"value":7.5,"say":"Multiply the MAD by 1.4826 first."}],"hints":["30 / (1.4826 × 4)"],"solution":["30 / 5.93 = 5.1"]}
```

```exercise
{"id":"lift","level":3,"q":"Among 10,000 rows there are 20 real anomalies. The 50 rows with the highest scores contain 12 of them. How many times as many is that as you would expect among 50 rows picked at random?","answer":120,"tolerance":0.5,"slips":[{"value":0.1,"say":"That is how many you would expect at random. Compare 12 with it."},{"value":24,"say":"That is the precision in percent. Compare it with the share of anomalies in the whole table, 0.2%."}],"hints":["The share of anomalies in the table is 20 / 10,000 = 0.2%.","Among 50 random rows you would expect 50 × 0.002 = 0.1."],"solution":["At random: $50 \\times 0.002 = 0.1$ anomalies.","$12 / 0.1 = 120$ times as many. This number is called the *lift*. A precision of 24% can be excellent."]}
```

**A larger challenge.** In the notebook, plant your own errors in the penguins: swap bill length and bill depth in five rows. Which method finds them: a z-score for each column, the Mahalanobis distance, or the isolation forest? Measure the precision among the ten strangest rows for each of them.

## Check your understanding

```quiz
[
 {"id":"q1","q":"You have 40 confirmed cases of fraud and a million normal payments. New tricks appear every month. What is a sensible plan?","options":[
  {"t":"Only a classifier trained on the 40 cases","why":"It would miss everything new."},
  {"t":"A detector for the unusual, plus a classifier for the known tricks","ok":true,"why":"They cover each other’s blind spots."},
  {"t":"Wait for more cases","why":"That is expensive, and you can begin with what is normal."}]},
 {"id":"q2","q":"Why does the ordinary z-score miss the value 40 in the example?","options":[
  {"t":"The value itself raises the mean and the standard deviation","ok":true,"why":"This is called masking. Median and MAD are hardly moved by it."},
  {"t":"Seven values are too few to compute one","why":"It can be computed, only not trusted."},
  {"t":"40 is not really unusual","why":"All others lie between 9 and 12."}]},
 {"id":"q3","q":"In an isolation forest, a point is isolated after very few cuts. What does that mean?","options":[
  {"t":"It lies in a dense group","why":"In a crowd it takes many cuts to be alone."},
  {"t":"The forest needs more trees","why":"More trees make the average steadier, but do not change the meaning."},
  {"t":"It is probably an anomaly","ok":true,"why":"Random cuts easily separate what stands apart."}]}
]
```

## Summary

- Learn what normal looks like, and report what is far from it.
- Use the median and MAD, because extremes hide in the mean.
- Combinations can be strange when single values are not.
- Judge by precision among the rows somebody will really check.

## Further reading

- [Liu, Ting and Zhou, Isolation Forest](https://doi.org/10.1109/ICDM.2008.17)
- [scikit-learn: Novelty and outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html)
