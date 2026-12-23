## What are we learning?

How to notice that the world no longer looks like the training data, long before anybody complains.

After this lesson you can:

- explain why a model can go bad although nobody touches it,
- measure with one number how much a feature has changed,
- tell a real alarm from a false one,
- decide which numbers of a running model you should watch.

## Why does it matter?

An ordinary program does tomorrow what it does today. A model is different. It learned from a certain time and place, and the world moves on: other customers, other sensors, another season. The program runs, all lights are green, and the predictions become worse every week. Nobody sees it, because the right answers often arrive much later, or never. So we watch what we *can* see today: the **inputs**.

## The idea in plain words

During training, you take a photo of every feature: how often is it small, medium, large? Later, you take the same photo of the new data and lay the two on top of each other. If they differ a lot, the model works in a region that it hardly knows. This is called [[data-drift|data drift]].

But take care. A difference is a **question**, not an answer. January is colder than the average of a year, every time. That is no reason to wake anybody up. And the other way round: all inputs can look perfect while the model is completely wrong, because something changed that is not in the inputs at all. We will see exactly this in the data of this lesson.

::: analogy The regular guests
A cook has known their guests for years: half of them like it spicy. One day a hotel for families opens next door. The recipes are the same, the kitchen is the same, but the people at the tables are others. A good cook looks into the dining room, not only at the money in the evening.
:::

## See it happen

@lab drift

1. Look at January, compared with all of 2011. Which feature sounds the alarm? Now compare with the same season.
2. Go through all twelve months. Is there one in which the model works well?
3. Find a month in which all inputs are quiet, and the model is more than 2,000 rides off.

## The mathematics

Sort the old values, and cut them into $B$ boxes with equally many values in each. Then count which share of the new values falls into the same boxes. The **population stability index**, [[psi|PSI]] for short, adds up the differences:

$$
\text{PSI} = \sum_{i=1}^{B} (q_i - p_i) \, \ln \frac{q_i}{p_i}
$$

::: symbols
$B$ | B | the number of boxes, here 5
$p_i$ | p i | the share of the old values in box i, here 20% each
$q_i$ | q i | the share of the new values in the same box
$\ln$ | natural logarithm | it is 0 if both shares are equal, positive if there are more, negative if there are fewer
:::

If a box got fuller, both factors are positive. If it got emptier, both are negative. So every change makes the sum larger, and 0 means that nothing has changed. People often read it like this: below 0.1 quiet, above 0.25 look at it. These limits are a habit, not a law of nature. They come from banks with thousands of customers. With only a few values, chance alone makes a difference. On average, it is about

$$
\text{PSI by chance} \approx (B - 1) \left( \frac{1}{n} + \frac{1}{m} \right)
$$

::: symbols
$n$ | n | how many old values there are
$m$ | m | how many new values there are
:::

::: check With 5 boxes, you compare 90 old days with 30 new days. What do you expect if nothing has changed at all?
$4 \times (1/90 + 1/30) = 0.18$. So a value of 0.15 says nothing here. Collect more data, or use a higher limit.
:::

## A worked example

A shop asks for the age of its customers. The boxes were cut so that each held 20% in the past. This month the shares are 10%, 15%, 20%, 25% and 30%.

| Box | Before | Now | Difference | ln(now / before) | Product |
|---|---|---|---|---|---|
| 1 | 0.20 | 0.10 | −0.10 | −0.693 | 0.069 |
| 2 | 0.20 | 0.15 | −0.05 | −0.288 | 0.014 |
| 3 | 0.20 | 0.20 | 0 | 0 | 0 |
| 4 | 0.20 | 0.25 | 0.05 | 0.223 | 0.011 |
| 5 | 0.20 | 0.30 | 0.10 | 0.405 | 0.041 |

The sum is 0.135. Something is moving: the customers are getting older. With thousands of customers this is worth a look. It does not yet say that the model is worse.

## Build it from scratch

A model for bike rentals was trained on 2011. We look at four months of 2012, and compare them with two different crowds.

```python PSI in ten lines
from math import log

import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL, parse_dates=["date"])
old = days[days.date < "2012"]
new = days[days.date >= "2012"]

def shares(values, edges):
    """Which share of the values falls into each box?"""
    counts = [0] * (len(edges) + 1)
    for v in values:
        counts[sum(v > e for e in edges)] += 1
    return [max(c / len(values), 0.001) for c in counts]

def psi(before, now, boxes=5):
    """Population stability index: 0 means that both crowds look the same."""
    edges = [before.quantile(k / boxes) for k in range(1, boxes)]
    return sum((q - p) * log(q / p)
               for p, q in zip(shares(before, edges), shares(now, edges)))

print("month   temp  humidity  wind  rides")
for month in (1, 4, 7, 10):
    now = new[new.date.dt.month == month]
    print(f"{month:5}", *[f"{psi(old[c], now[c]):6.2f}"
                          for c in ("temp", "humidity", "wind", "rides")],
          "  against all of 2011")
    same = old[old.date.dt.month.isin([month - 1, month, month + 1])]
    print("     ", *[f"{psi(same[c], now[c]):6.2f}"
                     for c in ("temp", "humidity", "wind", "rides")],
          "  against the same season")
```

```output
month   temp  humidity  wind  rides
    1   2.90   0.27   0.11   1.73   against all of 2011
        0.31   0.08   0.12   4.63   against the same season
    4   2.68   0.89   0.25   2.78   against all of 2011
        0.85   0.83   0.24   2.72   against the same season
    7   4.33   0.23   0.82   4.45   against all of 2011
        0.52   0.04   0.47   3.01   against the same season
   10   2.58   0.24   0.13   2.58   against all of 2011
        0.23   0.17   0.08   2.59   against the same season
```

::: lines
counts[sum(v > e for e in edges)] += 1 | Counts how many borders lie below the value. This is the number of its box
max(c / len(values), 0.001) | An empty box would mean dividing by zero. So we pretend that it holds at least a tiny share
edges = [before.quantile(k / boxes) | The borders come from the old data and never change
same = old[old.date.dt.month.isin([month - 1, month, month + 1])] | A fairer comparison: the same season one year before (in January, that leaves January and February)
:::

Read the first two rows. Against all of 2011, the temperature in January shouts 2.90. Against the same season, it is 0.31, close to what chance gives with so few days. The alarm was only the winter.

Now look at the last column. The number of rides changed enormously, against every season. The city had discovered the bikes. But this column is the answer that we want to predict. On the day itself, nobody knows it.

## The same thing with a library

SciPy has the **Kolmogorov–Smirnov test**. It looks for the largest gap between two sorted crowds and says how surprising it is. And there is a lovely trick with a model: let a classifier guess whether a row is old or new. If it cannot, the crowds look the same.

```python Two other ways to compare crowds
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL)
days["month"] = days.date.str[5:7].astype(int)
days["new"] = days.date >= "2012"
names = ["temp", "humidity", "wind"]

july = days[days.month == 7]
for name in names + ["rides"]:
    test = ks_2samp(july[name][~july.new], july[name][july.new])
    print(f"{name:9} largest gap {test.statistic:.2f}, p = {test.pvalue:.4f}")

def can_tell(columns, part):
    """Can a model guess the year of a day? 0.5 is guessing, 1 is certain."""
    judge = HistGradientBoostingClassifier(max_iter=50, random_state=0)
    return cross_val_score(judge, part[columns], part.new, cv=5, scoring="roc_auc").mean()

print(f"\nthe weather gives the year away: {can_tell(names, days):.2f}")
print(f"with the number of rides:        {can_tell(names + ['rides'], days):.2f}")
```

```output
temp      largest gap 0.13, p = 0.9634
humidity  largest gap 0.16, p = 0.8235
wind      largest gap 0.29, p = 0.1474
rides     largest gap 0.81, p = 0.0000

the weather gives the year away: 0.53
with the number of rides:        0.83
```

::: lines
test = ks_2samp(july[name][~july.new], july[name][july.new]) | July 2011 against July 2012. The sign ~ means “not”
return cross_val_score(judge, part[columns], part.new, cv=5, scoring="roc_auc").mean() | 0.5 means guessing. The larger the number, the easier it is to tell old from new
can_tell(names + ['rides'], days) | The same with the answers. Now it suddenly works
:::

The weather of the two years cannot be told apart: 0.53 is nearly guessing. No test that looks only at the weather could have raised an alarm. And still the model of 2011 was wrong by about 2,000 rides a day. So you need a second kind of watching, and that is the next lesson.

What should you watch in practice?

| Look at | How soon do you know? | What it finds |
|---|---|---|
| Missing values, wrong units, new categories | At once | Broken sensors, changed programs. The most common reason of all |
| Distribution of the inputs | After hours or days | Other customers, another season |
| Distribution of the predictions | After hours or days | The model behaves differently |
| The real errors | When the answers are there | Everything, but late |

## Common mistakes

::: mistake An alarm for every small change
With a million rows, every test finds a “significant” difference, even one that nobody would notice. With a hundred features, some alarm always sounds. After two weeks, nobody reads the messages anymore. Watch the few features that matter most to the model, and look at the **size** of the change.
:::

- **Comparing with the wrong crowd.** Compare the winter with the winter, and Sunday with Sunday.
- **Retraining at every alarm.** If a sensor is broken, you would teach the model the broken values. First find the reason.
- **Watching the inputs only.** Quiet inputs do not prove that the model is right.

## Try it yourself

```exercise
{"id":"one-box","level":1,"q":"A box held 20% of the old values. Now it holds 40%. What does this one box add to the PSI? (ln 2 = 0.693)","answer":0.139,"tolerance":0.002,"slips":[{"value":0.693,"say":"That is only the logarithm. Multiply it by the difference of the shares."},{"value":0.2,"say":"That is only the difference. Multiply it by ln 2."}],"hints":["$(q - p) \\ln (q / p)$ with $q = 0.4$ and $p = 0.2$."],"solution":["$0.2 \\times 0.693 = 0.139$."]}
```

```exercise
{"id":"two-boxes","level":2,"q":"Two boxes: before 50% and 50%, now 80% and 20%. How large is the PSI? (ln 1.6 = 0.470 and ln 0.4 = −0.916)","answer":0.416,"tolerance":0.004,"slips":[{"value":-0.134,"say":"The second difference is negative too: 0.2 − 0.5 = −0.3. Minus times minus is plus."},{"value":0.141,"say":"That is only the first box."}],"hints":["First box: $0.3 \\times 0.470$.","Second box: $(-0.3) \\times (-0.916)$."],"solution":["$0.141 + 0.275 = 0.416$. A strong change."]}
```

```exercise
{"id":"enough","level":3,"q":"You use 5 boxes and have a huge number of old values, so that 1/n is practically zero. How many new values do you need at least so that chance alone gives a PSI of only 0.02 on average?","answer":200,"tolerance":1,"slips":[{"value":250,"say":"The first factor is B − 1, that is 4, not 5."},{"value":50,"say":"Do not forget the factor B − 1 = 4."}],"hints":["$4 \\times (0 + 1/m) = 0.02$"],"solution":["$m = 4 / 0.02 = 200$ values. With 30 days, chance alone gives more than 0.13."]}
```

**A larger challenge.** Write a report that is made every Monday: for each feature, the PSI against the same weeks of last year, the share of missing values, and one sentence for a person who has never heard of PSI.

## Check your understanding

```quiz
[
 {"id":"q1","q":"All inputs look exactly like the training data. What do you know about the model?","options":[
  {"t":"It still works well","why":"The bikes show the opposite: the weather was the same, and the model was off by 2,000 rides."},
  {"t":"It works in a region that it knows. Whether it is right, only the answers can tell","ok":true,"why":"Quiet inputs exclude one reason for mistakes, but not all of them."},
  {"t":"It has to be trained again","why":"Nothing here speaks for it or against it."}]},
 {"id":"q2","q":"In December, the alarm for the temperature sounds. The model was trained on a whole year. What do you do?","options":[
  {"t":"Compare with last December first","ok":true,"why":"The model knows the winter. It would be news only if this winter were different from the last one."},
  {"t":"Switch the model off","why":"Because it is winter?"},
  {"t":"Train the model on December only","why":"Then it would forget the summer, for no good reason."}]},
 {"id":"q3","q":"Suddenly 40% of all temperatures are exactly 0. What is most likely?","options":[
  {"t":"A cold week","why":"Then there would be −1, 1 and 2 as well, not always exactly 0."},
  {"t":"The customers have changed","why":"Customers do not set the thermometer to zero."},
  {"t":"A broken sensor, or a program that writes 0 for missing values","ok":true,"why":"One and the same value again and again is the fingerprint of a technical fault. Repair the source, do not retrain."}]}
]
```

## Summary

- Data drift: the inputs look different from the training data.
- PSI compares two crowds, box by box. Zero means the same. With few values, chance alone makes a difference.
- Compare with the right crowd, for example with the same season.
- Quiet inputs do not prove a good model. In the end you need the answers.

## Further reading

- Google, [Rules of machine learning](https://developers.google.com/machine-learning/guides/rules-of-ml/), rules 8 to 11: how to watch a model
- SciPy, [ks_2samp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html): the test in detail
- Breck and others, [The ML test score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) (2017): 28 checks for a model in real use
