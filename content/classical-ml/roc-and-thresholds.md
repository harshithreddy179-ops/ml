## What are we learning?

How to judge a classifier across *all* thresholds with the **[[roc-curve|ROC curve]]** and its area, **[[auc|AUC]]**, and then how to choose the one threshold you will use.

After this lesson you can:

- read a ROC curve and the area under it,
- work out the AUC of a short list by hand,
- choose a threshold from what the mistakes cost.

## Why does it matter?

A model gives a score. The decision is yours. Moving the threshold costs nothing and needs no new training, yet it often matters more than changing the model. A bank, a hospital and a spam filter may use the same model with different thresholds.

## The idea in plain words

Sort everyone from the highest score to the lowest. Walk down the list, saying yes to one more person at each step. Whenever a real case turns up, draw a line up. Whenever a false alarm turns up, draw a line to the right.

A good model finds the real cases first, so the path climbs steeply and then runs along the top. A model that knows nothing wanders along the diagonal.

::: analogy Ranking, not grading
AUC asks only about order. Give a teacher one strong and one weak essay, chosen at random. How often do they rank the strong one higher? The marks themselves do not matter.
:::

## See it happen

Every threshold is one point on the curve. In this version, mistakes have prices.

@lab cutoff {"view":"roc","costs":true}

1. Drag the threshold. The orange dot moves *along* the curve. The curve itself stays put.
2. Change **How well the model separates them**. Now the curve itself moves.
3. Raise the price of a miss. Where does the cheapest threshold go?

## The mathematics

At threshold $t$:

$$
\text{recall}(t)=\frac{TP}{TP+FN},\qquad \text{false alarm rate}(t)=\frac{FP}{FP+TN}
$$

::: symbols
$t$ | t | the threshold: say yes from this score upwards
$\text{recall}(t)$ | recall at t | the share of real cases that are found. It is the height in the picture
$\text{false alarm rate}(t)$ | false alarm rate at t | the share of harmless cases that set off an alarm. It is the distance to the right
:::

The ROC curve plots the first against the second for every $t$. The area under it has a neat meaning:

$$
\text{AUC}=P\big(s(\text{random positive})>s(\text{random negative})\big)
$$

::: symbols
$s(\ldots)$ | the score of | the number that the model gives to this case
$P(\ldots)$ | the probability that | how often this is true when you draw one positive and one negative at random
:::

with ties counted as half. 0.5 is guessing, 1 is a perfect order. An AUC of 0.2 is a good model with its sign flipped.

**Choosing the threshold.** Let a miss cost $c_{FN}$ and a false alarm $c_{FP}$. If $\hat p$ is an honest probability, saying yes costs $(1-\hat p)\,c_{FP}$ on average, and saying no costs $\hat p\,c_{FN}$. Say yes when that is cheaper:

$$
\hat p > \frac{c_{FP}}{c_{FP}+c_{FN}}
$$

::: symbols
$\hat p$ | p hat | the model’s probability for “yes”
$c_{FP}$ | c F P | what a false alarm costs
$c_{FN}$ | c F N | what a miss costs
:::

If a miss costs nine times as much as a false alarm, act from 10% upwards. If both cost the same, you get the familiar 0.5. So 0.5 is not neutral. It is a claim that the two errors are equally bad.

::: check A false alarm of a smoke detector costs a minute of your time. A missed fire costs a house. Where does its threshold belong?
Very close to zero. If a miss costs 10,000 times as much, the formula gives $1/10001$. The detector *should* go off when you burn the toast now and then. One that never annoys you has been set wrongly.
:::

## A worked example

Scores and truth, sorted: 0.9 yes, 0.8 yes, 0.6 no, 0.5 yes, 0.3 no, 0.2 no.

There are 3 positives and 3 negatives, so 9 pairs. Count the pairs in the right order:

- 0.9 beats all three negatives: 3
- 0.8 beats all three: 3
- 0.5 beats 0.3 and 0.2, but loses to 0.6: 2

AUC $=8/9=0.89$.

## Build it from scratch

```python Walk down the list
truth = [1, 1, 0, 1, 0, 0]
score = [0.9, 0.8, 0.6, 0.5, 0.3, 0.2]

P, N = sum(truth), len(truth) - sum(truth)
x = y = area = 0
for s, t in sorted(zip(score, truth), reverse=True):
    if t:
        y += 1 / P                  # a real case: one step up
    else:
        x += 1 / N                  # a false alarm: one step right
        area += y / N               # add the strip below
    print(f"threshold {s}   false alarms {x:.2f}   recall {y:.2f}")
print("AUC", round(area, 3))

pairs = [(a > b) + 0.5 * (a == b) for a, t in zip(score, truth) if t for b, u in zip(score, truth) if not u]
print("share of pairs in the right order", round(sum(pairs) / len(pairs), 3))
```

```output
threshold 0.9   false alarms 0.00   recall 0.33
threshold 0.8   false alarms 0.00   recall 0.67
threshold 0.6   false alarms 0.33   recall 0.67
threshold 0.5   false alarms 0.33   recall 1.00
threshold 0.3   false alarms 0.67   recall 1.00
threshold 0.2   false alarms 1.00   recall 1.00
AUC 0.889
share of pairs in the right order 0.889
```

::: lines
truth = … score = | The six cases of the worked example
P, N = … x = y = area = 0 | Three positives and three negatives. The path starts in the lower left corner
for s, t in sorted | From the highest score downwards
y += 1 / P … area += y / N | A real case is one step up. A false alarm is one step to the right, and the strip below that step is added to the area
print(f"threshold | Where the path stands after this case
pairs = … print("share of pairs | Every positive against every negative: 1 if the positive has the higher score, one half if they are equal
:::

Two completely different calculations, one number.

## The same thing with a library

```python Choose a threshold by cost, on validation data
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=9000, n_features=12, n_informative=5, weights=[0.95], flip_y=0.01, random_state=3)
A, rest, a, rest_y = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
V, T, v, t = train_test_split(rest, rest_y, test_size=0.5, stratify=rest_y, random_state=0)

model = LogisticRegression(max_iter=1000).fit(A, a)
pv, pt = model.predict_proba(V)[:, 1], model.predict_proba(T)[:, 1]
print("AUC", round(roc_auc_score(t, pt), 3), "  average precision", round(average_precision_score(t, pt), 3))

def cost(truth, p, cut, miss=20, alarm=1):
    says = p >= cut
    return miss * np.sum((truth == 1) & ~says) + alarm * np.sum((truth == 0) & says)

cuts = np.linspace(0.01, 0.99, 99)
best = cuts[np.argmin([cost(v, pv, c) for c in cuts])]
print("theory says", round(1 / 21, 3))
print("validation says", best.round(2))
print("test cost at 0.5:", cost(t, pt, 0.5))
print("test cost at the chosen threshold:", cost(t, pt, best))
```

```output
AUC 0.819   average precision 0.356
theory says 0.048
validation says 0.07
test cost at 0.5: 2147
test cost at the chosen threshold: 1026
```

::: lines
X, y = … V, T, v, t = | 9,000 invented rows with about 5% positives, cut into training, validation and test
model = … pv, pt = | Train once. Then get the probabilities for the validation and the test rows
def cost … return miss | A miss costs 20 and a false alarm 1. `~says` means *did not say yes*
cuts = … best = | Try 99 thresholds on the validation rows and keep the cheapest
print("theory says" | The formula with the costs 1 and 20
print("test cost at 0.5:" … print("test cost at the chosen | The same model with two thresholds, on rows that nobody has looked at
:::

The model did not change. Only the threshold did.

## Common mistakes

::: mistake A high AUC on a rare class
With 1 positive in 1,000, a false alarm rate of 2% looks tiny on the ROC curve, yet it means 20 false alarms for each real case. For rare classes, look at the precision and recall curve too. Its baseline is the share of positives, not the diagonal.
:::

- **Choosing the threshold on the test set.** It is a setting like any other. Use validation data.
- **Using the cost formula with scores that are not probabilities.** Many models give scores that are too sure of themselves. A later lesson on calibration repairs them.
- **Comparing models by AUC when you will only use one end of the curve.** Curves can cross.

## Try it yourself

```exercise
{"id":"auc","level":1,"q":"Positives have the scores 0.7 and 0.4. Negatives have 0.6 and 0.1. What is the AUC?","answer":0.75,"tolerance":0.001,"slips":[{"value":3,"say":"That is the number of pairs in the right order. Divide by all pairs."},{"value":0.5,"say":"Only one of the four pairs is in the wrong order."}],"hints":["There are four pairs.","Only 0.4 against 0.6 is wrong."],"solution":["3 of 4 pairs are in the right order: 0.75."]}
```

```exercise
{"id":"cut","level":2,"q":"A miss costs 4 and a false alarm costs 1. From which probability should you say yes?","answer":0.2,"tolerance":0.001,"slips":[{"value":0.8,"say":"Expensive misses should lower the threshold."},{"value":0.25,"say":"Divide by the sum of both costs, 5."}],"hints":["1 / (1 + 4)"],"solution":["0.2"]}
```

```exercise
{"id":"cheaper","level":3,"q":"Of 10,000 payments, 100 are fraud. Threshold A gives a recall of 90% and a false alarm rate of 5%. Threshold B gives 60% and 1%. A missed fraud costs 50, a false alarm 2. How much cheaper is the better threshold?","answer":708,"tolerance":1,"slips":[{"value":1490,"say":"That is the total cost of A. Subtract it from the cost of B."},{"value":2198,"say":"That is the total cost of B. Subtract the cost of A."}],"hints":["A misses 10 frauds and raises 5% of 9,900 false alarms.","B misses 40 frauds and raises 1% of 9,900 false alarms."],"solution":["A: $10 \\times 50 + 495 \\times 2 = 1490$.","B: $40 \\times 50 + 99 \\times 2 = 2198$.","A is cheaper by $2198 - 1490 = 708$, although it raises five times as many false alarms."]}
```

**A larger challenge.** In the notebook, draw the ROC curve and the precision and recall curve of this model side by side, with `RocCurveDisplay` and `PrecisionRecallDisplay`. Then lower the share of positives from 5% to 0.5%. Which of the two pictures changes, and which hardly moves?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You replace every score $s$ by $s^3$, with all scores between 0 and 1. What happens to the AUC?","options":[
  {"t":"Nothing","ok":true,"why":"The order is the same, and AUC looks only at order."},
  {"t":"It falls, since scores shrink","why":"The size of a score plays no part."},
  {"t":"It rises","why":"No pair has changed places."}]},
 {"id":"q2","q":"Two models have the same AUC. Are they equally good for your purpose?","options":[
  {"t":"Yes, that is what the number means","why":"It is an average over all thresholds."},
  {"t":"Only if they agree on every case","why":"They could disagree and still serve equally well."},
  {"t":"Not necessarily","ok":true,"why":"One may be better at the strict end, the other at the lenient end. You use one end."}]},
 {"id":"q3","q":"False alarms become twice as expensive as before. What do you do with the threshold?","options":[
  {"t":"Lower it","why":"That gives more false alarms."},
  {"t":"Raise it","ok":true,"why":"Say yes only when you are surer."},
  {"t":"Retrain the model first","why":"The probabilities are still valid. Only the decision has changed."}]}
]
```

## Summary

- The ROC curve shows every threshold at once.
- AUC is the chance that a random positive outranks a random negative.
- For rare classes, add the precision and recall curve.
- Choose the threshold from costs, on validation data.

## Further reading

- [Fawcett, An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010)
- [Saito and Rehmsmeier, The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://doi.org/10.1371/journal.pone.0118432)
