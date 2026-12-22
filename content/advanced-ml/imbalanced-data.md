## What are we learning?

How to build and judge a model when the interesting cases are rare: fraud, defects, a dangerous illness. This is called learning from [[imbalanced-data|imbalanced data]].

After this lesson you can:

- say why accuracy is worthless here, and what to measure instead,
- compute the right [[threshold]] from what mistakes cost,
- choose between class weights, a moved threshold and copied rows.

## Why does it matter?

In the payments below, 1.2% are fraud. A program that never raises an alarm is right 98.8% of the time. It is also completely useless, and it would win any contest judged by accuracy.

Most problems worth solving look like this. Machines rarely break, most patients do not have the illness, most visitors do not buy.

## The idea in plain words

Three things go wrong with rare cases, and each has its own cure.

**1. The score lies.** Accuracy is dominated by the many easy cases. Ask two other questions: of the alarms, how many were real ([[precision]])? Of the real cases, how many did we find ([[recall]])?

**2. The threshold is in the wrong place.** Most programs say “yes” if the chance is above 50%. But a payment with a 20% chance of fraud is highly suspicious, since the normal chance is 1%. If missing a fraud is expensive, raise the alarm far below 50%.

**3. The training hardly notices the rare class.** With 99 normal rows for every rare one, a model gets most of its feedback from normal rows. You can tell it to take each rare row more seriously, with [[class-weight|class weights]].

::: analogy A smoke detector
Smoke detectors go off when you burn the toast. Everybody accepts this, because a false alarm costs a minute and a missed fire costs a house. The designer chose a very low threshold on purpose. A detector that only rings when it is more than 50% sure would be a deadly product.
:::

::: check An alarm costs you 1, a miss costs 99. A case has a 3% chance of being real. Do you raise the alarm?
Yes. Without an alarm you lose $0.03 \times 99 = 2.97$ on average. With an alarm you lose $0.97 \times 1 = 0.97$. The alarm is three times cheaper, although it will be false 97 times out of 100.
:::

## See it happen

Only 3% of these cases are positive, and one miss costs as much as several false alarms.

@lab cutoff {"view":"pr","rare":3,"costs":true}

1. With the threshold at 0.5, compare the accuracy with a program that always says “no”.
2. Move the threshold until the total cost is as low as possible. Is it above or below 0.5?
3. Raise the price of a miss. Which way does the cheapest threshold move?
4. Look at the curve. High recall has a price in precision. A better model pushes the whole curve up, a threshold only moves you along it.

## The mathematics

**The threshold.** A case has the chance $p$ of being real. Say “no”, and the expected cost is $p \cdot C_{\text{miss}}$. Say “yes”, and it is $(1-p)\cdot C_{\text{alarm}}$. Yes is cheaper as soon as

$$
p \ >\ t^* = \frac{C_{\text{alarm}}}{C_{\text{alarm}} + C_{\text{miss}}}
$$

::: symbols
$p$ | p | the chance that this case is real. It must be [an honest chance](#/learn/calibration)
$C_{\text{alarm}}$ | cost of an alarm | what one false alarm costs
$C_{\text{miss}}$ | cost of a miss | what one overlooked case costs
$t^*$ | t star | the cheapest threshold
:::

With equal costs this gives 0.5, the usual default. In other words: 50% is only right if both mistakes hurt equally.

**The weights.** To give both classes the same say in training, each row of class $c$ counts

$$
w_c = \frac{n}{K\,n_c}
$$

::: symbols
$w_c$ | w c | the weight of every row of class $c$
$n$ | n | the number of all rows
$K$ | K | the number of classes, here 2
$n_c$ | n c | the number of rows in class $c$
:::

With 1% positives, a positive row counts about 50 and a negative one about 0.5.

**The two are nearly the same thing.** Making positive rows 99 times heavier multiplies the odds that the model reports by about 99. Moving the threshold for the plain model has the same effect. The code below shows it.

## A worked example

One thousand payments, ten of them fraud. A false alarm costs 50 for a phone call, a miss costs 3,000.

| | Alarms | Fraud caught | Accuracy | Cost |
|---|---|---|---|---|
| Never raise an alarm | 0 | 0 | 99.0% | $10 \times 3{,}000 = 30{,}000$ |
| Model | 30 | 8 | 97.6% | $22 \times 50 + 2 \times 3{,}000 = 7{,}100$ |

The model makes $22 + 2 = 24$ mistakes, more than twice as many as the lazy program. It saves three quarters of the money.

The right threshold is $50 / (50 + 3{,}000) = 0.016$. Raise the alarm above a chance of 1.6%.

## Build it from scratch

Logistic regression in which every row can have its own weight. We train it twice.

```python A weight and a threshold do the same job
import numpy as np

rng = np.random.default_rng(3)

def payments(n):                                 # two columns, 2% fraud
    fraud = rng.random(n) < 0.02
    x = rng.normal(size=(n, 2)) + np.where(fraud, 1.6, 0)[:, None]
    return np.column_stack([np.ones(n), x]), fraud

def train(X, y, weight):
    care = np.where(y, weight, 1.0)              # how seriously to take each row
    w = np.zeros(X.shape[1])
    for _ in range(3000):
        p = 1 / (1 + np.exp(-X @ w))
        w -= X.T @ (care * (p - y)) / care.sum()
    return w

X, y = payments(20000)
new_X, new_y = payments(20000)
plain, weighted = train(X, y, 1), train(X, y, 49)

print(f"{new_y.sum()} frauds among {len(new_y):,} new payments")
for name, w, cut in [("plain, cut at 0.5", plain, 0.5), ("weighted, cut at 0.5", weighted, 0.5),
                     ("plain, cut at 1/50", plain, 1 / 50)]:
    alarm = 1 / (1 + np.exp(-new_X @ w)) > cut
    caught = np.sum(alarm & new_y)
    print(f"{name:20}  {np.mean(alarm == new_y):.1%} right  {alarm.sum():4} alarms  {caught} caught")
```

```output
381 frauds among 20,000 new payments
plain, cut at 0.5     98.4% right   157 alarms  111 caught
weighted, cut at 0.5  87.6% right  2759 alarms  330 caught
plain, cut at 1/50    87.6% right  2749 alarms  329 caught
```

::: lines
def payments … return | Invented payments. Fraud lies a little further up and to the right, so the two groups overlap
def train … care = | A fraud row gets the weight you pass in, every other row gets 1
for _ in … w -= | The usual step downhill, but the miss of each row is multiplied by its weight
plain, weighted = | The same data twice. In the second training, one fraud counts as much as 49 normal payments
for name, w, cut … alarm = | Three ways to decide: the default, the weights, and the plain model with a lower threshold
print(f"{name:20} | Compare the accuracy with the number of frauds caught
:::

The plain model at 0.5 has by far the best accuracy, and it misses seven frauds out of ten. The other two behave almost identically. So if your model already gives honest chances, moving the threshold is all you need.

## The same thing with a library

Real work on card payments. We train on the first three weeks and test on the last nine days, as it would happen in life. Two columns come from the history of the card.

```python Fraud, judged by its price
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/payments.csv")
by_card = df.groupby("card")
usual = by_card["amount"].transform(lambda a: a.shift().expanding().median())
X = pd.DataFrame({"amount": df["amount"], "foreign": df["foreign"],
                  "electronics": df["category"] == "electronics",
                  "times_usual": df["amount"] / usual,
                  "hours_since_last": by_card["hour"].diff()})
y, past = df["fraud"], df["hour"] < 21 * 24

model = RandomForestClassifier(300, min_samples_leaf=3, random_state=0).fit(X[past], y[past])
p, truth = model.predict_proba(X[~past])[:, 1], y[~past]
print(f"{truth.sum()} frauds among {len(truth):,} new payments")
print(f"ROC AUC {roc_auc_score(truth, p):.2f}, average precision {average_precision_score(truth, p):.2f}")

for cut in [0.5, 0.1, 50 / 3050]:
    alarm = p >= cut
    caught = (alarm & (truth == 1)).sum()
    cost = 50 * (alarm.sum() - caught) + 3000 * (truth.sum() - caught)
    print(f"cut {cut:.3f}: {accuracy_score(truth, alarm):.1%} right, {alarm.sum():3} alarms, "
          f"{caught} caught, cost {cost:6,}")
```

```output
49 frauds among 3,706 new payments
ROC AUC 0.94, average precision 0.69
cut 0.500: 99.1% right,  24 alarms, 20 caught, cost 87,200
cut 0.100: 98.6% right,  82 alarms, 39 caught, cost 32,150
cut 0.016: 93.0% right, 299 alarms, 44 caught, cost 27,750
```

::: lines
by_card = … usual = | The median amount of this card so far. `shift` leaves out the payment itself, so nothing leaks from the future
X = … "hours_since_last" | What a fraud team would look at: is it unusually large, is it abroad, did the last payment happen minutes ago?
y, past = | The label, and the border in time: 21 days for training, the rest for testing
model = | A random forest. It copes with the gaps in the history columns by itself
print(f"ROC AUC | Two summaries of the ranking. Average precision is the area under the curve of precision and recall
for cut … cost = | Three thresholds. The last one comes from the formula
print(f"cut | The same model each time. Only the decision changes
:::

The accuracy is highest in the first line, and the cost is more than three times that of the last. A single number, moved without any new training, made the difference.

Notice the second line of the output too. A ROC AUC of 0.94 sounds almost perfect. The average precision tells you more about rare cases. Compare its 0.69 with 0.013, the share of fraud ($49 / 3706$). That is what pure guessing would give.

::: note And copying the rare rows?
You will often read that you should copy rare rows (oversampling), drop common ones (undersampling), or invent new rows between existing ones (SMOTE). Undersampling is useful if the data are too large to handle. For the rest, careful comparisons found little gain over a good model with the right threshold, and the chances of the model are distorted afterwards. Try the simple way first.
:::

## Common mistakes

::: mistake Copying rare rows before splitting the data
Then copies of the same row land in training and test, and the test measures memory. Split first. If you copy at all, copy inside the training part only.
:::

- **Splitting without care.** With 10 rare cases, a random test set may contain none. Use `stratify=y`, or split by time as above.
- **Reporting one threshold only.** Show the curve or a small table, and let the people who carry the costs choose.
- **Celebrating a gain from 12 to 14 cases caught.** With so few cases this may be luck. Give the counts, not only percentages.

## Try it yourself

```exercise
{"id":"lazy","level":1,"q":"In a factory, 4 of 800 parts are broken. A program calls every part fine. What is its accuracy in percent?","answer":99.5,"tolerance":0.01,"slips":[{"value":0.5,"say":"That is the share of its mistakes."},{"value":100,"say":"It is wrong about the four broken parts."}],"hints":["It is right about 796 parts.","$796 / 800$."],"solution":["$796/800 = 0.995$, so 99.5%. And it finds none of the broken parts: its recall is 0."]}
```

```exercise
{"id":"cut","level":2,"q":"A false alarm costs 200, a miss costs 1,800. Above which chance should the alarm go off?","answer":0.1,"tolerance":0.002,"slips":[{"value":0.111,"say":"Divide by the *sum* of both costs, not by the cost of a miss alone."},{"value":0.9,"say":"You put the wrong cost on top. Expensive misses should give a low threshold."}],"hints":["$t^* = \\dfrac{C_{\\text{alarm}}}{C_{\\text{alarm}} + C_{\\text{miss}}}$."],"solution":["$200 / (200 + 1{,}800) = 200/2{,}000 = 0.1$. Raise the alarm above a chance of 10%."]}
```

```exercise
{"id":"compare","level":3,"q":"Among 5,000 payments, 50 are fraud. Setting A: 60 alarms, 30 frauds caught. Setting B: 400 alarms, 46 caught. An alarm that turns out false costs 100, a miss costs 2,000. How much cheaper is the better setting?","answer":400,"tolerance":1,"slips":[{"value":43000,"say":"That is the total cost of A. Compute B as well, then subtract."},{"value":43400,"say":"That is the total cost of B. Take the difference to A."},{"value":2000,"say":"Count only the *false* alarms: alarms minus frauds caught."}],"hints":["A: 30 false alarms and 20 misses.","B: 354 false alarms and 4 misses."],"solution":["A: $30 \\times 100 + 20 \\times 2{,}000 = 3{,}000 + 40{,}000 = 43{,}000$.","B: $354 \\times 100 + 4 \\times 2{,}000 = 35{,}400 + 8{,}000 = 43{,}400$.","A is cheaper by 400. The two settings are nearly equal in cost, although they feel very different to the team that has to make 400 phone calls."]}
```

**A larger challenge.** In the library code, train the forest with `class_weight="balanced"` and look at the three thresholds again. Why is the cut at 0.016 now far too low?

## Check your understanding

```quiz
[
 {"id":"q1","q":"A test for a rare illness is 99% accurate. What do you ask first?","options":[
  {"t":"How accurate is it on people who are ill, and how many alarms are false?","ok":true,"why":"Recall and precision. If only 1% are ill, “always healthy” is 99% accurate too."},
  {"t":"How many rows was it trained on?","why":"Interesting, but it does not tell you what the 99% are worth."},
  {"t":"Can it reach 99.9%?","why":"First find out whether the number means anything at all."}]},
 {"id":"q2","q":"Your model gives honest chances. Alarms are cheap, misses are expensive. What is the simplest right step?","options":[
  {"t":"Copy the rare rows until both classes are equal","why":"This distorts the chances, and in the end only shifts the decision. You can shift it directly."},
  {"t":"Collect data until the classes are balanced","why":"The world is not balanced. More rare cases help, but balance is not the goal."},
  {"t":"Lower the threshold to the value that the costs demand","ok":true,"why":"No new training, no distortion, and everyone can follow the reasoning."}]},
 {"id":"q3","q":"1% of the cases are positive. Which average precision would you get from random guessing?","options":[
  {"t":"About 0.5","why":"That is the value for the ROC AUC. Precision depends on how rare the cases are."},
  {"t":"About 0.01","ok":true,"why":"Among randomly chosen cases, 1% are positive, whatever the recall. So 0.6 is a strong result here."},
  {"t":"Exactly 0","why":"Even blind guesses hit now and then."}]}
]
```

## Summary

- With rare cases, accuracy rewards doing nothing. Look at precision, recall and what mistakes cost.
- The cheapest threshold is the cost of an alarm divided by the sum of both costs. It is often far below 0.5.
- Class weights and a moved threshold do nearly the same. Weights distort the chances, a threshold does not.
- Average precision is more honest than ROC AUC when positives are rare. Compare it with the share of positives.

Every model still makes mistakes. The next lesson shows how to [learn from them](#/learn/error-analysis).

## Further reading

- [scikit-learn: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html), with `TunedThresholdClassifierCV` for doing it automatically.
- [The Precision-Recall Plot Is More Informative than the ROC Plot](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432), Saito and Rehmsmeier, 2015.
- [To SMOTE, or not to SMOTE?](https://arxiv.org/abs/2201.08528), Elor and Averbuch-Elor, 2022.
