## The problem

A bank sees 12,000 card payments in 30 days, and 144 of them are fraud. That is about 1 in 84. Checking an alarm costs 50. Missing a fraud costs 3,000. Build an alarm that costs the bank as little as possible.

A single payment says little. An amount of 4,700 is normal for one card and very strange for another. What matters is what this card did *before*. That is also where the danger lies: it is easy to use what the card did *afterwards* without noticing.

## What you need

[Better columns](#/learn/crafting-features), [random forests](#/learn/random-forests), [finding rare cases](#/learn/imbalanced-data) and [testing on the future](#/learn/backtesting). About four hours.

## The data

12,038 invented payments of 400 cards in [payments.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/payments.csv), simulated for this site and sorted by time.

| Column | Meaning |
|---|---|
| `card` | number of the card |
| `hour` | hours since the start, from 0 to 720. Day 1 is 0 to 24 |
| `amount` | amount paid |
| `category` | groceries, fuel, travel, electronics or restaurant |
| `foreign` | 1 if paid abroad |
| `fraud` | 1 if it was fraud. This is what you predict |

## What you will have at the end

Columns that describe the history of each card, a proof that they never look into the future, an alarm threshold that was chosen by its price, and the bill for nine days that your model has never seen.

## Step by step

1. **Look.** What does it cost to do nothing? What does it cost to check every payment? Your alarm has to beat both.
2. **Build the history.** For each payment: how large is it compared with the usual amount of this card *so far*? How much time has passed since the last one? How large was the last one?
3. **Prove that you do not look ahead.** Compute the columns for the first 5,000 payments alone, then for all of them. The first 5,000 rows must be identical. If they differ, something from the future leaks in.
4. **Split by time.** Days 1 to 14 for learning, days 15 to 21 for choosing the threshold, days 22 to 30 for the final bill.
5. **Train** a random forest on the first part.
6. **Choose the threshold** on the middle week: try every possible one and keep the cheapest.
7. **Write the bill.** Train again on days 1 to 21, then count the cost in the last nine days. Once.

::: check Why not use the last nine days to choose the threshold? It would be cheaper there.
It would *look* cheaper there. The threshold would then fit the accidents of these nine days. In the next month the bill would be higher than promised. Whatever you choose, choose it on other days than those you report.
:::

## The mathematics

The bill has two parts:

$$
\text{cost} = 50\cdot\text{false alarms} + 3000\cdot\text{missed frauds}
$$

If the model gave perfectly honest chances $p$, an alarm would pay off as soon as the expected loss is larger than the expected waste:

$$
3000\cdot p > 50\cdot(1 - p) \quad\Longleftrightarrow\quad p > \frac{50}{3050} = 0.016
$$

::: symbols
$p$ | p | the chance that this payment is fraud, as the model says
false alarms | false alarms | honest payments that were checked for nothing
missed frauds | missed frauds | frauds without an alarm
$\Longleftrightarrow$ | is the same as | both sides say the same thing in different words
:::

A forest is [not perfectly honest](#/learn/calibration), least of all near 0. That is why you *measure* the best threshold on the middle week instead of trusting the formula.

## Starter code

```starter
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/payments.csv"

def features(payments):
    """Numbers only. History may use earlier payments of the same card, never later ones."""
    # your code
    usual = payments.groupby("card")["amount"].transform("mean")   # careful: is this allowed?
    return pd.DataFrame({"amount": payments["amount"], "times_usual": payments["amount"] / usual})

def train(X, fraud):
    # your code: choose the settings
    return RandomForestClassifier(100, random_state=0).fit(X, fraud)

def cost(fraud, alarm, check=50, miss=3000):
    """Total cost of these alarms."""
    # your code
    return 0

def choose_cut(fraud, chance):
    """Try every threshold and return the cheapest one."""
    # your code
    return 0.5
```

```tests
from sklearn.metrics import average_precision_score
df = pd.read_csv(URL)
X = features(df)
early = features(df[:5000])
assert "fraud" not in X.columns, "the answer is among the columns"
assert not X.isna().any().any(), "the first payment of a card has no history. Fill the gaps"
assert np.allclose(X[:5000].astype(float), early.astype(float)), "your columns look into the future"
assert cost(np.array([1, 1, 0, 0]), np.array([True, False, True, False])) == 3050, "check the cost"
assert choose_cut(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.4, 0.9])) == 0.4, "check choose_cut"
day, y = df["hour"] / 24, df["fraud"].to_numpy()
first, middle, last = day < 14, (day >= 14) & (day < 21), day >= 21
cut = choose_cut(y[middle], train(X[first], y[first]).predict_proba(X[middle])[:, 1])
p = train(X[~last], y[~last]).predict_proba(X[last])[:, 1]
bill, nothing = cost(y[last], p >= cut), 3000 * y[last].sum()
precision = average_precision_score(y[last], p)
assert precision > 0.6, f"average precision {precision:.2f}, aim for more than 0.6"
assert bill < 40000, f"the bill is {bill:,}, aim for less than 40,000"
caught = y[last][p >= cut].sum()
print(f"All tests passed. Threshold {cut:.3f}, {(p >= cut).sum()} alarms, {caught} of {y[last].sum()} frauds caught")
print(f"bill {bill:,}, doing nothing {nothing:,}, checking everything {50 * (y[last] == 0).sum():,}")
```

## Hints

::: hint How do I get the usual amount without looking ahead?
Inside each card, shift the amounts by one place, then take the median of everything so far:
`payments.groupby("card")["amount"].transform(lambda a: a.shift().expanding().median())`. Without `shift()`, the payment would be compared with itself.
:::
::: hint Which other columns help?
The amount of the previous payment (thieves often try a tiny amount first), and the hours since it: `payments.groupby("card")["hour"].diff()`.
:::
::: hint What do I do with the first payment of a card?
There is no history. Fill `times_usual` with 1, the previous amount with 0, and the time with a large number such as 720.
:::
::: hint How do I try every threshold?
Only the values that occur in `chance` matter. `np.unique(chance)` lists them. Compute the cost of `chance >= c` for each and take the smallest with `np.argmin`.
:::
::: hint Average precision is stuck below 0.6
Try more trees and leaves that are not too small: `RandomForestClassifier(300, min_samples_leaf=3)`. A leaf with one single fraud in it learns that case by heart.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/payments.csv"

def features(payments):
    card = payments.groupby("card")
    usual = card["amount"].transform(lambda a: a.shift().expanding().median())
    return pd.DataFrame({
        "amount": payments["amount"],
        "foreign": payments["foreign"],
        "electronics": (payments["category"] == "electronics").astype(int),
        "times_usual": (payments["amount"] / usual).fillna(1),
        "previous": card["amount"].shift().fillna(0),
        "hours_since": card["hour"].diff().fillna(720),
        "payments_so_far": card.cumcount()})

def train(X, fraud):
    return RandomForestClassifier(300, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(X, fraud)

def cost(fraud, alarm, check=50, miss=3000):
    fraud, alarm = np.asarray(fraud) == 1, np.asarray(alarm)
    return check * np.sum(alarm & ~fraud) + miss * np.sum(~alarm & fraud)

def choose_cut(fraud, chance):
    cuts = np.unique(chance)
    return cuts[np.argmin([cost(fraud, chance >= c) for c in cuts])]

df = pd.read_csv(URL)
X, y, day = features(df), df["fraud"].to_numpy(), df["hour"] / 24
last = day >= 21
p = train(X[~last], y[~last]).predict_proba(X[last])[:, 1]
for cut in [0.5, 0.2, 0.05, 50 / 3050]:
    alarm = p >= cut
    print(f"threshold {cut:.3f}: {alarm.sum():3} alarms, {y[last][alarm].sum()} of {y[last].sum()} caught, "
          f"cost {cost(y[last], alarm):7,}")
```

```output
threshold 0.500:  21 alarms, 19 of 49 caught, cost  90,100
threshold 0.200:  52 alarms, 32 of 49 caught, cost  52,000
threshold 0.050: 137 alarms, 43 of 49 caught, cost  22,700
threshold 0.016: 370 alarms, 45 of 49 caught, cost  28,250
```
:::

## Common mistakes

- **Averages over the whole month.** `transform("mean")` includes later payments and the payment itself. The test with the first 5,000 rows catches this.
- **Reporting accuracy.** An alarm that never rings is 98.7% accurate here.
- **Splitting at random.** One fraud often consists of several payments within an hour. A random split puts some of them into the training part and the others into the test, and the test becomes a memory game.
- **Forgetting the people.** Every false alarm is somebody whose card does not work at the till.

## Take it further

- Which frauds did you miss? Read them one by one. Would a person have noticed?
- The bank can check at most 10 payments a day. Which ones? Rank by chance times amount, or by chance alone?
- Fraudsters change their ways. How would you notice that your model is getting old? [Backtesting](#/learn/backtesting) has a tool for it.
