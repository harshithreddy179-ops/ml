## The problem

A broadband company loses more than one customer in ten. It can phone 100 people this week and offer them something. Whom should it call? Rank 1,000 customers so that the 100 at the top contain as many future leavers as possible.

There is a trap in the data. A careless solution looks almost perfect and is worth nothing.

## What you need

[Gradient boosting](#/learn/gradient-boosting), [better columns](#/learn/crafting-features), [data leakage](#/learn/preparing-features) and [finding rare cases](#/learn/imbalanced-data). About three hours.

## The data

3,500 invented customers in [churn.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/churn.csv), simulated for this site. 12% left in the following month.

| Column | Meaning |
|---|---|
| `months_with_us` | how long they have been a customer |
| `contract` | monthly, yearly or two years |
| `speed`, `monthly_bill` | what they have, and what they pay |
| `faults_90_days`, `calls_90_days` | faults and calls to the hotline in the last 90 days |
| `gb_this_month`, `gb_month_before` | how much they used the line |
| `pays_automatically` | yes or no |
| `cancellation_call` | 1 if the customer called about cancelling |
| `left` | 1 if they left. This is what you predict |

## What you will have at the end

A ranked list of customers, a number that a manager understands (“in the list there are five times as many leavers as in a random one”), and the reasons that matter most.

## Step by step

1. **Read the columns like a detective.** For each one ask: would I know this *before* the customer decides to leave? One column fails the test. Compute the share of leavers among those with a 1 in it, and you will see why.
2. **Build a column for change.** Somebody who used 200 GB last month and 40 this month may already have a second provider. A ratio says this better than two separate numbers.
3. **Turn words into numbers** for `contract` and `pays_automatically`.
4. **Train** a boosted model with small trees. An honest AUC lies around 0.85.
5. **Rank** the test customers and count the leavers among the first 100. By chance there would be 12.
6. **Ask why.** Shuffle one column at a time and note how much the AUC falls.

::: check With the forbidden column, a model finds 100 leavers in 100 calls. Why is it still useless?
The column is only filled once a customer has called to cancel. For everyone else it is 0. The model has learned to find people who have already told you that they are leaving. In the week when you need the list, that column is empty.
:::

## The mathematics

How much better than chance is a list? This is called the *lift*:

$$
\text{lift@}k = \frac{\text{share of leavers in the first } k}{\text{share of leavers among all}}
$$

::: symbols
$k$ | k | how many people you can call
lift | lift at k | 1 is no better than chance, 5 means five times as many hits
:::

Is a call worth it? If a call costs $c$, a customer who stays is worth $v$, and a call persuades a share $s$ of those who wanted to leave, then calling somebody with the chance $p$ pays off if $p \cdot s \cdot v > c$. With $c = 100$, $v = 2{,}000$ and $s = 0.3$ that means $p > 0.167$.

## Starter code

```starter
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/churn.csv"

def prepare(customers):
    """Numbers only, without the answer and without anything known too late."""
    # your code
    return customers[["monthly_bill"]]

def train(customers):
    # your code: choose the settings
    return HistGradientBoostingClassifier(random_state=0).fit(prepare(customers), customers["left"])

def whom_to_call(model, customers, k=100):
    """Return the positions of the k customers with the highest risk, highest first."""
    # your code
    return np.arange(k)

def lift(left, chosen):
    """How many times more leavers are among the chosen than among all?"""
    # your code
    return 1.0
```

```tests
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
df = pd.read_csv(URL)
known, new = train_test_split(df, test_size=1000, stratify=df["left"], random_state=0)
X = prepare(new)
assert "left" not in X.columns, "the answer is among the columns"
swapped = prepare(new.assign(cancellation_call=1 - new["cancellation_call"]))
assert X.equals(swapped), "a column that is known too late still influences your table"
assert all(np.issubdtype(t, np.number) or t == bool for t in X.dtypes), "turn words into numbers"
model = train(known)
auc = roc_auc_score(new["left"], model.predict_proba(prepare(new))[:, 1])
assert auc > 0.82, f"AUC {auc:.3f}, aim for more than 0.82"
chosen = np.asarray(whom_to_call(model, new, 100))
assert len(set(chosen.tolist())) == 100, "choose 100 different customers"
left = new["left"].to_numpy()
assert abs(lift(np.array([1, 0, 0, 0]), np.array([0])) - 4) < 1e-9, "check the lift"
value = lift(left, chosen)
assert value > 4, f"lift {value:.1f}, aim for more than 4"
print(f"All tests passed. AUC {auc:.3f}. Among 100 calls, {left[chosen].sum()} reach someone who would leave, lift {value:.1f}")
```

## Hints

::: hint Which column is the trap?
Try `df.groupby("cancellation_call")["left"].mean()`. Nobody calls about cancelling and then stays.
:::
::: hint How do I describe the change in use?
`(customers["gb_this_month"] + 1) / (customers["gb_month_before"] + 1)`. The added 1 prevents a division by zero.
:::
::: hint How do I turn the words into numbers?
`pd.get_dummies(table, columns=["contract", "pays_automatically"])` makes one column per word. Careful: if a word is missing in new data, its column is missing too. `(customers["contract"] == "monthly").astype(int)` is safer.
:::
::: hint My AUC is around 0.80
The default trees are too large for data with this much chance in it. Try `max_leaf_nodes=4` and `learning_rate=0.08`.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/churn.csv"

def prepare(customers):
    table = customers[["months_with_us", "speed", "monthly_bill", "faults_90_days", "calls_90_days"]].copy()
    table["change"] = (customers["gb_this_month"] + 1) / (customers["gb_month_before"] + 1)
    table["monthly"] = (customers["contract"] == "monthly").astype(int)
    table["two_years"] = (customers["contract"] == "two years").astype(int)
    table["automatic"] = (customers["pays_automatically"] == "yes").astype(int)
    return table

def train(customers):
    model = HistGradientBoostingClassifier(max_leaf_nodes=4, learning_rate=0.08, random_state=0)
    return model.fit(prepare(customers), customers["left"])

def whom_to_call(model, customers, k=100):
    return np.argsort(-model.predict_proba(prepare(customers))[:, 1])[:k]

def lift(left, chosen):
    left = np.asarray(left)
    return left[chosen].mean() / left.mean()

df = pd.read_csv(URL)
known, new = train_test_split(df, test_size=1000, stratify=df["left"], random_state=0)
model = train(known)
reasons = permutation_importance(model, prepare(new), new["left"], scoring="roc_auc", n_repeats=20, random_state=0)
print(pd.Series(reasons.importances_mean, prepare(new).columns).sort_values(ascending=False).round(3).to_string())
```

```output
change            0.152
months_with_us    0.052
monthly           0.020
two_years         0.019
monthly_bill      0.014
faults_90_days    0.003
calls_90_days     0.000
speed            -0.000
automatic        -0.002
```
:::

## Common mistakes

- **Celebrating an AUC of 0.98.** When a result is too good, look for a leak first.
- **Stopping at the AUC.** The company makes 100 calls. Only the first 100 places of your list matter.
- **Believing that a call helps everybody.** Some leave anyway, some would have stayed. The best customers to call are those whom a call can *persuade*. To find them you need an experiment in which a random part is not called.

## Take it further

- Compute the expected profit of calling the first $k$ customers for every $k$, with the numbers from above. Where is the best place to stop?
- Repair the chances with [Platt scaling](#/learn/calibration) before you put them into that calculation. How much do they change?
- Compare with a rule that needs no model: call the newest customers with a monthly contract. How many leavers does it reach?
