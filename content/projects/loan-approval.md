## The problem

A small bank lends money. If a loan is repaid, the bank earns 12% of the amount. If it is not, the bank loses about 60% of it. Decide which of 1,000 new applications to accept, so that the bank earns as much as possible. Then check whether your rule treats people in two regions alike.

## What you need

[Better columns](#/learn/crafting-features), [logistic regression](#/learn/logistic-regression), [honest chances](#/learn/calibration) and [thresholds from costs](#/learn/imbalanced-data). About three hours.

## The data

3,000 invented loans in [loans.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/loans.csv). We simulated them for this site, so no real person is in here. About 12% were not paid back.

| Column | Meaning |
|---|---|
| `income` | income per month |
| `years_in_job` | years in the current job, with some gaps |
| `amount`, `months` | how much was borrowed, and for how long |
| `purpose` | vehicle, medical, education, business or home repair |
| `missed_payments` | payments missed in the past |
| `other_debt` | share of the income that already goes to other loans |
| `region` | north or south |
| `defaulted` | 1 if the loan was not paid back. This is what you predict |

## What you will have at the end

A model that gives honest chances, a rule that turns each chance into yes or no, the money that this rule earns compared with accepting everybody, and a short table on fairness.

## Step by step

1. **Look.** Load the table. What share defaulted? Is there a gap in any column? Which column *cannot* be used, because it is the answer?
2. **Set aside** 1,000 loans as the test. Everything you choose from now on uses only the other 2,000.
3. **Build columns** in `prepare`. The monthly payment as a share of the income is the most valuable one. Fill the gaps in `years_in_job`, and add a column that says that there was a gap.
4. **Train** a logistic regression with scaling. Check the AUC: with good columns it lands between 0.73 and 0.77.
5. **Check the chances.** Group the predictions and compare them with reality. Can the 10% be trusted?
6. **Decide.** Compute the threshold from gain and loss, and accept every loan below it. Compare the profit with accepting everybody.
7. **Check fairness.** For each region: how many are accepted, and how many people who *would* have paid back are refused?

::: check The column `region` is not used by the model. Is the rule automatically fair to both regions?
No. If people in one region earn less, the income carries that information along. Leaving out a column does not remove its traces. You have to measure the results for both groups.
:::

## The mathematics

For a loan of amount $A$ with a chance of default $p$, the expected profit is

$$
\text{profit} = (1 - p)\cdot g\cdot A \;-\; p\cdot l\cdot A
$$

::: symbols
$p$ | p | the chance that the loan is not paid back
$g$ | g | the gain per unit if it is repaid, here 0.12
$l$ | l | the loss per unit if it is not, here 0.60
$A$ | A | the amount of the loan
:::

Accept as long as this is positive. The amount cancels, and what remains is

$$
p < \frac{g}{g + l} = \frac{0.12}{0.72} = 0.167
$$

So refuse everyone above 16.7%. At exactly this border five out of six people would pay, and it is still a draw: a single default eats the gain of five good loans.

## Starter code

```starter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/loans.csv"

def prepare(loans):
    """Return a table of numbers for the model: no gaps, no answer, no region."""
    # your code
    return loans[["income", "amount"]]

def train(loans):
    """Return a model that was trained on the prepared table."""
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(prepare(loans), loans["defaulted"])

def accept(chance, gain=0.12, loss=0.60):
    """Return True for every loan that is worth the risk."""
    # your code
    return np.asarray(chance) < 0.5

def by_region(loans, accepted):
    """Table with one row per region and the columns accepted and good_refused."""
    # accepted: share of all loans that were accepted
    # good_refused: share of the loans that were paid back in the end, but would have been refused
    # your code
    return pd.DataFrame()
```

```tests
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
df = pd.read_csv(URL)
known, new = train_test_split(df, test_size=1000, stratify=df["defaulted"], random_state=0)
X = prepare(new)
assert not {"defaulted", "region"} & set(X.columns), "the answer or the region is among the columns"
assert not X.isna().any().any(), "there are still gaps"
assert len(X) == len(new), "keep every row"
p = train(known).predict_proba(prepare(new))[:, 1]
auc = roc_auc_score(new["defaulted"], p)
assert auc > 0.73, f"AUC {auc:.3f}, aim for more than 0.73. Think about payment and income"
assert list(accept([0.05, 0.15, 0.18, 0.6])) == [True, True, False, False], "check the threshold"
assert list(accept([0.3, 0.6], gain=1, loss=1)) == [True, False], "use the gain and the loss"
def profit(yes):
    return np.where(new["defaulted"] == 1, -0.6, 0.12)[yes] @ new["amount"].to_numpy()[yes]
yes = np.asarray(accept(p))
everybody = profit(np.ones(len(new), bool))
assert profit(yes) > 3 * everybody, "your rule should earn at least three times as much as accepting everybody"
table = by_region(new, yes)
north = new["region"] == "north"
assert abs(table.loc["north", "accepted"] - yes[north].mean()) < 1e-9
good = north & (new["defaulted"] == 0)
assert abs(table.loc["north", "good_refused"] - (~yes[good]).mean()) < 1e-9
print(f"All tests passed. AUC {auc:.3f}, accepted {yes.mean():.0%}")
print(f"profit {profit(yes):,.0f}, accepting everybody {everybody:,.0f}")
print(table.round(3))
```

## Hints

::: hint Which column should I build first?
`loans["amount"] / loans["months"] / loans["income"]`. A few values are extreme, so limit them: `.clip(upper=1.5)`.
:::
::: hint What do I do with the gaps?
`years = loans["years_in_job"]`. Use `years.fillna(4)` with a typical value, and keep `years.isna().astype(int)` as an extra column. In a serious project, compute the typical value from the training part only.
:::
::: hint My AUC is stuck near 0.70
Did you include `missed_payments` and `other_debt`? The logarithm of the income also helps, because the step from 20,000 to 40,000 matters more than from 120,000 to 140,000.
:::
::: hint How do I build the table by region?
Make a table with the columns `region`, `accepted` and `good`. For `good_refused`, keep only the rows that were paid back, then group.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/loans.csv"

def prepare(loans):
    years = loans["years_in_job"]
    return pd.DataFrame({
        "share": (loans["amount"] / loans["months"] / loans["income"]).clip(upper=1.5),
        "other_debt": loans["other_debt"],
        "missed": loans["missed_payments"].clip(upper=5),
        "years": years.fillna(4),
        "gap": years.isna().astype(int),
        "log_income": np.log(loans["income"])})

def train(loans):
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(prepare(loans), loans["defaulted"])

def accept(chance, gain=0.12, loss=0.60):
    return np.asarray(chance) < gain / (gain + loss)

def by_region(loans, accepted):
    t = pd.DataFrame({"region": loans["region"].to_numpy(), "accepted": np.asarray(accepted),
                      "good": loans["defaulted"].to_numpy() == 0})
    return pd.DataFrame({"accepted": t.groupby("region")["accepted"].mean(),
                         "good_refused": 1 - t[t["good"]].groupby("region")["accepted"].mean()})

df = pd.read_csv(URL)
known, new = train_test_split(df, test_size=1000, stratify=df["defaulted"], random_state=0)
p = train(known).predict_proba(prepare(new))[:, 1]
groups = pd.cut(p, [0, 0.05, 0.1, 0.167, 0.3, 1])
check = pd.DataFrame({"said": p, "came true": new["defaulted"].to_numpy()}).groupby(groups, observed=True)
print(check.mean().round(2))
```

```output
              said  came true
(0.0, 0.05]   0.04       0.03
(0.05, 0.1]   0.07       0.07
(0.1, 0.167]  0.13       0.11
(0.167, 0.3]  0.22       0.22
(0.3, 1.0]    0.50       0.50
```
:::

## Common mistakes

- **Using 0.5 as the threshold.** Then almost everybody is accepted, and the defaults eat the profit.
- **Judging by accuracy.** Refusing nobody is 88% accurate.
- **Forgetting who is missing.** Real banks only know what happened to loans they *granted*. The refused applicants are missing from the data, so a model trained on it has never seen the riskiest cases. Our invented table does not have this problem. Yours will.
- **Calling the rule fair because the region was left out.** Look at your table: do both regions lose the same share of good customers?

## Take it further

- Draw the profit for thresholds from 0 to 1. How flat is the top? A flat top means that small errors in $g$ and $l$ do not hurt much.
- Find two thresholds, one per region, that refuse equally many good payers. What does it cost? Is it allowed, and is it right? People disagree about this, and law differs between countries.
- Explain one refused application with [Shapley values](#/learn/shap), in three sentences that the applicant would understand.
