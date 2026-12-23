## The problem

You run the planning desk of a taxi app. About one booking in eight is cancelled, often when the driver is already on the way. Give every new booking an honest chance of being cancelled. With it you can do two things: ask risky customers to confirm, and know in the morning how many cancellations to expect.

Two columns of the table are filled in only *after* the ride. Use them, and your model will be brilliant on paper and helpless on the street.

## What you need

[Better columns](#/learn/crafting-features), [logistic regression](#/learn/logistic-regression), [honest chances](#/learn/calibration) and [testing on the future](#/learn/backtesting). About three hours.

## The data

6,000 invented bookings from 2 March to 10 May 2026 in [rides.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/rides.csv). We simulated them for this site. They do not come from a real company.

| Column | Meaning |
|---|---|
| `booked_at` | day and time of the booking |
| `distance_km` | length of the ride |
| `expected_wait_min` | minutes until the driver arrives, as shown to the customer |
| `fare` | the price shown |
| `payment` | cash, upi or card |
| `raining` | yes or no |
| `cancelled_of_last_20` | how many of the customer's last 20 bookings were cancelled |
| `minutes_driven` | length of the ride in minutes |
| `rating_given` | stars given by the customer |
| `cancelled` | 1 if the booking was cancelled. This is what you predict |

## What you will have at the end

A model that sees only what is known at the moment of booking, a test on two later weeks, and a daily plan: so many bookings, so many expected cancellations, and how far reality usually strays from that.

## Step by step

1. **Sort the columns.** For each one ask: do I know this when the booking comes in? Two columns fail. Look at `minutes_driven` for cancelled rides, and you will see what they would give away.
2. **Take the time apart.** Text such as `2026-03-02 08:15` is useless to a model. Hour, weekday and “is it rush hour?” are useful.
3. **Build columns that mean something.** The fare per kilometre shows whether the price was raised. The plain fare mostly shows the distance.
4. **Split by time.** Learn from everything before 27 April. Test on the two weeks after it. A random split would let the model learn from Tuesday to predict Monday.
5. **Train** a logistic regression with scaling and compare it with a lazy rival who says “13%” for every booking.
6. **Plan each day.** Add up the chances of all bookings of a day. That sum is the number of cancellations to expect.

::: check The model says 11 cancellations for Monday, and 14 happen. Was the model wrong?
Probably not. Even with perfect chances, reality scatters around the expected number, just as 20 coin tosses rarely give exactly 10 heads. The formula below says how much scatter is normal.
:::

## The mathematics

If booking $i$ is cancelled with the chance $p_i$, the expected number for the day is a plain sum, and the usual distance from it is a root:

$$
E = \sum_i p_i \qquad s = \sqrt{\sum_i p_i\,(1 - p_i)}
$$

::: symbols
$p_i$ | p i | the chance that booking number $i$ is cancelled
$E$ | E | how many cancellations to expect on that day
$s$ | s | the usual distance between plan and reality
$\sum_i$ | sum over i | add up over all bookings of the day
:::

With 87 bookings of 12.6% each, that is $E = 11$ and $s = 3.1$. So 8 or 14 cancellations are a perfectly ordinary day.

To compare two sets of chances, use the [[brier-score|Brier score]], the average of $(p_i - y_i)^2$, where $y_i$ is 1 for a cancelled booking and 0 otherwise. Smaller is better.

## Starter code

```starter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/rides.csv"

def prepare(rides):
    """Numbers only, and only what is known when the booking comes in."""
    # your code
    return rides[["distance_km", "fare", "minutes_driven"]]

def split(rides, day="2026-04-27"):
    """Return two tables: the bookings before that day, and all others."""
    # your code
    return rides[:3000], rides[3000:]

def train(rides):
    model = make_pipeline(StandardScaler(), LogisticRegression())
    return model.fit(prepare(rides), rides["cancelled"])

def plan(rides, chance):
    """One row per day with the columns bookings, expected and usual_miss."""
    # your code
    return pd.DataFrame()
```

```tests
from sklearn.metrics import roc_auc_score
df = pd.read_csv(URL)
past, future = split(df)
assert len(past) + len(future) == len(df), "every booking belongs to exactly one part"
assert past["booked_at"].max() < "2026-04-27" <= future["booked_at"].min(), "split by time"
X = prepare(future)
assert "cancelled" not in X.columns, "the answer is among the columns"
later = future.assign(minutes_driven=0, rating_given=1)
assert X.equals(prepare(later)), "something that is known only after the ride still changes your table"
assert len(X) == len(future) and not X.isna().any().any(), "keep every row and leave no gaps"
truth = future["cancelled"].to_numpy()
p = train(past).predict_proba(X)[:, 1]
auc = roc_auc_score(truth, p)
assert auc > 0.70, f"AUC {auc:.3f}, aim for more than 0.70"
lazy = np.mean((past["cancelled"].mean() - truth) ** 2)
score = np.mean((p - truth) ** 2)
assert score < 0.93 * lazy, f"Brier score {score:.4f}, the lazy rival has {lazy:.4f}"
days = plan(future, p)
assert len(days) == 14, "one row for each of the 14 days"
assert abs(days["expected"].sum() - p.sum()) < 1e-6, "the expected numbers must add up to the sum of all chances"
assert abs((days["usual_miss"] ** 2).sum() - (p * (1 - p)).sum()) < 1e-6, "check the second formula"
print(f"All tests passed. AUC {auc:.3f}, Brier score {score:.4f}, lazy rival {lazy:.4f}")
```

## Hints

::: hint How do I get the hour and the weekday?
`when = pd.to_datetime(rides["booked_at"])`, then `when.dt.hour` and `when.dt.day_of_week`. Monday is 0, Sunday is 6.
:::
::: hint How do I split by day?
The dates are written as year-month-day, so ordinary text comparison sorts them correctly: `rides["booked_at"] < day`.
:::
::: hint My AUC is below 0.70
Are `expected_wait_min` and `cancelled_of_last_20` in your table? Long waits and old habits explain most cancellations. Cash payers also cancel more often: `(rides["payment"] == "cash").astype(int)`.
:::
::: hint How do I add up per day?
Make a small table with the columns `day`, `p` and `spread`, where `spread` is `p * (1 - p)`, then use `groupby("day")`. Take the root *after* adding up.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/rides.csv"

def prepare(rides):
    when = pd.to_datetime(rides["booked_at"])
    rush = (when.dt.day_of_week < 5) & when.dt.hour.isin([8, 9, 17, 18, 19])
    return pd.DataFrame({
        "distance": rides["distance_km"],
        "wait": rides["expected_wait_min"],
        "fare_per_km": rides["fare"] / rides["distance_km"],
        "cash": (rides["payment"] == "cash").astype(int),
        "rain": (rides["raining"] == "yes").astype(int),
        "habit": rides["cancelled_of_last_20"],
        "rush": rush.astype(int)})

def split(rides, day="2026-04-27"):
    before = rides["booked_at"] < day
    return rides[before], rides[~before]

def train(rides):
    model = make_pipeline(StandardScaler(), LogisticRegression())
    return model.fit(prepare(rides), rides["cancelled"])

def plan(rides, chance):
    chance = np.asarray(chance)
    table = pd.DataFrame({"day": rides["booked_at"].str[:10].to_numpy(),
                          "p": chance, "spread": chance * (1 - chance)})
    days = table.groupby("day").agg(bookings=("p", "size"), expected=("p", "sum"), usual_miss=("spread", "sum"))
    days["usual_miss"] = np.sqrt(days["usual_miss"])
    return days

past, future = split(pd.read_csv(URL))
days = plan(future, train(past).predict_proba(prepare(future))[:, 1])
days["really"] = future.groupby(future["booked_at"].str[:10])["cancelled"].sum()
print(days.round(1).to_string())
miss = (days["really"] - days["expected"]).abs()
print("days within twice the usual miss:", (miss <= 2 * days["usual_miss"]).sum(), "of", len(days))
```

```output
            bookings  expected  usual_miss  really
day                                               
2026-04-27        83      10.6         2.9      18
2026-04-28        92      16.4         3.5      20
2026-04-29        85       9.3         2.7       8
2026-04-30        87      11.0         2.9       9
2026-05-01        86      14.6         3.3      10
2026-05-02       101      11.4         3.0      11
2026-05-03        96      10.0         2.8       7
2026-05-04        79      15.0         3.3      12
2026-05-05        87      15.3         3.4      13
2026-05-06        84      12.0         3.0      11
2026-05-07       101      11.5         3.1      10
2026-05-08        74      13.9         3.0      12
2026-05-09        74       8.1         2.6       5
2026-05-10        89       9.8         2.7       8
days within twice the usual miss: 13 of 14
```
:::

## Common mistakes

- **Using `minutes_driven`.** It is 0 for every cancelled ride, so it gives the answer away. At the moment of booking nobody knows it.
- **Splitting at random.** The score barely changes with this table, because our invented city does not change over the ten weeks. Real cities do, and then a random split hides it.
- **Reading a coefficient as a cause.** Cash payers cancel more often. That does not mean that forbidding cash would reduce cancellations. Perhaps other people would simply go elsewhere.
- **Punishing people for a number.** A high chance is a reason to ask kindly, not to refuse a ride.

## Take it further

- Draw a [reliability curve](#/learn/calibration) for the two test weeks. Are the chances honest?
- Asking a customer to confirm costs a little trust. Choose a cost for it and for a wasted trip, and compute the threshold.
- Try boosted trees. Do they beat the straight line here? If not, what does that say about the data?
