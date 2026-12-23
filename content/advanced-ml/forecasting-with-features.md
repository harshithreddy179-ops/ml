## What are we learning?

How to turn a series into an ordinary table, so that every model you already know can forecast. The trick is called [[lag-feature|lag features]]. At the end you will see where modern forecasting methods stand today.

After this lesson you can:

- build a table whose columns come from the past of the series,
- forecast many days ahead in two ways, and say what each of them costs,
- decide when a simple rule, a boosted model or a large pretrained model is worth trying.

## Why does it matter?

ARIMA and exponential smoothing look at one column: the past of the series itself. But the shop knows more. An advert is planned for Friday. There is a festival next week. It is December.

As soon as the series is a table, all of this fits in as further columns. That is how most sales forecasts in large companies are made.

## The idea in plain words

Take the day you want to predict as one row. The answer is the sales of that day. The columns are everything you knew **before** it: yesterday’s sales, the sales on the same weekday last week, the average of the last four weeks, the weekday, whether an advert is planned.

Slide along the series and write one such row for every day. Three years give about a thousand rows. This is an ordinary regression problem now.

::: analogy A diary with a margin
Imagine a diary with one line per day. In the margin next to each day you copy what you wrote the day before and a week before. Now every line can be read alone, even if someone tears the diary into single lines and shuffles them. The past travels with the line.
:::

**Looking further ahead** is harder, because on Monday you want Friday’s forecast, and the column “yesterday” would need Thursday, which you do not know yet. There are two ways out:

- **Step by step.** Predict Tuesday, pretend it is true, use it for Wednesday, and so on. One model for everything, but errors feed on themselves.
- **Direct.** Train one model per distance. The model for “five days ahead” only gets columns that are at least five days old.

::: check The column “sales of yesterday” is used in a model that must forecast 7 days ahead. What goes wrong?
In the test everything looks wonderful, because the table contains yesterday’s real sales for every day. In real use that number does not exist yet for days 2 to 7. The test measured a different task from the one you have.
:::

## See it happen

The orange bar is the day to predict. Tick columns and see which days the model may read.

@lab lags {}

1. Start with **Yesterday** only. The model is worse than repeating last week. Why? Think of a Monday.
2. Add **Same day last week**, then **Weekday**. What does the average miss do?
3. Add **Advert planned today**. This is the kind of knowledge that a pure time-series method never sees.

## The mathematics

A model $f$ maps the columns of one row to a forecast $h$ steps ahead:

$$
\hat y_{t+h} = f\big(y_t,\ y_{t-1},\ \dots,\ y_{t+h-7},\ \dots,\ z_{t+h}\big)
$$

::: symbols
$t$ | t | today, the last day that is known
$h$ | h | the horizon: how many days ahead
$y_t, y_{t-1}$ | y t, y t minus one | known values of the series. Only up to today, never later
$y_{t+h-7}$ | y t plus h minus 7 | the same weekday one week before the target day. It is known as long as $h \le 7$
$z_{t+h}$ | z t plus h | things about the target day that are known in advance: weekday, holiday, planned advert
:::

**Trees cannot climb.** A tree predicts an average of training values, so it never predicts anything above the largest value it has seen. If the shop grows, tree models fall behind. The cure is simple: let the model predict the *distance from the recent level* $\ell_t$, and add the level at the end.

$$
\hat y_{t+h} = \ell_t + f(\text{columns}), \qquad \ell_t = \text{average of the last 28 days}
$$

::: symbols
$\ell_t$ | l t | the recent level, known today. It climbs along with the shop
$f(\text{columns})$ | f of the columns | how far the target day lies above or below that level
:::

## A worked example

Sales of the last eight days: 200, 210, 220, 230, 300, 320, 280, and today, a Monday, 205. We want tomorrow, a Tuesday. An advert is planned.

| Column | Value |
|---|---|
| yesterday (from tomorrow’s point of view: today) | 205 |
| same weekday last week | 210 |
| weekday | Tuesday |
| advert planned | yes |

Suppose a linear model has learned: $10 + 0.3 \times \text{yesterday} + 0.65 \times \text{last week} + 40 \times \text{advert}$.

The forecast: $10 + 61.5 + 136.5 + 40 = 248$. Without the advert it would be 208.

## Build it from scratch

A linear regression on three columns, tested over a whole year. First one day ahead, then 14 days step by step.

```python A series becomes a table
import numpy as np
import pandas as pd

shop = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/sales.csv")
sales, advert = shop["sales"].to_numpy(float), shop["advert"].to_numpy()

def usual(past):                                 # average of the last four days with this weekday
    return np.mean(past[[-7, -14, -21, -28]])

def row(past, t):                                # what is known on the morning of day t
    return [1, usual(past), past[-1] - usual(past[:-1]), advert[t]]

first = len(sales) - 364                         # the last year is for testing
X = np.array([row(sales[:t], t) for t in range(29, first)])
w = np.linalg.lstsq(X, sales[29:first], rcond=None)[0]
print("weights: usual {:.2f}, yesterday's surprise {:.2f}, advert {:+.0f}".format(*w[1:]))

near = [abs(w @ row(sales[:t], t) - sales[t]) for t in range(first, len(sales))]
simple = [abs(usual(sales[:t]) - sales[t]) for t in range(first, len(sales))]
print(f"one day ahead:   model {np.mean(near):.1f}, four-week average {np.mean(simple):.1f}")

far, simple = [], []
for today in range(first, len(sales), 14):
    known = sales[:today]
    for k in range(14):                          # use each forecast as if it were true
        known = np.append(known, w @ row(known, today + k))
    truth = sales[today:today + 14]
    far.append(np.mean(np.abs(known[today:] - truth)))
    pattern = sales[today - 28:today].reshape(4, 7).mean(axis=0)
    simple.append(np.mean(np.abs(np.tile(pattern, 2) - truth)))
print(f"1 to 14 days:    model {np.mean(far):.1f}, four-week average {np.mean(simple):.1f}")
```

```output
weights: usual 0.90, yesterday's surprise 0.53, advert +42
one day ahead:   model 15.5, four-week average 18.8
1 to 14 days:    model 19.6, four-week average 19.4
```

::: lines
def usual … return np.mean | A calm guess for any weekday: the average of its last four appearances
def row … return [1, | The columns of one row: a constant, the usual value, how far *yesterday* was off its own usual value, and the advert of the day itself, which is planned in advance
X = … w = | One row per day before the test year. Least squares finds the weights
near = | One day ahead: the real yesterday is known each time
for k in range(14) … known = | Fourteen days ahead: append each forecast and let the next one read it as if it had happened
pattern = … simple.append | The best simple rule from the last lesson, on the same days
:::

One day ahead the table wins clearly. Yesterday’s surprise carries over by half, and an advert is worth about 42 items. But 14 days ahead nothing is left of this advantage. Yesterday’s surprise has faded, and the model feeds on its own guesses.

## The same thing with a library

Now the direct way, with a boosted model for each distance. We train every model twice: once on the sales themselves, once on the distance from the recent level.

```python One model per distance, and the trick with the level
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

shop = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/sales.csv",
                   parse_dates=["day"], index_col="day")
sales, test_year = shop["sales"].astype(float), shop.index[-365:]

def table(h):                                    # only values that are at least h days old
    weeks = 7 * int(np.ceil(h / 7))
    X = pd.DataFrame({"usual": sum(sales.shift(weeks + 7 * j) for j in range(4)) / 4})
    for k in range(h, h + 7):
        X[f"{k} days ago"] = sales.shift(k)
    return X, sales.shift(h).rolling(28).mean()  # the columns, and the recent level

def add_known(X):                                # known in advance for any day
    return X.assign(advert=shop["advert"], weekday=X.index.day_of_week, day_of_year=X.index.day_of_year)

print("days ahead  4 weeks  sales directly  distance from level")
for h in [1, 7, 14, 28]:
    past, level = table(h)
    learn = level.dropna().index.difference(test_year)
    miss = []
    for minus in [level * 0, level]:
        X = add_known(past.sub(minus, axis=0))
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, random_state=0)
        model.fit(X.loc[learn], (sales - minus)[learn])
        forecast = model.predict(X.loc[test_year]) + minus[test_year]
        miss.append((forecast - sales[test_year]).abs().mean())
    simple = (past["usual"] - sales)[test_year].abs().mean()
    print(f"{h:10}{simple:9.1f}{miss[0]:16.1f}{miss[1]:21.1f}")
```

```output
days ahead  4 weeks  sales directly  distance from level
         1     18.8            16.1                 13.6
         7     18.8            22.4                 16.5
        14     19.3            22.0                 16.4
        28     21.7            24.3                 17.0
```

::: lines
def table … weeks = | `shift(h)` moves the series down by $h$ rows, so each row sees the value from $h$ days ago. `weeks` rounds up to whole weeks, so that the weekday matches
return X, sales.shift | The level is the average of 28 days, and it too ends $h$ days before the target
def add_known … return X.assign | The calendar and the advert plan. These may be used for any distance
learn = | All days before the test year that have a complete row
for minus in | First subtract nothing, then subtract the level from the answer and from all past values
forecast = | Add the level again at the end
simple = | The rule to beat
:::

Look at the middle column. Two weeks ahead, the powerful model is worse than a rule from primary school, because the shop has grown beyond anything the trees have seen. One subtraction repairs it, and now it wins at every distance. Thinking about what a model *cannot* do was worth more than any tuning.

**Where do modern methods stand?**

| Approach | The idea | When to try it |
|---|---|---|
| Simple rules, exponential smoothing, ARIMA | one small model per series | few series, or as the rule to beat |
| [[global-model|Global models]] | *one* model learns from thousands of related series at once | many products, shops or sensors |
| Pretrained models, such as Chronos-2 or TimesFM | trained in advance on huge collections, forecast your series without any training | a quick strong start, or very short histories |

In the M5 competition of 2020, with real sales data from a large retailer, the winning entry combined many boosted models like the one above, trained across products. Just as telling: only 7.5% of the teams managed to beat a simple benchmark of exponential smoothing.

The pretrained models are the new arrivals. They do for forecasting what [large language models](#/courses/m18) do for text. How good are they? A study from October 2026 compared one of the strongest with classical methods on 7,200 simulated series and concluded that “neither family dominates”. The pretrained model never failed badly. With four or more full seasons of history, an automatic ARIMA was 21 to 24% more accurate on series that follow a seasonal ARIMA pattern. This field moves fast, so test on your own data, with a [backtest](#/learn/backtesting).

## Common mistakes

::: mistake One table for all distances
The table for “tomorrow” contains yesterday’s sales. If you use it to report how well you forecast a month ahead, the result is fantasy. Every column must be at least $h$ days old, or known in advance.
:::

- **Averages that include the target.** `rolling(28).mean()` contains the current day. Shift first, then average.
- **Letting trees face a growing series.** Predict the distance from the recent level, or the change in percent.
- **Using measured weather.** You will only have a forecast of it. Train with forecasts, if you can get them.
- **Adding thirty lags at once.** Neighbouring lags say nearly the same thing. A few well-chosen averages often do better.

## Try it yourself

```exercise
{"id":"apply","level":1,"q":"A model says: $20 + 0.4 \\times \\text{yesterday} + 0.5 \\times \\text{last week} + 30 \\times \\text{advert}$. Yesterday 200 were sold, on the same day last week 180, and no advert is planned. What is the forecast?","answer":190,"tolerance":0.01,"slips":[{"value":220,"say":"No advert is planned, so that column is 0."},{"value":170,"say":"Do not forget the constant 20."}],"hints":["$20 + 80 + 90 + 0$."],"solution":["$20 + 0.4 \\times 200 + 0.5 \\times 180 + 0 = 20 + 80 + 90 = 190$."]}
```

```exercise
{"id":"lag","level":2,"q":"You forecast 10 days ahead and want a column “same weekday, most recent week that is known”. How many days before the *target day* does it lie?","answer":14,"tolerance":0.01,"slips":[{"value":7,"say":"Seven days before the target lies in the future: today is ten days before it."},{"value":10,"say":"That is today, which is a different weekday."}],"hints":["It must be a multiple of 7.","And at least 10."],"solution":["The multiples of 7 are 7, 14, 21. The smallest that is at least 10 is 14."]}
```

```exercise
{"id":"level","level":3,"q":"In training, sales lay between 100 and 200. Today’s 28-day level is 260. A tree model for the *distance from the level* has seen distances between −40 and +60. What is the largest forecast it can make?","answer":320,"tolerance":0.01,"slips":[{"value":200,"say":"That is the limit for a tree that predicts the sales themselves. Here the level is added at the end."},{"value":260,"say":"That is the level alone. Add the largest distance."}],"hints":["The tree part can be at most +60."],"solution":["$260 + 60 = 320$. A tree trained on the sales themselves could never say more than 200."]}
```

**A larger challenge.** In the library code, add a column that counts the days until the next festival (the dates are 2023-11-12, 2024-10-31, 2025-10-20, 2023-03-08, 2024-03-25 and 2025-03-14). How much does the miss shrink?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why may you shuffle the rows of a lag table for training?","options":[
  {"t":"Because time does not matter any more","why":"It still matters for testing. The test rows must come after the training rows."},
  {"t":"Because each row carries its own past in its columns","ok":true,"why":"The model reads one row at a time. For testing you still split by time."},
  {"t":"You may not, under any circumstances","why":"Within the training period the order of the rows does not matter to an ordinary regression model."}]},
 {"id":"q2","q":"You need forecasts for each of the next 28 days. What is an honest way to test?","options":[
  {"t":"Forecast one day ahead, 28 times, always with yesterday’s real value","why":"That tests a one-day forecast. In real use you do not have those values."},
  {"t":"Shuffle all days and set 28 aside","why":"Then the model has seen the days around them."},
  {"t":"Stand at a day, forecast all 28 with what is known then, compare, move on","ok":true,"why":"The test copies real use exactly."}]},
 {"id":"q3","q":"A shop with 5,000 products and two years of data each: what would you try after the simple rules?","options":[
  {"t":"One boosted model trained on all products together, with the product’s own columns","ok":true,"why":"Products teach each other about weekdays, adverts and seasons. New products profit most."},
  {"t":"5,000 separate neural networks","why":"Two years are little for one network, and nobody can look after 5,000 of them."},
  {"t":"Only the average of all products","why":"Products differ. An average hides exactly what the shop needs to know."}]}
]
```

## Summary

- Copy the past into columns, and any regression model can forecast.
- Every column must be known on the day the forecast is made.
- Step by step is simple but feeds on its own errors. Direct needs one model per distance.
- Trees cannot predict beyond what they have seen. Let them predict the distance from the recent level.
- Global and pretrained models are strong tools. A simple rule and a backtest decide whether they are worth it.

You have finished the module. Next come [recommendations](#/learn/collaborative-filtering): predicting what a person will like.

## Further reading

- [scikit-learn: Lagged features for time series forecasting](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html), a complete worked example.
- [Commentary on the M5 competition](https://pmc.ncbi.nlm.nih.gov/articles/PMC9232271), 2022, on what the winners did and what it means in practice.
- [Chronos-2](https://arxiv.org/abs/2510.15821), Ansari and others, 2025, a pretrained forecasting model, and [Foundation or Formula?](https://arxiv.org/abs/2610.00589), 2026, the comparison quoted above.
