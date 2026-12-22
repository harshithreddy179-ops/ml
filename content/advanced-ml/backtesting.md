## What are we learning?

How to test a forecast as if you were living in the past: you stand at some day, use only what was known then, look ahead, and compare. This is called [[backtesting]].

After this lesson you can:

- explain why shuffling a time series makes every model look brilliant,
- run a backtest with several starting points,
- judge a forecast against a simple rule, with one number that everyone understands.

## Why does it matter?

A colleague shows you a sales forecast that is off by only 1%. You buy stock for a million. A month later the forecast is off by 20%, and nobody understands why.

Very often the reason is the test. If the model was allowed to see Wednesday while it was asked about Tuesday, the task was easy. In real life, Wednesday has not happened yet.

## The idea in plain words

For ordinary tables you shuffle the rows and set some aside. With time this is cheating. Shuffling puts days from *after* the test day into the training data. The model only needs to look left and right of the gap and fill it in. That is not a forecast. It is reading tomorrow’s newspaper.

The honest test copies real life:

1. Choose a day in the past and pretend that it is today.
2. Train with everything *before* it, and nothing else.
3. Forecast the next days, as many as you need in practice.
4. Compare with what really happened. Write down the miss.
5. Move “today” forward and repeat.

Then compare with a rule that costs nothing: *“next week will be like last week”*. If your model cannot beat it, you do not need the model.

::: analogy A trainee driver
You do not test a driver by asking which way the car should have gone, with the whole road visible in the mirror. You sit beside them, look through the windscreen, and see how they handle a road they have not driven yet.
:::

::: check You backtest at 20 different days, and the model wins on 12 of them. Are you convinced?
Not really. A coin would win on about 10. Look at the size of the misses too, and at *when* it loses. A model that is slightly better on normal days and terrible in the festival week may be the worse choice.
:::

## See it happen

@lab backtest {"series":"co2"}

1. Press **Walk through time**. The dashed line is “today”. Everything to the right of it is unknown to the method.
2. Press the other forecasters below. Which one wins on this series?
3. Compare the winner’s average miss with the number **With a shuffled split instead**. That is how good you would *believe* you are.
4. Switch the series to **Random walk**. Does any clever method beat “the last value”?

## The mathematics

The easiest measure is the [[mean-absolute-error|mean absolute error]], the average miss in the units of the series:

$$
\text{MAE} = \frac1h\sum_{k=1}^{h}\big|\,y_{t+k} - \hat y_{t+k}\,\big|
$$

::: symbols
$t$ | t | the pretended “today”
$h$ | h | the horizon: how many steps you look ahead
$y_{t+k}$ | y t plus k | what really happened, $k$ steps later
$\hat y_{t+k}$ | y hat t plus k | what the model had said
:::

A miss of 18 items says little to somebody who does not know the shop. So divide by the miss of the simple rule. This gives a *scaled* error, called [[mase|MASE]]:

$$
\text{MASE} = \frac{\text{MAE of the model}}{\text{MAE of the seasonal naive rule}}
$$

::: symbols
$\text{MASE}$ | the scaled error | below 1: better than the simple rule. Above 1: worse, and not worth using
seasonal naive | same time last season | the simple rule: next Monday will be like last Monday
:::

In the original definition, the lower number is computed on the training data. We use the same test days for both, which is easier to read.

::: note Why not percentages?
“Off by 10%” sounds clear, but it breaks when the real value is near zero, and it punishes forecasts that are too high more than those that are too low. If you sell 1 and forecast 3, the miss is 200%. If you sell 3 and forecast 1, it is 67%.
:::

## A worked example

The shop sold 200, 240 and 260 on three days. The model said 210, 230 and 250. The same weekdays in the week before had been 190, 200 and 300.

- Model: misses of 10, 10 and 10, so $\text{MAE} = 10$.
- Simple rule: misses of 10, 40 and 40, so $\text{MAE} = 30$.
- $\text{MASE} = 10/30 = 0.33$. The model makes a third of the mistakes of the simple rule.

## Build it from scratch

A forecaster is a function that receives the past and a horizon. That is all we need for a fair contest.

```python Four simple rules, 26 starting points
import numpy as np
import pandas as pd

sales = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/sales.csv")["sales"].to_numpy(float)

def last_value(past, h):
    return np.repeat(past[-1], h)

def average(past, h):
    return np.repeat(past[-28:].mean(), h)

def last_week(past, h):                          # the seasonal naive rule
    return np.tile(past[-7:], h // 7 + 1)[:h]

def four_weeks(past, h):                         # the average of the last four Mondays, Tuesdays, ...
    return np.tile(past[-28:].reshape(4, 7).mean(axis=0), h // 7 + 1)[:h]

h, stops = 14, 26
starts = range(len(sales) - stops * h, len(sales), h)
misses = {}
for rule in [last_value, average, last_week, four_weeks]:
    misses[rule.__name__] = np.array([
        np.mean(np.abs(rule(sales[:today], h) - sales[today:today + h])) for today in starts])

naive = misses["last_week"]
for name, m in misses.items():
    print(f"{name:10}  miss {m.mean():.1f}  MASE {m.mean() / naive.mean():.2f}  "
          f"beats last week {np.sum(m < naive):2} times of {stops}")
```

```output
last_value  miss 39.7  MASE 1.65  beats last week  2 times of 26
average     miss 31.7  MASE 1.32  beats last week  3 times of 26
last_week   miss 24.1  MASE 1.00  beats last week  0 times of 26
four_weeks  miss 19.4  MASE 0.81  beats last week 20 times of 26
```

::: lines
def last_value … return np.tile(past[-28:] | Four rules without any training. They get the past and nothing else, so they cannot cheat
h, stops = … starts = | Look 14 days ahead, from 26 starting points. Together they cover the last year
sales[:today] | The past: everything before “today”
sales[today:today + h] | The truth, which only the judge may see
naive = … print | Each rule compared with the seasonal naive one
:::

Averaging the last four weeks removes some of the noise and keeps the weekly pattern. A rule with no training at all is 19% better than the usual benchmark. A model with a hundred trees has to beat *this*, not just the worst rule in the list.

## The same thing with a library

First the trap. The same forest on the same carbon dioxide series, once judged with shuffled folds and once in the order of time.

```python Reading tomorrow’s newspaper
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

y = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/co2.csv")["co2"].to_numpy()
t = np.arange(len(y))
X = np.column_stack([t, t % 12])                 # number of the month, and month of the year

forest = RandomForestRegressor(200, random_state=0)
for name, folds in [("shuffled", KFold(5, shuffle=True, random_state=0)),
                    ("in order of time", TimeSeriesSplit(5, test_size=36))]:
    miss = -cross_val_score(forest, X, y, cv=folds, scoring="neg_mean_absolute_error")
    print(f"{name:17} miss {miss.mean():.2f}  folds {miss.round(1).tolist()}")
```

```output
shuffled          miss 0.67  folds [0.7, 0.8, 0.6, 0.6, 0.7]
in order of time  miss 2.87  folds [3.7, 2.2, 2.5, 3.1, 2.9]
```

::: lines
X = | A simple table: which month is it since the beginning, and which month of the year?
KFold(5, shuffle=True | The usual cross-validation, with the rows shuffled
TimeSeriesSplit(5, test_size=36) | Five tests of 36 months each. The training data always end before the test begins
miss = | scikit-learn makes every score “higher is better”, so errors come with a minus sign
:::

The shuffled test makes the forest look more than four times as good as it is. It never learned to forecast at all. It can only repeat levels it has already seen, and the future of this series lies above all of them.

Now a serious method in the same contest as the rules above. [[exponential-smoothing|Exponential smoothing]] keeps a level, a slope and a season, and updates all three with every new day.

```python Exponential smoothing against the simple rule
import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

sales = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/sales.csv")["sales"].to_numpy(float)

model, rule = [], []
for today in range(len(sales) - 26 * 14, len(sales), 14):
    past, truth = sales[:today], sales[today:today + 14]
    fit = ETSModel(past, error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit(disp=0)
    model.append(np.mean(np.abs(fit.forecast(14) - truth)))
    rule.append(np.mean(np.abs(np.tile(past[-28:].reshape(4, 7).mean(axis=0), 2) - truth)))

print(f"exponential smoothing {np.mean(model):.1f}, average of four weeks {np.mean(rule):.1f}")
print(f"the model wins {np.sum(np.array(model) < np.array(rule))} times of 26")
```

```output
exponential smoothing 20.9, average of four weeks 19.4
the model wins 13 times of 26
```

::: lines
for today … past, truth = | The same 26 starting points as before
fit = | Level, damped slope and a season of 7 days. Trained again from scratch at every stop
model.append … rule.append | The miss of the model and of the best simple rule, on the same 14 days
:::

A respected method, trained 26 times, does no better than the average of four weeks. Results like this are common, and only a backtest reveals them. It does not mean that nothing can be gained. The large misses come from adverts and festivals, and no rule that looks only at past sales can know about those. The [next lesson](#/learn/forecasting-with-features) tells the model about them.

## Common mistakes

::: mistake Leaks that survive the right split
Splitting by time is not enough. Scaling with the average of *all* years, filling gaps with the *next* value, or using the weather that was *measured* on the day instead of the weather *forecast* of the day before, all bring the future back in. For every number ask: could I have written it down on that morning?
:::

- **Testing on one period only.** One quiet month proves nothing. Take several starting points, with at least one difficult period.
- **Testing a different horizon than you need.** If orders must be placed three weeks ahead, test three weeks ahead.
- **Forgetting the delay.** Yesterday’s sales may only arrive tomorrow. Leave a gap between training and test that is as long as the real delay.

## Try it yourself

```exercise
{"id":"mase","level":1,"q":"Over a year of tests, a model has an average miss of 12. Repeating last week has an average miss of 16. What is the MASE?","answer":0.75,"tolerance":0.001,"slips":[{"value":1.333,"say":"Turn it around: the model goes on top."},{"value":4,"say":"That is the difference. MASE is a ratio."}],"hints":["$12 / 16$."],"solution":["$12/16 = 0.75$. The model makes a quarter less error than the simple rule."]}
```

```exercise
{"id":"stops","level":2,"q":"You have 3 years of daily data, 1,095 days. The first 730 days are always used for training. Each test looks 7 days ahead, and “today” moves forward by 7 days. How many complete tests are possible?","answer":52,"tolerance":0.01,"slips":[{"value":365,"say":"That would be one test per day. “Today” moves in steps of a week."},{"value":53,"say":"365 divided by 7 is 52.1. The last bit is not a complete week."}],"hints":["365 days are left for testing.","$365 / 7 = 52.1$."],"solution":["$1{,}095 - 730 = 365$ days, and $365 / 7 = 52.1$, so 52 complete tests."]}
```

```exercise
{"id":"best","level":3,"q":"Sales on four days: 100, 150, 100, 150, and the pattern of two days repeats exactly. A forecaster always says the overall average. What is its MASE against the rule “same as two days ago” if the rule misses by 5 on average, because of a little noise?","answer":5,"tolerance":0.01,"slips":[{"value":25,"say":"That is the MAE of the average. Divide it by the miss of the rule."},{"value":0.2,"say":"The model goes on top, the rule below."}],"hints":["The average is 125.","It misses by 25 every day."],"solution":["The MAE of the average is 25, and $25 / 5 = 5$.","Five times worse than a rule that costs nothing. Ignoring a season is expensive."]}
```

**A larger challenge.** Write a fifth rule for the first program: last week’s pattern, shifted by the growth between the last four weeks and the four before. Does it beat `four_weeks`?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why is shuffled cross-validation wrong for a forecast?","options":[
  {"t":"The model is trained on days that come after the days it is tested on","ok":true,"why":"It fills a gap between known neighbours. In real life the neighbour on the right does not exist yet."},
  {"t":"Shuffling destroys the season","why":"Columns such as the month survive shuffling. The problem is knowledge from the future."},
  {"t":"There is too little data for five folds","why":"It would be wrong with a million days as well."}]},
 {"id":"q2","q":"A new model has a MASE of 1.1. What do you tell the shop?","options":[
  {"t":"It is 10% more accurate than the simple rule","why":"The scaled error is an error. Above 1 means worse."},
  {"t":"It is 110% accurate","why":"MASE is not an accuracy."},
  {"t":"Repeating last week is better, so do not use this model yet","ok":true,"why":"It makes 10% more error than a rule that costs nothing."}]},
 {"id":"q3","q":"Your model uses today’s temperature to predict today’s ice cream sales, and forecasts are needed a week ahead. What is wrong?","options":[
  {"t":"Temperature has nothing to do with ice cream","why":"It has a lot to do with it."},
  {"t":"A week ahead you only have a weather forecast, not the real temperature","ok":true,"why":"Test with the forecasts as they were issued at the time, including their mistakes."},
  {"t":"The model needs the temperature in Kelvin","why":"The unit does not matter."}]}
]
```

## Summary

- Test forecasts in the order of time: train on the past, judge on what followed, move on, repeat.
- Shuffling lets the model read the future and can make it look many times better than it is.
- Compare with a simple rule on the same days. MASE below 1 means you beat it.
- Use many starting points and the horizon that you need in practice.

Next: [give the model more than the past sales](#/learn/forecasting-with-features).

## Further reading

- [Forecasting: Principles and Practice, evaluating forecasts](https://otexts.com/fpp3/toolbox.html), Hyndman and Athanasopoulos.
- [Another look at measures of forecast accuracy](https://robjhyndman.com/publications/another-look-at-measures-of-forecast-accuracy/), Hyndman and Koehler, 2006, where MASE was introduced.
- [scikit-learn: TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
