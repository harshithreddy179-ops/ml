## What are we learning?

How to take a series of measurements apart into three pieces: where it is heading, what repeats, and what is left. And how to tell whether a series “stands still”, a question that decides which forecasting methods will work.

After this lesson you can:

- split a series into [[trend]], [[seasonality|season]] and rest, with nothing but averages,
- read an [[autocorrelation]] chart,
- decide whether a series is [[stationarity|stationary]], and make it so if it is not.

## Why does it matter?

Sales went up in December. Is the business growing, or is it simply December? If you cannot separate the two, you will celebrate every December and panic every January.

Time also breaks a rule that everything so far has relied on. We always assumed that rows are independent, so that we may shuffle them. Here, yesterday says something about today. This is a gift for forecasting, and a trap for careless testing.

## The idea in plain words

Most series can be described as a sum of three parts:

- **Trend:** the slow movement over a long time.
- **Season:** a pattern that repeats with a fixed length, such as the week for a shop or the year for the weather.
- **Rest:** whatever remains. Surprises, measurement errors, one-off events.

How do you find the trend when a season lies on top of it? Take the average over exactly **one whole season**. It contains every month once, so the ups and downs of the year cancel, and only the slow movement is left.

::: analogy A child on an escalator
A child jumps up and down on an escalator. The jumps are the season, the escalator is the trend. If you film the child and average over one complete jump, the jumping disappears and you see the escalator move.
:::

A series is called stationary if it always behaves in the same way: the same average, the same spread, the same memory, no matter which years you look at. A climbing series is not stationary. Many methods need a stationary series, because what they learned from the past would otherwise not hold in the future.

::: check You average a shop’s daily sales over 6 days instead of 7. Does the weekly pattern disappear?
No. In every window one weekday is missing, and a different one each time. The weekly pattern leaks into your trend as small waves. The window must be exactly one season long.
:::

## See it happen

These are real measurements: carbon dioxide in the air above Hawaii, month by month since 1959.

@lab seasons {"series":"co2"}

1. The upper panel is the sum of the other three. How large is the season compared with the rest?
2. Choose **Pure noise**. The method still prints a “season”. How can you see that it means nothing?
3. Go back to the carbon dioxide and choose **Memory and differences**. Tick both boxes. The climbing series now stands still.

## The mathematics

The value at time $t$ is a sum of three parts:

$$
y_t = T_t + S_t + R_t
$$

::: symbols
$y_t$ | y t | the measured value at time $t$
$T_t$ | T t | the trend: a centred average over one whole season
$S_t$ | S t | the season: how far this month usually lies above or below the trend
$R_t$ | R t | the rest, whatever is not explained by the other two
:::

If the swings grow along with the level, for example always 10% up in December, a product fits better than a sum. Then work with the logarithm of the series, which turns products into sums.

**Memory.** The autocorrelation at lag $k$ compares the series with itself, shifted by $k$ steps:

$$
r_k = \frac{\sum_{t=k+1}^{n}(y_t - \bar y)(y_{t-k} - \bar y)}{\sum_{t=1}^{n}(y_t - \bar y)^2}
$$

::: symbols
$r_k$ | r k | the memory after $k$ steps: 1 means perfectly alike, 0 means no connection
$y_{t-k}$ | y t minus k | the value $k$ steps earlier
$\bar y$ | y bar | the average of the whole series
$n$ | n | the number of measurements
:::

For a series without any memory, almost all $r_k$ lie between $-2/\sqrt n$ and $+2/\sqrt n$. Anything outside is worth a look.

**Standing still.** The simplest cure for a climb is [[differencing]]: use the change instead of the value.

$$
\Delta y_t = y_t - y_{t-1}
$$

For a season, subtract the value one season earlier, $y_t - y_{t-12}$ for monthly data.

## A worked example

Daily visitors with a season of 4 days, chosen short so that you can check it by hand: 10, 14, 8, 12, 14, 18, 12, 16.

- Average of days 1 to 4: $(10 + 14 + 8 + 12)/4 = 11$. Days 2 to 5: $(14 + 8 + 12 + 14)/4 = 12$. The centre of the first window lies between days 2 and 3, that of the second between days 3 and 4. So the trend on day 3 is $(11 + 12)/2 = 11.5$.
- On day 3 we measured 8. That is $8 - 11.5 = -3.5$ below the trend. With more data you would average this over all “third days”, and the result is the season of the third day.
- The difference to the same day in the last season: $14 - 10 = 4$, $18 - 14 = 4$, $12 - 8 = 4$, $16 - 12 = 4$. The season is gone and only a steady growth of 4 per round remains.

## Build it from scratch

Everything above in a few lines, for the real series.

```python Trend, season, rest and memory
import numpy as np
import pandas as pd

y = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/co2.csv")["co2"].to_numpy()
n, m = len(y), 12

weights = np.ones(m + 1) / m
weights[[0, -1]] /= 2                            # an even season needs half a month at each end
trend = np.full(n, np.nan)
for t in range(6, n - 6):
    trend[t] = weights @ y[t - 6:t + 7]

month = np.arange(n) % 12
season = np.array([np.nanmean((y - trend)[month == k]) for k in range(12)])
season -= season.mean()
rest = y - trend - season[month]

names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
for half in [slice(0, 6), slice(6, 12)]:          # two rows of six months
    print("  ".join(f"{a} {b:+.1f}" for a, b in zip(names[half], season[half].round(1) + 0.0)))
print(f"spread of the rest: {np.nanstd(rest):.2f}")

def memory(series, k):                           # autocorrelation at lag k
    d = series - series.mean()
    return np.sum(d[k:] * d[:len(d) - k]) / np.sum(d * d)

print("\nmemory after      1 month  12 months")
for name, s in [("the series", y), ("monthly change", np.diff(y)),
                ("both differences", np.diff(y[12:] - y[:-12]))]:
    print(f"{name:17} {memory(s, 1):+.2f}      {memory(s, 12):+.2f}")
```

```output
Jan +0.0  Feb +0.6  Mar +1.4  Apr +2.5  May +2.9  Jun +2.3
Jul +0.7  Aug -1.3  Sep -3.1  Oct -3.2  Nov -2.0  Dec -0.9
spread of the rest: 0.27

memory after      1 month  12 months
the series        +0.99      +0.93
monthly change    +0.71      +0.92
both differences  -0.29      -0.43
```

::: lines
n, m = | 516 months, and a season of 12
weights = … weights[[0, -1]] | Twelve months have no middle. So take thirteen, and count the first and the last only half
trend = … trend[t] | The centred average. Six months at each end have no trend, because their window would leave the data
month = … season -= | For each month of the year, the average distance from the trend, shifted so that the twelve add up to zero
rest = | What the other two parts do not explain
def memory … return | The formula for the autocorrelation
for name, s | Three versions of the series: as it is, after one difference, after the yearly difference and one more
:::

Plants in the northern hemisphere take up carbon dioxide in summer and release it in winter. That is the season: high in May, low in October. The rest is tiny, 0.27 against a season that swings by 6.

Now read the memory. The raw series is 0.99 and hardly fades: it is climbing. The monthly change still has 0.92 after 12 months, which is the season. After both differences only a small part is left.

## The same thing with a library

`STL` is the modern version. It lets the season change slowly over the years, which a fixed table of twelve numbers cannot do. The second tool is a test for standing still.

```python STL and the test of Dickey and Fuller
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/co2.csv", parse_dates=["month"])
y = df.set_index("month")["co2"].asfreq("MS")

parts = STL(y, robust=True).fit()
swing = parts.seasonal.groupby(y.index.year).agg(lambda s: s.max() - s.min())
growth = y.groupby(y.index.year).mean().diff()
for years in [(1960, 1969), (1970, 1979), (1980, 1989), (1990, 1999)]:
    print(f"{years[0]}s: +{growth.loc[years[0]:years[1]].mean():.1f} per year, season swings by {swing.loc[years[0]:years[1]].mean():.1f}")

print()
for name, s in [("the series", y), ("monthly change", y.diff()), ("both differences", y.diff(12).diff())]:
    print(f"{name:18} p-value {adfuller(s.dropna())[1]:.4f}")
```

```output
1960s: +0.9 per year, season swings by 5.7
1970s: +1.2 per year, season swings by 5.9
1980s: +1.6 per year, season swings by 6.4
1990s: +1.5 per year, season swings by 6.4

the series         p-value 0.9987
monthly change     p-value 0.0001
both differences   p-value 0.0000
```

::: lines
y = df.set_index | The months become the index. `asfreq("MS")` says: one value per month start, none missing
parts = | Trend, season and rest with STL. `robust=True` keeps single odd values from bending the curves
swing = … growth = | For every year: the distance between the highest and the lowest season value, and the growth of the yearly average
for years | Four decades side by side
adfuller | The test asks: could this series be a [[random-walk\|random walk]] that never returns? A small p-value says no
:::

Two findings. At the end the air fills up about two thirds faster than at the beginning, and the breathing of the forests has become a little deeper too. A fixed season would have hidden the second.

The test confirms what you saw: the raw series does not stand still, with a p-value close to 1. The differences do. Be careful with the middle line, though. The test looks only for a random walk. It does not notice a season, and the monthly changes clearly have one. Always look at the memory chart as well.

::: note How do I know the length of the season?
Usually from knowledge: 7 for days, 12 for months, 24 for hours. Some series have two at once, such as electricity with a daily and a weekly rhythm. The memory chart helps if you are unsure: it peaks at the season and its multiples.
:::

## Common mistakes

::: mistake Seeing a trend in a random walk
Add up coin tosses, and the curve climbs and falls for long stretches as if it had a purpose. Share prices look like this. Choose **Random walk** in the laboratory: the trend looks convincing and says nothing about tomorrow. If the *changes* have no memory, there is nothing to forecast but the last value.
:::

- **Taking differences too often.** One too many adds noise and a false memory of about −0.5 after one step. Stop as soon as the series stands still.
- **Ignoring missing days.** A gap shifts every later value, and the weekly pattern no longer lines up. Make the dates complete first.
- **Trusting the trend at the end.** The last half season has no centred average. Programs guess it, and it will change when new data arrive.

## Try it yourself

```exercise
{"id":"season","level":1,"q":"In July a shop sold 130 ice creams. The trend for July is 100, and the season for July is +25. How large is the rest?","answer":5,"tolerance":0.001,"slips":[{"value":30,"say":"You have only subtracted the trend. Subtract the season too."},{"value":55,"say":"The season has to be subtracted, not added."}],"hints":["$R = y - T - S$."],"solution":["$130 - 100 - 25 = 5$. Five more than an ordinary July."]}
```

```exercise
{"id":"diff","level":2,"q":"A series grows by exactly 3 per month and has a yearly season. What is $y_t - y_{t-12}$ in every month?","answer":36,"tolerance":0.001,"slips":[{"value":3,"say":"That is the growth in one month. Twelve months lie between the two values."},{"value":0,"say":"The season cancels, but the growth of a whole year remains."}],"hints":["Both values belong to the same month of the year, so the season cancels.","What remains is the growth of 12 months."],"solution":["$12 \\times 3 = 36$, the same number every month. A constant series stands still."]}
```

```exercise
{"id":"memory","level":3,"q":"Compute the autocorrelation at lag 1 for the series 1, 2, 3, 2, 2. Its average is 2.","answer":0,"tolerance":0.001,"slips":[{"value":1,"say":"Subtract the average before you multiply."},{"value":0.5,"say":"Mind the signs: the distances from the average are $-1, 0, 1, 0, 0$."}],"hints":["The distances from the average are $-1, 0, 1, 0, 0$.","Multiply each by its left neighbour and add: $0\\cdot(-1) + 1\\cdot 0 + 0\\cdot 1 + 0\\cdot 0$."],"solution":["Numerator: $0 + 0 + 0 + 0 = 0$. Denominator: $1 + 0 + 1 + 0 + 0 = 2$.","$r_1 = 0/2 = 0$: knowing one value says nothing about the next in this tiny series."]}
```

**A larger challenge.** Take `sales.csv` and use a season of 7. Plot the rest. The largest values belong to special days. Can you find out what they have in common?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why is the trend an average over exactly one season?","options":[
  {"t":"Because then every part of the season is counted once and cancels out","ok":true,"why":"What remains is the slow movement underneath."},
  {"t":"Because longer averages are too slow to compute","why":"Speed is no issue. A window of two seasons would work too, only smoother."},
  {"t":"Because the season is the longest pattern","why":"The trend is longer than the season."}]},
 {"id":"q2","q":"The memory chart fades very slowly from 1. What does this tell you?","options":[
  {"t":"The series is pure noise","why":"For noise the bars drop to about zero at once."},
  {"t":"The series wanders or climbs, so it is not stationary","ok":true,"why":"Neighbouring values are alike because the level hardly changes. Take differences."},
  {"t":"The series has a season of length 1","why":"A season shows as peaks at regular distances."}]},
 {"id":"q3","q":"Sales in December are 20% higher every year, and the shop grows. Which description fits best?","options":[
  {"t":"$T + S + R$ on the raw numbers","why":"The December bump grows with the shop, so a fixed amount does not fit."},
  {"t":"No season at all, because the bump changes its size","why":"It changes in units, but in percent it is constant."},
  {"t":"$T + S + R$ on the logarithm of the sales","ok":true,"why":"A constant percentage becomes a constant amount on the log scale."}]}
]
```

## Summary

- A series is trend plus season plus rest. The trend is an average over one whole season.
- Autocorrelation measures how much a value still says about later ones.
- A stationary series behaves the same at all times. Differences make many series stationary.
- A test helps, but look at the chart as well.
- Not every convincing curve has a cause. Check the changes for memory first.

What is left after these steps still has a little memory. The next lesson [turns it into a forecast](#/learn/arima).

## Further reading

- [Forecasting: Principles and Practice](https://otexts.com/fpp3/), Hyndman and Athanasopoulos, the standard textbook, free online. Chapters 2 and 3 cover this lesson.
- [Trends in Atmospheric Carbon Dioxide](https://gml.noaa.gov/ccgg/trends/), NOAA, where the measurements continue to this day.
- [statsmodels: Time series analysis](https://www.statsmodels.org/stable/tsa.html).
