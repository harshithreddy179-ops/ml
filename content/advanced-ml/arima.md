## What are we learning?

A classic family of forecasting models that needs nothing but the series itself. The name is [[arima|ARIMA]], and it hides three small ideas: echoes of old values, differences, and echoes of old surprises.

After this lesson you can:

- explain each letter and each number in a name such as ARIMA(1, 1, 1),
- build a forecast from an echo, step by step, with ordinary regression,
- read a forecast interval, and check whether it kept its promise.

## Why does it matter?

Often you have a single column of numbers and a date: monthly passengers, daily orders, hourly temperature. No other columns, and only a few hundred values. That is far too little for a large network. ARIMA needs a second to train, tells you how unsure it is, and is hard to beat on series like these.

It is also the common language of the field. Every book and every tool for time series assumes that you know these letters.

## The idea in plain words

After the last lesson a series stands still, and a little memory is left. ARIMA describes this memory with two kinds of echo.

**AR, the echo of the value.** If yesterday was far above normal, today is probably above normal too, but a little less. With an echo of 0.8, a value 10 above normal is followed by 8, then 6.4, then 5.1. The forecast slides back to normal. AR stands for *autoregression*: a [[linear-regression|regression]] of the series on its own past.

**MA, the echo of a surprise.** A festival brings unexpected guests today, and a few of them stay for one more night. The surprise has an echo tomorrow, and after that it is over.

**I, the differences.** If the series climbs, model the changes. At the end, add the changes up again to get back to real values. The I stands for *integrated*, which simply means “added up again”.

ARIMA(p, d, q) then says: $p$ echoes of values, $d$ times differenced, $q$ echoes of surprises.

::: analogy A call in the mountains
You shout, and the valley answers a little more quietly, then more quietly still. A strong echo carries for long, a weak one dies at once. Fitting an AR model means measuring how strong the echo of this valley is.
:::

::: check An AR model has an echo of 0.5. Today is 16 above the usual level. What does it expect in three days?
$16 \times 0.5 \times 0.5 \times 0.5 = 2$ above the usual level. Each step halves the distance. After a week the forecast is practically the usual level, and that is all an honest model can say so far ahead.
:::

## See it happen

@lab echo {}

1. Pull the **Echo of yesterday** from 0.8 down to 0. The series loses its waves, and the forecast becomes a flat line.
2. Press **Set the echo to 1**. Look at the band of doubt. What happens to it, and why?
3. Set the first echo to 0 and the second to 0.8. How many bars of the memory chart are left?

The memory chart tells you which letters you need:

@lab seasons {"series":"co2","view":"memory"}

4. Tick both boxes. Two clear bars are left: at 1 month and at 12 months. This is the signature of two echoes of surprises, one short and one yearly.

## The mathematics

An AR model with $p$ echoes:

$$
y_t = c + \phi_1 y_{t-1} + \phi_2 y_{t-2} + \dots + \phi_p y_{t-p} + \varepsilon_t
$$

::: symbols
$y_t$ | y t | the value at time $t$, after differencing if that was needed
$c$ | c | a constant. Together with the echoes it sets the usual level
$\phi_1, \dots, \phi_p$ | phi one to phi p | the strength of the echoes of the last $p$ values
$\varepsilon_t$ | epsilon t | the surprise at time $t$: what nobody could have known before
:::

An MA model with one echo of a surprise:

$$
y_t = c + \varepsilon_t + \theta_1\,\varepsilon_{t-1}
$$

::: symbols
$\theta_1$ | theta one | the share of yesterday’s surprise that is still felt today
$\varepsilon_{t-1}$ | epsilon t minus one | yesterday’s surprise
:::

**The usual level.** In an AR model with one echo, the series returns to $\mu = \frac{c}{1 - \phi_1}$. For $\phi_1 = 1$ this would divide by zero: there is no usual level any more, and the series is a [[random-walk|random walk]].

**The doubt.** One step ahead we may be wrong by one surprise. Two steps ahead by a new surprise plus the echo of the first, and so on. For one echo, the spread after $h$ steps is

$$
\sigma_h = \sigma\sqrt{1 + \phi_1^2 + \phi_1^4 + \dots + \phi_1^{2(h-1)}}
$$

::: symbols
$\sigma$ | sigma | the usual size of a single surprise
$\sigma_h$ | sigma h | the usual size of the miss when you look $h$ steps ahead
$h$ | h | the horizon, how far you look ahead
:::

A forecast without this band is only half a forecast.

**Seasons.** A seasonal model has a second set of three numbers, which work with whole seasons. ARIMA(0, 1, 1)(0, 1, 1)₁₂ means: difference to the last month and to the same month last year, one echo of the last surprise, and one of the surprise a year ago. This particular model is so useful that it has a nickname, the *airline model*.

## A worked example

An AR model with $c = 2$ and $\phi_1 = 0.6$. Today’s value is 9, and a usual surprise has size 1.

- Usual level: $2 / (1 - 0.6) = 5$.
- Tomorrow: $2 + 0.6 \times 9 = 7.4$.
- The day after: $2 + 0.6 \times 7.4 = 6.44$. Then $5.86$, always closer to 5.
- Doubt after one step: 1. After two: $\sqrt{1 + 0.36} = 1.17$. After many: $\sqrt{1/(1 - 0.36)} = 1.25$. The band grows, but not without end.

## Build it from scratch

We forecast three years of carbon dioxide. First subtract the same month of last year. This gives the *yearly growth*, which wobbles around a usual level. Then measure its echo with least squares.

```python An echo, measured and used
import numpy as np
import pandas as pd

y = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/co2.csv")["co2"].to_numpy()
known, future = y[:-36], y[-36:]                 # hide the last three years

growth = known[12:] - known[:-12]                # compared with the same month last year
X = np.column_stack([np.ones(len(growth) - 1), growth[:-1]])
(c, phi), *_ = np.linalg.lstsq(X, growth[1:], rcond=None)
surprise = np.std(growth[1:] - X @ [c, phi])
print(f"echo {phi:.2f}, usual growth {c / (1 - phi):.2f} per year, usual surprise {surprise:.2f}")

series, g = list(known), growth[-1]
for _ in range(36):
    g = c + phi * g                              # the growth slides back to its usual level
    series.append(series[-12] + g)               # undo the difference
forecast = np.array(series[-36:])

for h in [1, 12, 36]:
    print(f"{h:2} months ahead: forecast {forecast[h - 1]:.1f}, came true {future[h - 1]:.1f}")
same = np.tile(known[-12:], 3)
print(f"average miss {np.mean(np.abs(forecast - future)):.2f}")
print(f"repeating the last year misses by {np.mean(np.abs(same - future)):.2f}")
```

```output
echo 0.82, usual growth 1.32 per year, usual surprise 0.39
 1 months ahead: forecast 367.8, came true 368.1
12 months ahead: forecast 368.4, came true 367.9
36 months ahead: forecast 371.0, came true 371.0
average miss 0.37
repeating the last year misses by 2.87
```

::: lines
known, future = | The model may only see what lies before the hidden years
growth = | The seasonal difference. The season cancels, and the growth of one year is left
X = … (c, phi) | Ordinary least squares: today’s growth explained by last month’s growth. That is all an AR model is
surprise = | The size of what the echo could not explain
g = c + phi | One step of the forecast. It uses its own last answer as the next input
series.append | Add the growth to the value of a year earlier. This is the I in ARIMA
for h … print | Compare with the truth, near and far
same = … print(f"repeating | The free alternative: every month like the same month of the last known year
:::

One echo and one subtraction, and three years later the forecast is still less than half a unit off.

## The same thing with a library

`SARIMAX` handles all the letters and gives intervals. We compare our small model with the airline model, at three different moments in the past.

```python Two models, three moments, and their promises
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/co2.csv", parse_dates=["month"])
y = df.set_index("month")["co2"].asfreq("MS")

models = {"growth with one echo": dict(order=(1, 0, 0), seasonal_order=(0, 1, 0, 12), trend="c"),
          "airline model": dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))}
for back in [156, 96, 36]:
    known, future = y[:len(y) - back], y[len(y) - back:][:36]
    print(f"standing at the end of {known.index[-1].year}, looking three years ahead")
    for name, letters in models.items():
        ahead = SARIMAX(known, **letters).fit(disp=False).get_forecast(36)
        low, high = ahead.conf_int(alpha=0.1).to_numpy().T
        inside = np.mean((future > low) & (future < high))
        miss = np.mean(np.abs(ahead.predicted_mean - future))
        print(f"  {name:20}  miss {miss:.2f}, inside the 90% band: {inside:.0%}")
```

```output
standing at the end of 1988, looking three years ahead
  growth with one echo  miss 0.33, inside the 90% band: 100%
  airline model         miss 0.64, inside the 90% band: 100%
standing at the end of 1993, looking three years ahead
  growth with one echo  miss 1.29, inside the 90% band: 61%
  airline model         miss 1.10, inside the 90% band: 89%
standing at the end of 1998, looking three years ahead
  growth with one echo  miss 0.35, inside the 90% band: 100%
  airline model         miss 0.99, inside the 90% band: 94%
```

::: lines
models = | `order` is (p, d, q), `seasonal_order` is the same for whole seasons plus their length. `trend="c"` adds the constant
for back … known, future | Three starting points: 13, 8 and 3 years before the end of the data
ahead = | Fit on the known part and forecast 36 months
low, high = | `alpha=0.1` asks for bands that should contain 90% of the values
inside = … miss = | Two questions: how far off was it, and did the band keep its promise?
:::

Neither model wins everywhere. In the second round both missed more, and one band held only 61% of the values, because the growth of those years was unusual. Three rounds are few, and the 36 months within a round are not independent. How to test this properly is the subject of the [next lesson](#/learn/backtesting).

::: note How do people choose p, d and q?
Take differences until the series stands still: that is $d$. Then look at the memory chart. A sudden stop after $q$ bars suggests an MA part, a slow fade suggests an AR part. Or let a program try many combinations and compare their [[aic|AIC]], a score that rewards a good fit and charges for every extra parameter. Smaller is better. Compare it only between models with the same differences.
:::

## Common mistakes

::: mistake Expecting a detailed forecast far ahead
After a few steps the echoes are gone, and the forecast is just the usual level plus the season. That is not a weakness of the program. The series contains no more information. If someone sells you a wiggly curve for the next three years, ask where the wiggles come from.
:::

- **Leaving out the band.** Someone will plan with your single number as if it were a fact.
- **Trusting the band too much.** It assumes that the future behaves like the past. Real misses are often larger.
- **Using very old data.** Ten years ago the shop may have been a different shop.
- **Fitting six letters to 40 values.** Small models win on short series.

## Try it yourself

```exercise
{"id":"next","level":1,"q":"An AR model has $c = 3$ and $\\phi_1 = 0.5$. Today’s value is 10. What is the forecast for tomorrow?","answer":8,"tolerance":0.001,"slips":[{"value":5,"say":"Do not forget the constant."},{"value":6,"say":"That is the usual level, where the forecast ends up in the long run."}],"hints":["$3 + 0.5 \\times 10$."],"solution":["$3 + 5 = 8$. Between today’s 10 and the usual level $3/(1-0.5) = 6$."]}
```

```exercise
{"id":"undo","level":2,"q":"A model of the monthly *changes* predicts +2, +1.5 and +1 for the next three months. The last value of the series is 40. What is the forecast for the third month?","answer":44.5,"tolerance":0.001,"slips":[{"value":41,"say":"You added only the last change. All three happen one after the other."},{"value":1,"say":"That is the change. Add the changes to the last value."}],"hints":["Add the changes one after the other: 42, 43.5, ..."],"solution":["$40 + 2 + 1.5 + 1 = 44.5$. This adding up is the I in ARIMA."]}
```

```exercise
{"id":"doubt","level":3,"q":"A random walk has surprises of usual size 3. What is the usual size of the miss after 16 steps? Use the formula with $\\phi_1 = 1$.","answer":12,"tolerance":0.01,"slips":[{"value":48,"say":"Surprises partly cancel each other. The doubt grows with the square root of the steps."},{"value":3,"say":"That is one step ahead. Every step adds a new surprise."}],"hints":["With $\\phi_1 = 1$ the root becomes $\\sqrt{1 + 1 + \\dots + 1}$ with 16 ones."],"solution":["$3 \\times \\sqrt{16} = 12$.","For a full echo the band never stops growing. Four times the horizon means twice the doubt."]}
```

**A larger challenge.** In the from-scratch code, use two echoes: explain the growth with its last two values. Does the average miss become smaller? Try it for all three moments of the library example.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does the 1 in the middle of ARIMA(2, 1, 0) mean?","options":[
  {"t":"One echo of a surprise","why":"That is the last number, and it is 0 here."},
  {"t":"The model works with the changes from step to step instead of the values","ok":true,"why":"Differenced once. At the end the changes are added up again."},
  {"t":"It looks one step ahead","why":"The horizon is not part of the name."}]},
 {"id":"q2","q":"The forecast of an AR model becomes a flat line after some time. Why?","options":[
  {"t":"The echo of the last known values has faded, so only the usual level is left","ok":true,"why":"Nothing in the past says anything about that day any more. The flat line is honest."},
  {"t":"The program has a mistake","why":"This is exactly what the formula gives."},
  {"t":"The series will stop changing","why":"It will keep moving. But nobody can say in which direction, and the band shows that."}]},
 {"id":"q3","q":"Only 60% of the later values lay inside a 90% band. What is the best reading?","options":[
  {"t":"Everything is fine, since most values were inside","why":"The band promised 90%. It was too narrow."},
  {"t":"The model is useless","why":"Its middle line may still be better than any simple rule. Compare first."},
  {"t":"The model is too sure of itself, or the world changed","ok":true,"why":"Test it on more moments in the past. If it happens again and again, widen the band."}]}
]
```

## Summary

- AR is an echo of values, MA an echo of surprises, I means that differences were taken and added up again.
- Fitting an AR model is an ordinary regression of the series on its own past.
- The forecast returns to the usual level, while the doubt grows.
- Seasonal models add a second set of letters for whole seasons.
- Always give the band, and check later whether it held.

Next: how to find out whether a forecast [would really have worked](#/learn/backtesting).

## Further reading

- [Forecasting: Principles and Practice, ARIMA models](https://otexts.com/fpp3/arima.html), free online.
- [statsmodels: SARIMAX](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html), the reference with a link to worked examples.
- [Forecasting at Scale](https://peerj.com/preprints/3190/), Taylor and Letham, 2017, the paper behind Prophet, a popular alternative.
