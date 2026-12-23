## What are we learning?

What to do when the same inputs suddenly have other answers, and how often a model should be trained again.

After this lesson you can:

- tell data drift and concept drift apart,
- replay a whole year and measure how a model would have done,
- choose how often to train and how far to look back,
- retrain safely, so that a new model is never worse than the old one.

## Why does it matter?

In 2011, a warm and dry Saturday in Washington meant about 5,000 rented bikes. In 2012, the same Saturday meant about 7,500. The weather was the same. The **meaning** of the weather had changed, because more people had joined. No check of the inputs can see that, and no model that was trained once can know it. Almost every model that deals with people has this problem: prices, tastes, tricks of criminals, words of the young.

## The idea in plain words

A model learns a rule: “for such inputs, expect this answer”. If the inputs change, but the rule stays true, that is data drift. If the **rule itself** changes, it is called [[concept-drift|concept drift]]. It can come suddenly (a new law), slowly (a service becomes popular), or again and again (every summer).

The cure is to learn again, from newer data. This is called [[retraining|retraining]]. It has two knobs:

- **How often?** The more often, the closer you stay to the present. But every training costs work, and each new model has to be checked.
- **How far back?** Old days teach the old rule. But if you take only the last few days, there are too few of them, and the model has perhaps never seen rain.

::: analogy The map of a growing town
You have a map from last year. The streets have not moved, but there are new ones every month. You can buy a new map every day, or never. And you should not draw the new map from what you saw in the last ten minutes only: then you know your own street perfectly, and nothing else.
:::

## See it happen

@lab retrain

1. Leave it on “Never again”, and look at the blue line. When does it begin to fall behind?
2. Train every month, on the last 60 days. Now watch how the blue line climbs in steps.
3. Train every day, but on the last 365 days. Why is this so much worse than you would think?

## The mathematics

A simple picture explains the second knob. Suppose the true answer grows by $g$ every day, and each day has a random part with the spread $\sigma$. You predict tomorrow with the mean of the last $k$ days. These days are on average $\frac{k+1}{2}$ days older than tomorrow. So you make two mistakes:

$$
\text{error}^2 \approx \underbrace{\left( g \, \tfrac{k+1}{2} \right)^2}_{\text{too old}} + \underbrace{\frac{\sigma^2}{k}}_{\text{too few}}
$$

::: symbols
$g$ | g | by how much the truth moves in one day
$k$ | k | how many days you look back
$\sigma$ | sigma | how much a single day jumps around by chance
:::

A large $k$ makes the first part large, a small $k$ the second. In between lies the best window. The faster the world changes, the shorter it is. It is the balance of [bias and variance](#/learn/overfitting) again, in a new coat.

::: check Your service grows twice as fast as before. Should you look further back, or less far?
Less far. The old days are now more wrong than before, while the luck of single days is the same.
:::

## A worked example

A shop grows by $g = 4$ orders a day, and a day jumps around with $\sigma = 40$. Look back 5, 9 or 30 days?

| Window k | Too old | Too few | Sum | Root |
|---|---|---|---|---|
| 5 | (4 · 3)² = 144 | 1600 / 5 = 320 | 464 | 21.5 |
| 9 | (4 · 5)² = 400 | 1600 / 9 = 178 | 578 | 24.0 |
| 30 | (4 · 15.5)² = 3,844 | 1600 / 30 = 53 | 3,897 | 62.4 |

Nine days are already too many here, and thirty are far off. This shop changes fast, so it needs a short memory.

## Build it from scratch

We replay the year 2012, day by day. The model may only use what was known on that morning. This way of testing is called [backtesting](#/learn/backtesting), and it is the only honest one here.

```python A year in the life of a model
import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL, parse_dates=["date"])
t = days.temp / 10
X = np.column_stack([np.ones(len(days)), t, t**2, t**3, days.humidity / 100, days.wind / 10,
                     days.sky == "cloudy", days.sky == "wet", days.workday]).astype(float)
y = days.rides.to_numpy(float)

def fit(X, y):
    """Linear regression with a small penalty, as in the lesson on regularization."""
    return np.linalg.solve(X.T @ X + 0.1 * np.eye(X.shape[1]), X.T @ y)

START = int((days.date < "2012").sum())

def live(every, window):
    """Goes through 2012 day by day. Only days that lie in the past may be used."""
    errors, trainings = [], 0
    for today in range(START, len(y)):
        if today == START or (every and (today - START) % every == 0):
            first = max(0, today - window)
            weights = fit(X[first:today], y[first:today])
            trainings += 1
        errors.append(abs(X[today] @ weights - y[today]))
    return np.mean(errors), trainings

print("mean error in 2012, in rides per day")
print("training    last 30  last 60  last 120  all days  trainings")
for name, every in [("once", 0), ("quarterly", 91), ("monthly", 30), ("weekly", 7), ("daily", 1)]:
    row = [live(every, window) for window in (30, 60, 120, 9999)]
    print(f"{name:10}", *[f"{error:8.0f}" for error, _ in row], f"{row[0][1]:9}")
```

```output
mean error in 2012, in rides per day
training    last 30  last 60  last 120  all days  trainings
once           2377     1499     1759     2022         1
quarterly      1201     1004     1140     1718         5
monthly         838      825      801     1592        13
weekly          718      705      719     1518        53
daily           658      666      696     1497       366
```

::: lines
if today == START or (every and (today - START) % every == 0): | On these days the model is trained again. With every = 0 it happens only once
first = max(0, today - window) | The window: how far back we look
weights = fit(X[first:today], y[first:today]) | Only days before today. In Python, today itself is not included
errors.append(abs(X[today] @ weights - y[today])) | Predict first. The truth is looked at afterwards
:::

Take your time with this table. Trained once on all the days of 2011, the model is wrong by 2,022 rides a day. Trained every month on the last 60 days: 825. That is the largest step. From weekly to daily, the gain is small. And the last column shows the trap: even daily training is bad (1,497) if the model keeps on learning from all the old days.

## The same thing with a library

A fixed window forgets suddenly: 60 days ago counts fully, 61 days ago not at all. It is smoother to let the days fade. Most models in scikit-learn accept a **weight** for each row. After one half-life, a day counts half.

```python Old days fade away
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL, parse_dates=["date"])
names = ["temp", "humidity", "wind", "sky", "workday"]

def model():
    columns = make_column_transformer(
        (OneHotEncoder(categories=[["clear", "cloudy", "wet"]]), ["sky"]),
        (make_pipeline(StandardScaler(), PolynomialFeatures(3)), ["temp"]),
        (StandardScaler(), ["humidity", "wind", "workday"]))
    return make_pipeline(columns, Ridge(alpha=1.0))

def live(half_life):
    errors = []
    for monday in pd.date_range("2012-01-02", "2012-12-31", freq="7D"):
        past = days[days.date < monday]
        week = days[(days.date >= monday) & (days.date < monday + pd.Timedelta(days=7))]
        age = (monday - past.date).dt.days
        weight = 0.5 ** (age / half_life)
        fitted = model().fit(past[names], past.rides, ridge__sample_weight=weight)
        errors += abs(fitted.predict(week[names]) - week.rides).tolist()
    return sum(errors) / len(errors)

for half_life in (7, 15, 30, 60, 120, 100_000):
    print(f"half-life {half_life:6} days: mean error {live(half_life):5.0f} rides")
```

```output
half-life      7 days: mean error   692 rides
half-life     15 days: mean error   682 rides
half-life     30 days: mean error   681 rides
half-life     60 days: mean error   766 rides
half-life    120 days: mean error   994 rides
half-life 100000 days: mean error  1521 rides
```

::: lines
weight = 0.5 ** (age / half_life) | Today counts 1, after one half-life 0.5, after two 0.25
ridge__sample_weight=weight | In a pipeline you write the name of the step, two underscores, and the setting
week = days[(days.date >= monday) & | Trained every Monday, tested on the seven days that follow
:::

With a half-life between 15 and 30 days, the error is about 680 rides. If nothing fades, it is 1,521.

And how do you change the model without an accident? The same steps every time:

1. Check the new data first: gaps, units, strange values.
2. Train the new model, the challenger.
3. Let the old one, the champion, and the challenger predict the same recent days, which neither has seen.
4. Exchange them only if the challenger is better. Keep the champion, so that you can go back.

## Common mistakes

::: mistake The model that teaches itself
A shop shows only what the model recommends. So people can only buy what the model recommends. If you train on these purchases, the model learns that it was right all the time. Show a small share of the visitors something else, chosen by chance, and learn mainly from them.
:::

- **Retraining without a comparison.** New is not the same as better. A week of broken data is enough to spoil a model.
- **Forgetting the rare events.** With the last 30 days in July, no model knows snow. Keep some old days, with a small weight.
- **Tuning the window on the year that you report.** The best row of our table was chosen after we saw it. In real life, choose with older months, then test on newer ones.

## Try it yourself

```exercise
{"id":"half-life","level":1,"q":"The half-life is 30 days. With which weight does a day count that lies 90 days back?","answer":0.125,"tolerance":0.001,"slips":[{"value":0.333,"say":"30 / 90 is not the right idea. Count the half-lives and halve the weight each time."},{"value":0.25,"say":"That is after 60 days, two half-lives."}],"hints":["90 days are three half-lives."],"solution":["$0.5^3 = 0.125$."]}
```

```exercise
{"id":"window","level":2,"q":"A service grows by 10 orders a day, and a day jumps around with σ = 60. You look back 5 days. How large is the expected error (the root of the sum)? One decimal place.","answer":40.2,"tolerance":0.3,"slips":[{"value":1620,"say":"That is the sum of the squares. Now take the root."},{"value":56.8,"say":"The middle of the last 5 days lies (5 + 1) / 2 = 3 days back, not 5."}],"hints":["Too old: $(10 \\times 3)^2 = 900$.","Too few: $60^2 / 5 = 720$."],"solution":["$900 + 720 = 1620$, and the root of it is $40.2$ orders."]}
```

```exercise
{"id":"best","level":3,"q":"Same service: growth 10 a day, σ = 60. Which whole number of days k gives the smallest error? Try some values.","answer":4,"tolerance":0.1,"slips":[{"value":5,"say":"5 days: 1,620. Try one less."},{"value":3,"say":"3 days: 400 + 1,200 = 1,600. Try one more."},{"value":1,"say":"One day: 100 + 3,600. Chance rules here."}],"hints":["Calculate $(5(k+1))^2 + 3600/k$ for k = 3, 4 and 5."],"solution":["k = 3: 400 + 1200 = 1600. k = 4: 625 + 900 = 1525. k = 5: 900 + 720 = 1620. The best is $k = 4$."]}
```

**A larger challenge.** Add a champion and a challenger to the program: every month, train a new model, compare both on the last 14 days, and exchange them only if the new one is better. How often does the old one stay?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which of these is concept drift?","options":[
  {"t":"More young people visit the shop than before","why":"Other inputs, that is data drift. The rule “people of this age buy this” may still be true."},
  {"t":"Criminals change their trick, and payments that used to look harmless are now fraud","ok":true,"why":"The same inputs, another answer. The rule itself has changed."},
  {"t":"A thermometer sends Fahrenheit","why":"A technical fault in the inputs. Repair it, do not learn it."}]},
 {"id":"q2","q":"You train every day on all the data since the beginning, and the model still lags behind. Why?","options":[
  {"t":"Most of the data is old and teaches the old rule","ok":true,"why":"Training often does not help if the content is old. Shorten the window or let old days fade."},
  {"t":"Once a day is not often enough","why":"In our table, the step from weekly to daily changes little."},
  {"t":"The model is too small","why":"The same model with 60 days was more than twice as good."}]},
 {"id":"q3","q":"The new model is finished. What comes before it goes live?","options":[
  {"t":"Delete the old model, to save space","why":"Then there is no way back if something goes wrong."},
  {"t":"Nothing, it has newer data","why":"Newer data can be broken data."},
  {"t":"Compare it with the old one on recent days that neither has seen","ok":true,"why":"Champion against challenger. Only if it wins does it take over."}]}
]
```

## Summary

- Data drift changes the inputs. Concept drift changes the rule between inputs and answers.
- Two knobs: how often you train, and how far back you look. The second one is often forgotten.
- Replay the past day by day to choose both.
- Never exchange a model without comparing it with the old one.

## Further reading

- Gama and others, [A survey on concept drift adaptation](https://doi.org/10.1145/2523813) (2014): the classic overview
- Google, [Rules of machine learning](https://developers.google.com/machine-learning/guides/rules-of-ml/): see rule 8, how fresh does your system have to be?
- scikit-learn, [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html): a ready-made replay for fixed steps
