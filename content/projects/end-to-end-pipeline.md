## The problem

A bike rental wants to know how many bikes will be needed on each day of the coming week. One good model is not enough: the city grows, the seasons turn, and every Monday a new file with the last seven days arrives. Sometimes the file is wrong.

You build everything around the model: the check of each file, the weekly training, the check of each new model, the logbook, and the decision which model answers next week. Then you replay the whole year 2012, week by week, and see what your machine is worth. We hide three bad files on the way.

## What you need

[Machine learning pipelines](#/learn/ml-pipelines), [when the data changes](#/learn/data-drift), [saving a model](#/learn/saving-models) and [linear regression](#/learn/linear-regression). About three hours.

## The data

731 real days of a bike rental in Washington, D.C., from 2011 and 2012, in [bikes.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv). It is a shortened copy of the [Bike Sharing dataset](https://doi.org/10.24432/C5W894) by Hadi Fanaee-T, published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We turned temperature and wind back into ordinary units and renamed the columns.

| Column | Meaning |
|---|---|
| `date` | the day |
| `temp`, `humidity`, `wind` | temperature in °C, humidity in percent, wind in km/h |
| `sky` | clear, cloudy or wet |
| `workday` | 1 on working days, 0 on weekends and holidays |
| `rides` | how many bikes were rented. This is what you predict |

The three bad files are ours: one week in Fahrenheit, one that contains the week before once more, and one that counts in thousands.

To keep things simple, the model gets the measured weather of the day it predicts. A real service only has the weather *forecast*, so its errors would be larger.

## What you will have at the end

A small machine that runs through a whole year without your help, refuses the three bad files, and halves the error of a model that is trained only once. And a logbook that says for every week what happened and why.

## Step by step

1. **Look at the file as a stranger.** What could go wrong with each column? Write `problems`, which returns a list in plain words. An empty list means that the file is good.
2. **Test the test.** Damage a good week on purpose, in six ways, and see whether each is found. Then run all good weeks through it. A check that cries wolf gets switched off by the people who have to live with it.
3. **Train on the newest 60 days only.** The rental grew quickly, so old days teach old habits. The model is a weighted sum that you can solve in one line.
4. **Give each model an identity card:** its weights, the newest day it has seen, and a fingerprint of its data. Everything must survive `json.dumps`, because a model that cannot be saved cannot be used tomorrow.
5. **Ask each new model questions whose answers everybody knows.** Fewer rides in the rain. Fewer rides in the cold. That is `sensible`.
6. **Write `monday`.** File good? Add it and train. Model sensible? Exchange it. If anything fails, last week's model simply stays in use, and the logbook says why.
7. **Replay the year.** In each week the current model answers first. Only then does the file with the truth arrive. Compare with a model that was trained once and never again.
8. **Take the checks out** and replay the year with the three bad files. How much does each one cost?

::: check On a Monday the file is refused. Should the service stop answering?
No. The model from last week is still there and nearly as good as before. Being one week old costs little, while learning from a broken file can cost a lot. That is why every check comes *before* the exchange.
:::

## The mathematics

The model is a weighted sum of nine numbers per day, with a small brake on large weights, known as [ridge](#/learn/regularization):

$$
w = (X^\top X + \lambda I)^{-1} X^\top y
$$

::: symbols
$X$ | X | the table of numbers, one row for each of the 60 days
$y$ | y | the rides on these days
$w$ | w | the nine weights that we are looking for
$\lambda$ | lambda | the strength of the brake, here 0.1
$I$ | I | the table with ones on the diagonal and zeros elsewhere
$X^\top$ | X transposed | the table turned on its side
:::

The number that you watch every week is the mean error, in rides a day:

$$
E = \frac{1}{7}\sum_{d=1}^{7} \left|\hat y_d - y_d\right|
$$

::: symbols
$\hat y_d$ | y hat d | the predicted rides on day d of the week
$y_d$ | y d | the real rides on that day
$\lvert\ \rvert$ | the size of | the distance, no matter in which direction
:::

## Starter code

```starter
import hashlib

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"

def problems(store, delivery):
    """A list of everything that is wrong with a new file. An empty list means: good."""
    # your code
    return []

def numbers(days):
    """The table as numbers for a model that is a weighted sum. This one is ready."""
    t = days.temp.to_numpy(float) / 10
    return np.column_stack([np.ones(len(days)), t, t**2, t**3, days.humidity / 100,
                            days.wind / 10, days.sky == "cloudy", days.sky == "wet",
                            days.workday]).astype(float)

def train(days, last=60):
    """Learn from the newest days only. Return a dictionary that json can save:
    weights (a list), until (the newest day as text), data (a fingerprint of the rows)."""
    # your code
    return {"weights": [0.0] * 9, "until": "", "data": ""}

def predict(model, days):
    """Rides for each day, never below zero."""
    # your code
    return np.zeros(len(days))

def error(model, days):
    return float(abs(predict(model, days) - days.rides).mean())

def sensible(model):
    """True if the model passes a few questions whose answers everybody knows."""
    # your code
    return True

def monday(store, model, delivery, log):
    """One week: check the file, add it, train, check the model, exchange it.
    Append (day, what happened) to log. Return the store and the model to use from now on."""
    # your code
    return store, model
```

```tests
import json

days = pd.read_csv(URL)
START = int((days.date < "2012").sum())
truth = [days.iloc[i:i + 7] for i in range(START, len(days), 7)]
store, good = days.iloc[:START], truth[0]
assert problems(store, good) == [], "this file is fine, but you complain"
empty = good.astype({"temp": float}).copy()
empty.loc[empty.index[2], "temp"] = np.nan
for name, bad in [("an empty cell", empty), ("Fahrenheit", good.assign(temp=95.0)),
                  ("a day twice", pd.concat([good, good.tail(1)])),
                  ("last week once more", store.tail(7)),
                  ("a new word for the sky", good.assign(sky="Sunny")),
                  ("rides in thousands", good.assign(rides=good.rides / 1000))]:
    assert problems(store, bad), f"nobody noticed: {name}"

model = train(store)
assert model["until"] == "2011-12-31", "until should be the newest day of the training data"
assert model["data"] != train(store.iloc[:-1])["data"], "other rows, but the same fingerprint"
assert model == train(store), "the same data should give the same model"
copy = json.loads(json.dumps(model))
assert np.allclose(predict(copy, good), predict(model, good)), "saving changed the answers"
assert (predict(model, good.assign(temp=-30.0, sky="wet")) >= 0).all(), "rides below zero"
upside_down = {**model, "weights": [-w for w in model["weights"]]}
assert not sensible(upside_down), "sensible accepts a model that is upside down"

broken = [week.copy() for week in truth]
broken[20]["temp"] = broken[20].temp * 1.8 + 32
broken[30] = pd.concat([broken[30], broken[29]])
broken[40]["rides"] = broken[40].rides / 1000
log, missed, once = [], [], []
for number, (week, delivery) in enumerate(zip(truth, broken)):
    missed.append(error(model, week))
    once.append(error(copy, week))
    before = model
    store, model = monday(store, model, delivery, log)
    if number in (20, 30, 40):
        assert model is before, "a bad file must not change the model"
assert len(log) == 53, "write one line in the logbook for every week"
assert len(store) == len(days) - 21, "the store should hold every good day once"
assert np.mean(missed) < 0.6 * np.mean(once), "your weekly training hardly helps"
print(f"All tests passed. Mean error {np.mean(missed):.0f} rides a day, trained once {np.mean(once):.0f}")
```

## Hints

::: hint How do I notice another unit?
For the temperature, common sense is enough: no day in a city has 95 °C. For the rides, compare with the store: `delivery.rides.mean() / store.rides.tail(28).mean()`. Weather can halve this number. It cannot divide it by 1000.
:::
::: hint How do I solve for the weights?
`np.linalg.solve(X.T @ X + 0.1 * np.eye(9), X.T @ y)`. It finds the same `w` as the formula without computing the inverse. Use `.tolist()` before you put it into the dictionary.
:::
::: hint How do I make a fingerprint of a table?
Turn it into text and the text into bytes: `hashlib.sha256(recent.to_csv(index=False).encode()).hexdigest()[:8]`. Change one single number, and the result is completely different.
:::
::: hint How do I ask the model a question?
Make a table with one invented day: 20 °C, clear sky, a workday. Predict it. Then change only the sky with `.assign(sky="wet")` and predict again. The second number must be smaller.
:::
::: solution One solution, once you have tried
```python One solution
import hashlib
import json

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"

def problems(store, delivery):
    """Everything that is wrong with a new file, compared with common sense and with the store."""
    found = []
    if delivery.isna().any().any():
        found.append("empty cells")
    if delivery.date.duplicated().any() or delivery.date.isin(store.date).any():
        found.append("days that we already have")
    if not delivery.temp.between(-30, 45).all():
        found.append("impossible temperatures")
    if not delivery.sky.isin(["clear", "cloudy", "wet"]).all():
        found.append("unknown words for the sky")
    if not 0.2 < delivery.rides.mean() / store.rides.tail(28).mean() < 5:
        found.append("rides in another unit?")
    return found

def numbers(days):
    t = days.temp.to_numpy(float) / 10
    return np.column_stack([np.ones(len(days)), t, t**2, t**3, days.humidity / 100,
                            days.wind / 10, days.sky == "cloudy", days.sky == "wet",
                            days.workday]).astype(float)

def train(days, last=60):
    recent = days.tail(last)
    X, y = numbers(recent), recent.rides.to_numpy(float)
    weights = np.linalg.solve(X.T @ X + 0.1 * np.eye(X.shape[1]), X.T @ y)
    mark = hashlib.sha256(recent.to_csv(index=False).encode()).hexdigest()[:8]
    return {"weights": weights.tolist(), "until": str(recent.date.max()), "data": mark}

def predict(model, days):
    return np.maximum(0, numbers(days) @ np.array(model["weights"]))

def error(model, days):
    return float(abs(predict(model, days) - days.rides).mean())

SUNNY = pd.DataFrame([dict(temp=20.0, humidity=50, wind=10.0, sky="clear", workday=1)])

def sensible(model):
    """Things that every sensible model does, whatever it was trained on."""
    sun = predict(model, SUNNY)[0]
    rain = predict(model, SUNNY.assign(sky="wet"))[0]
    cold = predict(model, SUNNY.assign(temp=2.0))[0]
    return bool(rain < sun and cold < sun and 100 < sun < 20_000)

def monday(store, model, delivery, log):
    """One week: check the file, train, test, and only then exchange the model."""
    day, wrong = str(delivery.date.max()), problems(store, delivery)
    if wrong:
        log.append((day, "delivery stopped: " + ", ".join(wrong)))
        return store, model
    store = pd.concat([store, delivery], ignore_index=True)
    fresh = train(store)
    if not sensible(fresh):
        log.append((day, "model stopped: it is not sensible"))
        return store, model
    log.append((day, "new model"))
    return store, fresh

def careless(store, model, delivery, log):
    store = pd.concat([store, delivery], ignore_index=True)
    return store, train(store)

def never(store, model, delivery, log):
    return store, model

days = pd.read_csv(URL)
START = int((days.date < "2012").sum())
truth = [days.iloc[i:i + 7] for i in range(START, len(days), 7)]
broken = [week.copy() for week in truth]
broken[20]["temp"] = broken[20].temp * 1.8 + 32       # May: Fahrenheit
broken[30] = pd.concat([broken[30], broken[29]])      # August: the last file once more
broken[40]["rides"] = broken[40].rides / 1000         # October: in thousands

def replay(deliveries, routine):
    """The model answers for a week first. On the next Monday, the file for this week arrives."""
    store, log, missed = days.iloc[:START], [], []
    model = train(store)
    for week, delivery in zip(truth, deliveries):
        missed.append(error(model, week))
        store, model = routine(store, model, delivery, log)
    return missed, log, model

print("mean error in rides a day      whole year  after October")
for name, deliveries, routine in [("trained once, never again", truth, never),
                                  ("good files, no checks", truth, careless),
                                  ("good files, with checks", truth, monday),
                                  ("three bad files, no checks", broken, careless),
                                  ("three bad files, with checks", broken, monday)]:
    missed, log, model = replay(deliveries, routine)
    print(f"{name:30} {np.mean(missed):10.0f} {np.mean(missed[41:]):14.0f}")
print("\nwhat the logbook says")
for day, what in log:
    if what != "new model":
        print(" ", day, what)
print("  new models:", sum(what == "new model" for _, what in log))
usual = np.median(missed)
print("  weeks with more than twice the usual error:",
      ", ".join(str(week.date.min()) for week, m in zip(truth, missed) if m > 2 * usual))
print("  in use:", {name: model[name] for name in ("until", "data")})
restored = json.loads(json.dumps(model))
print("  the same answers after saving and loading:", error(restored, days) == error(model, days))
```

```output
mean error in rides a day      whole year  after October
trained once, never again            1481           1867
good files, no checks                 697            897
good files, with checks               711            897
three bad files, no checks            893           1626
three bad files, with checks          704            895

what the logbook says
  2012-02-11 model stopped: it is not sensible
  2012-02-18 model stopped: it is not sensible
  2012-02-25 model stopped: it is not sensible
  2012-04-07 model stopped: it is not sensible
  2012-04-14 model stopped: it is not sensible
  2012-04-21 model stopped: it is not sensible
  2012-05-26 delivery stopped: impossible temperatures
  2012-06-30 model stopped: it is not sensible
  2012-07-07 model stopped: it is not sensible
  2012-07-14 model stopped: it is not sensible
  2012-08-04 delivery stopped: days that we already have
  2012-09-29 model stopped: it is not sensible
  2012-10-13 delivery stopped: rides in another unit?
  new models: 40
  weeks with more than twice the usual error: 2012-09-09, 2012-11-18, 2012-12-23
  in use: {'until': '2012-12-31', 'data': '91c27b89'}
  the same answers after saving and loading: True
```
:::

Read the table slowly, because it is more honest than most advertising for pipelines.

- **Training every week is worth the most.** It halves the error.
- **On good files the checks bring nothing.** They even cost a little, 711 instead of 697, because a check sometimes keeps an old model that would have been fine to replace.
- **With bad files they pay for themselves.** After the October file, the version without checks is nearly as bad as a model that is never trained at all.
- **Not every bad file hurts.** The week in Fahrenheit and the doubled week changed the errors only a little. The file in thousands ruined two months. Nobody knows beforehand which kind will come.

One more line deserves a look: three weeks had more than twice the usual error although every check was green. Checks find broken *files*. They cannot know that something in the city is different this week. For that you watch the error itself.

## Common mistakes

- **Testing on days that the model has already seen.** In the replay, the prediction for a week must come before its file is added.
- **A check that repairs silently.** Converting Fahrenheit by yourself is tempting, until the guess is wrong one day. Stop, write it down, and let a person decide.
- **Checks that are too strict.** If half of all good weeks are refused, the model grows old and the checks do the damage.
- **Exchanging first and testing afterwards.** For a few minutes, everybody gets the answers of an untested model.
- **A logbook that says “error”.** Write down the day and the reason. In three months you will be glad.

## Take it further

- Put the model behind an address with FastAPI, as in [a model behind an address](#/learn/model-apis). Send the identity card along with each answer.
- Let the computer start `monday` by itself with a [scheduled workflow](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) on GitHub.
- Before each exchange, let the old and the new model compete on the last two weeks, and keep the winner. We tried it: with only 14 days as an exam, luck often decided. How long would the exam have to be?
- Add an alarm for weeks with more than twice the usual error. How many times does it ring in a year, and would you still read it?
