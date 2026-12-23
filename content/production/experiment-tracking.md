## What are we learning?

How to write down experiments so that you can still explain and repeat your best result in half a year.

After this lesson you can:

- list everything that a result depends on,
- keep a logbook of all trainings, by hand and with MLflow,
- make a training repeatable, and check that it is,
- find the run in a long list that you should not trust.

## Why does it matter?

It is Thursday. On Tuesday you had a model with an error of 698. Since then you have tried thirty other things, and now nothing gets below 720. What was different on Tuesday? The depth? The days? Was the file with the data another one? If you cannot answer this, the result is lost, no matter how good it was. Every person who trains models knows this feeling. It has a simple cure, and it costs ten lines of code.

## The idea in plain words

A result is the product of five things: the **code**, the **data**, the **settings**, the **chance** (the [[random-seed|random seed]]), and the **versions** of the libraries. If one of them is missing in your notes, you cannot repeat the result. Writing all this down automatically, for every training, is called [[experiment-tracking|experiment tracking]]. If somebody else gets the same result from your notes, it is [[reproducibility|reproducible]].

The important word is *automatically*. Nobody writes notes by hand after the fortieth attempt at midnight.

::: analogy The notebook in the kitchen
A baker tries out a new bread every day. On the day when it is wonderful, everybody asks: how much water, which flour, how hot, how long? If the notebook says “like yesterday, but a bit more”, the wonderful bread will never be baked again.
:::

## See it happen

@lab runs

1. Sort the runs by their error. Would you send the first one live? Look at all columns before you decide.
2. Send the run with the smallest number live, and compare the two errors.
3. Find the best run that has clean data and a seed.

## The mathematics

There is a trap in long lists. Suppose that all your settings are equally good, and the errors only differ by chance, with the spread $\sigma$. The best of $n$ runs looks better than the truth all the same, by roughly

$$
\text{luck of the best} \approx \sigma \sqrt{2 \ln n}
$$

::: symbols
$\sigma$ | sigma | how much the error jumps from one seed to another
$n$ | n | how many runs you compare
$\ln$ | natural logarithm | grows very slowly
:::

The formula is a little too large for short lists, but the message is right: whoever tries more finds more luck. So note **all** runs, not only the good ones. Only the number of attempts tells you how much of the best one was luck. And look at the winner again on data that played no part in the choice.

::: check Your friend shows you a wonderful result. Which question do you ask first?
“How many did you try?” The best of 200 is worth much less than the first of one.
:::

## A worked example

This is one line of a good logbook. Cover the right column and ask yourself what would happen without the entry.

| Entry | Example | Without it |
|---|---|---|
| When, who, why | 2026-03-02, “smaller trees” | Nobody knows what the idea was |
| Settings | 100 trees, depth 3, last 60 days | You guess |
| Seed | 0 | You get another model |
| Fingerprint of the data | 9f3a61c2 | You do not notice that somebody changed the file |
| Versions | Python 3.13, scikit-learn 1.8 | Another standard setting, another result |
| Result, and on which test | 698.2 rides, July to September | You compare apples with pears |

A **fingerprint** (a hash) is a short text that is calculated from a whole file. If one single digit of the file changes, the fingerprint is completely different. The lesson on [versioning](#/learn/versioning) shows how this works.

## Build it from scratch

The whole tool is one function that trains, and one text file to which it adds a line.

```python A logbook in one function
import hashlib
import json
import platform
from datetime import datetime, timezone
from urllib.request import urlopen

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
raw = urlopen(URL).read()
days = pd.read_csv(URL, parse_dates=["date"])
days["month"] = days.date.dt.month
train = days[days.date < "2012-07"]
test = days[(days.date >= "2012-07") & (days.date < "2012-10")]

def run(settings, note=""):
    """Trains with these settings and writes down everything that is needed to do it again."""
    columns = settings["columns"].split()
    model = RandomForestRegressor(settings["trees"], max_depth=settings["depth"],
                                  random_state=settings["seed"])
    recent = train.tail(settings["days"])
    model.fit(recent[columns], recent.rides)
    error = float(abs(model.predict(test[columns]) - test.rides).mean())
    entry = {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "note": note,
             "settings": settings, "error": round(error, 2),
             "data": hashlib.sha256(raw).hexdigest()[:8],
             "python": platform.python_version(), "sklearn": sklearn.__version__}
    with open("runs.jsonl", "a") as file:
        file.write(json.dumps(entry) + "\n")
    return entry

base = {"columns": "temp humidity wind", "trees": 100, "depth": 8, "days": 547, "seed": 0}
run(base, "start")
run(base | {"days": 60}, "only the last 60 days")
run(base | {"days": 60, "depth": 3}, "smaller trees")
run(base | {"days": 60, "columns": "temp humidity wind workday"}, "with workday")
run(base | {"days": 60, "seed": None}, "seed forgotten")

runs = [json.loads(line) for line in open("runs.jsonl")]
fixed = [r for r in runs if r["settings"]["seed"] is not None]
for r in sorted(fixed, key=lambda r: r["error"]):
    print(f"{r['error']:8.1f}  {r['note']}")

best = min(fixed, key=lambda r: r["error"])
print("best settings:", json.dumps(best["settings"]))
again = run(best["settings"], "check")
print("trained again, the same error:", again["error"] == best["error"])
lost = run(runs[-1]["settings"], "check")
print("without a seed, the same error:", lost["error"] == runs[-1]["error"])
```

```output
   698.2  smaller trees
   717.2  with workday
   733.5  only the last 60 days
  1875.4  start
best settings: {"columns": "temp humidity wind", "trees": 100, "depth": 3, "days": 60, "seed": 0}
trained again, the same error: True
without a seed, the same error: False
```

::: lines
def run(settings, note=""): | There is no other way to train in this program. So nothing can happen without an entry
"data": hashlib.sha256(raw).hexdigest()[:8], | The first 8 signs of the fingerprint of the file. That is enough to notice every change
with open("runs.jsonl", "a") as file: | "a" means append. Old lines are never touched. One line is one run, written as JSON
run(base \| {"days": 60, "depth": 3}, "smaller trees") | The sign between two dictionaries joins them: everything from base, with two changes
again = run(best["settings"], "check") | The real test of a logbook: can we repeat the best run from the notes alone?
print("without a seed, the same error:", | Without a seed, the forest uses other random numbers each time. It is lost
:::

By the way, the surprise in this list is not the depth. It is that 60 fresh days beat 547 days, by far. You know the reason from the [last lesson](#/learn/concept-drift).

## The same thing with a library

When several people work together, a text file is not enough. MLflow is free, stores the same things in a database, and shows them as tables and curves in the browser.

```python The same with MLflow
import logging

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("alembic").setLevel(logging.ERROR)

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL)
train, test = days[days.date < "2012-07"], days[(days.date >= "2012-07") & (days.date < "2012-10")]
names = ["temp", "humidity", "wind", "workday"]

mlflow.set_tracking_uri("sqlite:///runs.db")
mlflow.set_experiment("bikes")
for last_days in (30, 60, 120, 547):
    with mlflow.start_run(run_name=f"last {last_days} days"):
        recent = train.tail(last_days)
        model = RandomForestRegressor(100, max_depth=8, random_state=0)
        model.fit(recent[names], recent.rides)
        mlflow.log_params({"days": last_days, "depth": 8, "seed": 0})
        mlflow.log_metric("error", abs(model.predict(test[names]) - test.rides).mean())

table = mlflow.search_runs(experiment_names=["bikes"], order_by=["metrics.error"])
print(table[["tags.mlflow.runName", "params.days", "metrics.error"]].round(1).to_string(index=False))
```

```output
tags.mlflow.runName params.days  metrics.error
       last 60 days          60          717.2
      last 120 days         120          743.0
       last 30 days          30          761.3
      last 547 days         547         1881.7
```

::: lines
mlflow.set_tracking_uri("sqlite:///runs.db") | Everything goes into a file on your own computer. Later, the address of a server can stand here
with mlflow.start_run(run_name=f"last {last_days} days"): | Everything inside this block belongs to one run
mlflow.log_params({"days": last_days, "depth": 8, "seed": 0}) | What you chose
mlflow.log_metric("error", | What came out
table = mlflow.search_runs( | All runs as a pandas table, sorted by the error
:::

```text Look at the runs in the browser
export MLFLOW_DISABLE_TELEMETRY=true     # if you do not want to send usage statistics
mlflow ui --backend-store-uri sqlite:///runs.db
                                         # then open http://localhost:5000
```

Other tools with the same idea are Weights & Biases, Neptune and TensorBoard. The tool is not important. The habit is.

## Common mistakes

::: mistake The best number wins
The smallest error in the list is often a mistake: a leak in the data, another test, a lucky seed. A result that is far better than all the others is first of all a **suspicion**. Compare fingerprint, test and seed, and train it again before you celebrate.
:::

- **Notes only for the good runs.** The failures save you from trying the same thing again in March.
- **Settings in the code, changed by hand.** Then the logbook says 8 and the program used 10. Take the settings from one place, and write down exactly that.
- **Expecting the last digit.** On a graphics card, the order of the sums can change, and with it the last digits. Same seed means *nearly* the same result there. Repeat with several seeds, and report the spread.

## Try it yourself

```exercise
{"id":"entries","level":1,"q":"A logbook of 40 runs shows: 6 runs without a seed and 5 runs with another fingerprint of the data than the rest. 2 runs have both problems. How many runs can you trust?","answer":31,"tolerance":0.1,"slips":[{"value":29,"say":"The 2 runs with both problems were counted twice."},{"value":27,"say":"6 + 5 already contains the two runs. Take them away once, do not add them."}],"hints":["Runs with at least one problem: $6 + 5 - 2$."],"solution":["$6 + 5 - 2 = 9$ runs have a problem. $40 - 9 = 31$ remain."]}
```

```exercise
{"id":"luck","level":2,"q":"The error jumps by σ = 10 from seed to seed. You compare 100 equally good runs. By how much does the best one look better than it is, according to the formula? (ln 100 = 4.605)","answer":30.3,"tolerance":0.3,"slips":[{"value":3.03,"say":"Do not forget to multiply by σ = 10."},{"value":21.5,"say":"There is a 2 under the root as well."}],"hints":["$10 \\times \\sqrt{2 \\times 4.605}$"],"solution":["$\\sqrt{9.21} = 3.035$, times 10 is $30.3$. An advantage of 30 rides would mean nothing at all."]}
```

```exercise
{"id":"grid","level":3,"q":"You want to try 4 depths, 3 windows and 2 sets of columns, each with 5 seeds. One training takes 90 seconds. How many hours does your computer need?","answer":3,"tolerance":0.02,"slips":[{"value":0.6,"say":"Each combination is trained 5 times, once for each seed."},{"value":0.35,"say":"The choices are multiplied, not added: 4 · 3 · 2 · 5."},{"value":180,"say":"These are minutes."}],"hints":["Number of trainings: $4 \\times 3 \\times 2 \\times 5$.","Multiply by 90 seconds, and divide by 3,600."],"solution":["120 trainings of 90 seconds are 10,800 seconds, that is $3$ hours. Now you know why people start such lists in the evening."]}
```

**A larger challenge.** Take any earlier project, build in the function `run`, and let it note the time that each training takes. After twenty runs, draw error against time. Which one would you choose now?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You have the code and the settings of a run, but another result comes out. What is the most likely reason?","options":[
  {"t":"The computer has made a mistake in its calculation","why":"That practically never happens."},
  {"t":"The model has got older","why":"A file does not age."},
  {"t":"The data, the seed or a library version is different","ok":true,"why":"These are the other three things that a result depends on. That is why they belong into the logbook."}]},
 {"id":"q2","q":"One run is twice as good as the other 38. What do you do first?","options":[
  {"t":"Check its data, its test and its seed, and train it again","ok":true,"why":"Such jumps are nearly always a leak or a mix-up. In the laboratory above, it was one."},
  {"t":"Send it live at once","why":"In the laboratory, this ended with a much larger error in real life."},
  {"t":"Delete the other runs","why":"Then you lose the comparison that made you suspicious."}]},
 {"id":"q3","q":"Why should failed attempts be written down as well?","options":[
  {"t":"Out of fairness to the computer","why":"It does not mind."},
  {"t":"They show how many were tried, and nobody has to repeat them","ok":true,"why":"Both save you from fooling yourself, and from wasting time."},
  {"t":"Because MLflow demands it","why":"MLflow stores what you give it."}]}
]
```

## Summary

- A result depends on code, data, settings, chance and versions. Note all five, automatically.
- The test of a logbook: repeat the best run from the notes alone.
- The best of many runs is partly luck. The longer the list, the more.
- A result that is too good is a suspicion first.

## Further reading

- MLflow, [Tracking quickstart](https://mlflow.org/docs/latest/ml/getting-started/quickstart/): from zero to the first run
- PyTorch, [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html): why the last digits can still change
- Google, [Deep learning tuning playbook](https://github.com/google-research/tuning_playbook): how experts plan and note experiments
