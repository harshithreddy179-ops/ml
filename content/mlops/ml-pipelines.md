## What are we learning?

How to turn a notebook full of cells into a row of steps that a computer can repeat every night without you.

After this lesson you can:

- cut a project into steps with clear inputs and outputs,
- explain how a pipeline knows which steps it may skip,
- write such a pipeline yourself,
- describe it in a file for the tool DVC.

## Why does it matter?

You know the notebook at the end of a long week: cell 14 has to run before cell 9, cell 20 only works on your computer, and somebody has deleted cell 11. The model is good, but nobody can make it again, not even you. A model that is trained again every week needs a way that runs from the raw data to the finished model at the push of a button, and always in the same order. This is the heart of what people call **MLOps**: machine learning plus the everyday care of a real system.

## The idea in plain words

An [[ml-pipeline|ML pipeline]] is a list of steps. Each step takes files or tables and makes new ones: load, check, prepare, train, judge. No step looks into the kitchen of another. It only sees what is handed over.

This order has a wonderful side effect. If you know exactly what goes into a step, you can tell whether it has to run at all. Same inputs, same code, same settings? Then the result is the same, so take it from the shelf. If something changed at the top, everything below it has to be made again.

::: analogy Lunch for a hundred people
In a large kitchen, one person washes, one cuts, one cooks. If the guests want more salt, nobody goes shopping again. Only the last pot is changed. But if the potatoes were bad, everything that contains potatoes starts from the beginning. The salad stays.
:::

## See it happen

@lab pipeline

1. Let it run once. Then change the title of the report. Which steps run?
2. Change the depth of the trees, and after that the data. Count the minutes each time.
3. Which change is the most expensive one? Think of a way to need it less often.

## The mathematics

How does a pipeline notice that something has changed? It gives every step a [[hash|fingerprint]]. It is calculated from the code of the step, its settings, and the fingerprints of everything that goes in:

$$
m_{\text{step}} = H\big(\text{code},\ \text{settings},\ m_{1},\ m_{2},\ \dots\big)
$$

::: symbols
$m_{\text{step}}$ | m step | the fingerprint of this step
$H$ | H | a hash function. It turns any text into a short code, and the slightest change gives another code
$m_1, m_2$ | m one, m two | the fingerprints of the steps whose results are used
:::

Because the fingerprints of the earlier steps are part of it, a change travels down by itself: other data, other fingerprint of the loading, other fingerprint of the training, and so on. Whoever does not hang below the change keeps its old fingerprint, and rests.

::: check You write a comment into the code of the step “train”. The calculation stays the same. Will it run again?
Yes. The fingerprint is taken from the text of the code, and the text is different now. The tool cannot know that it was only a comment. That is fine: running once too often costs time, running too rarely gives you wrong results.
:::

## A worked example

Five steps, with the minutes that they need: load 10, check 1, features 5, train 30, judge 2. Together 48 minutes.

| What you change | What runs | Minutes |
|---|---|---|
| Nothing | Nothing | 0 |
| How the error is shown | judge | 2 |
| The depth of the trees | train, judge | 32 |
| A new feature | features, train, judge | 37 |
| New data | everything | 48 |

If you try ten depths, you need $10 \times 32 = 320$ minutes. Without the pipeline it would be 480.

## Build it from scratch

The machine that does all this is the function `step`. It has eight lines.

```python A pipeline that remembers
import hashlib
import inspect
import json

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
store = {}  # fingerprint of a step -> its result

def step(work, *inputs, **settings):
    """Runs a step, unless exactly this was done before."""
    recipe = [inspect.getsource(work), [mark for _, mark in inputs], settings]
    mark = hashlib.sha256(json.dumps(recipe).encode()).hexdigest()[:8]
    print(f"   {work.__name__:8} {mark}  {'kept' if mark in store else 'runs'}")
    if mark not in store:
        store[mark] = work(*[value for value, _ in inputs], **settings)
    return store[mark], mark

def load(until):
    days = pd.read_csv(URL)
    return days[days.date < until].reset_index(drop=True)

def check(days):
    assert days.date.is_unique and days.notna().all().all(), "holes or double days"
    assert days.temp.between(-30, 50).all() and (days.rides > 0).all(), "impossible values"
    return days

def features(days):
    t = days.temp / 10
    X = np.column_stack([np.ones(len(days)), t, t**2, t**3, days.humidity / 100,
                         days.sky == "wet", days.workday]).astype(float)
    return X, days.rides.to_numpy(float)

def train(data, last):
    X, y = (part[-30 - last:-30] for part in data)
    return np.linalg.solve(X.T @ X + 0.1 * np.eye(X.shape[1]), X.T @ y)

def judge(data, weights):
    X, y = (part[-30:] for part in data)
    return float(abs(X @ weights - y).mean())

def pipeline(until, last):
    days = step(check, step(load, until=until))
    data = step(features, days)
    error, _ = step(judge, data, step(train, data, last=last))
    print(f"   error on the newest 30 days: {error:.0f} rides")

for title, settings in [("first run", dict(until="2012-09-01", last=365)),
                        ("nothing changed", dict(until="2012-09-01", last=365)),
                        ("train on 60 days", dict(until="2012-09-01", last=60)),
                        ("new data arrived", dict(until="2012-10-01", last=60))]:
    print(title)
    pipeline(**settings)
```

```output
first run
   load     c2908899  runs
   check    02470d9d  runs
   features 55c0a15f  runs
   train    2d92bfa8  runs
   judge    fd094bdc  runs
   error on the newest 30 days: 1128 rides
nothing changed
   load     c2908899  kept
   check    02470d9d  kept
   features 55c0a15f  kept
   train    2d92bfa8  kept
   judge    fd094bdc  kept
   error on the newest 30 days: 1128 rides
train on 60 days
   load     c2908899  kept
   check    02470d9d  kept
   features 55c0a15f  kept
   train    e52c7eea  runs
   judge    1976e518  runs
   error on the newest 30 days: 567 rides
new data arrived
   load     d460056f  runs
   check    cb34f7bf  runs
   features 864c2177  runs
   train    846eda01  runs
   judge    7e18088e  runs
   error on the newest 30 days: 1297 rides
```

::: lines
recipe = [inspect.getsource(work), | The text of the step, the fingerprints of its inputs, and its settings
mark = hashlib.sha256(json.dumps(recipe).encode()).hexdigest()[:8] | All of it becomes one fingerprint with 8 signs
if mark not in store: | Exactly this was never done before, so do it now
return store[mark], mark | Hands over the result together with its fingerprint. The next step needs both
def check(days): | A step that changes nothing. It stops the whole pipeline if the data is broken
days = step(check, step(load, until=until)) | The steps are put together like building blocks
:::

Look at the second run: everything is kept, and still the error appears at once. Then look at the third: loading and preparing are kept, only the training and the judging run. Only when new data arrives does everything start again.

And by the way: after the new data, the error jumps from 567 to 1,297. This is no fault of the pipeline. September was a record month, and 60 old days did not know it. A good pipeline shows you such things on the same evening.

## The same thing with a library

Within one program, `joblib` offers the same idea as a small sign above a function.

```python Remembering with joblib
import pandas as pd
from joblib import Memory
from sklearn.linear_model import Ridge

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
memory = Memory("cache", verbose=0)
memory.clear(warn=False)

@memory.cache
def load(until):
    print("   load runs")
    days = pd.read_csv(URL)
    return days[days.date < until][["temp", "humidity", "rides"]].to_numpy(float)

@memory.cache
def train(days, last):
    print("   train runs")
    past = days[-30 - last:-30]
    return Ridge().fit(past[:, :2], past[:, 2])

@memory.cache
def judge(model, days):
    print("   judge runs")
    exam = days[-30:]
    return float(abs(model.predict(exam[:, :2]) - exam[:, 2]).mean())

for until, last in [("2012-09-01", 60), ("2012-09-01", 60), ("2012-09-01", 120)]:
    print(f"until {until}, last {last} days")
    days = load(until)
    print(f"   error {judge(train(days, last), days):.0f}")
```

```output
until 2012-09-01, last 60 days
   load runs
   train runs
   judge runs
   error 736
until 2012-09-01, last 60 days
   error 736
until 2012-09-01, last 120 days
   train runs
   judge runs
   error 711
```

::: lines
memory = Memory("cache", verbose=0) | The results are kept in a folder. They are still there after the program has ended
@memory.cache | From now on, this function runs only if it has not seen these inputs before
return days[days.date < until][["temp", "humidity", "rides"]].to_numpy(float) | We hand over plain numbers. The fingerprint of a whole table can change although its content is the same
:::

For a whole project, you describe the steps in a file. The free tool DVC reads it, and `dvc repro` runs whatever is necessary:

```text dvc.yaml
stages:
  train:
    cmd: python train.py
    deps: [train.py, days.csv]
    outs: [model.json]
  judge:
    cmd: python judge.py
    deps: [judge.py, model.json]
    outs: [report.txt]
```

```text We change only judge.py, and call dvc repro (its real answer, shortened)
'days.csv.dvc' didn't change, skipping
Stage 'train' didn't change, skipping
Running stage 'judge':
> python judge.py
Updating lock file 'dvc.lock'
```

Large companies use bigger tools such as Airflow, Kubeflow Pipelines, Dagster or Prefect. They add a timetable, many machines and a page on which you can see what has failed. The idea is the same: steps, and arrows between them.

## Common mistakes

::: mistake A hidden input
A step reads a file that does not appear in its list, or asks for the date of today. The pipeline does not know about it, keeps the old result, and is proud of its speed. Everything that a step uses has to be handed to it from outside.
:::

- **One giant step.** If everything is in `main`, nothing can be skipped, and nothing can be tested alone.
- **Going on after an error.** A step that finds broken data must stop the pipeline. An old model is better than one that was trained on rubbish.
- **Starting with the largest tool.** For one person and one model, a script and DVC are enough. Kubernetes can wait.

## Try it yourself

```exercise
{"id":"minutes","level":1,"q":"The steps take: load 10, check 1, features 5, train 30, judge 2 minutes. You change the feature step. How many minutes does the pipeline run?","answer":37,"tolerance":0.1,"slips":[{"value":48,"say":"Load and check lie above the change. They are kept."},{"value":5,"say":"Everything that uses the features has to run again, too."}],"hints":["Which steps lie below “features”?"],"solution":["features 5 + train 30 + judge 2 = $37$ minutes."]}
```

```exercise
{"id":"saved","level":2,"q":"In one week you change the judging 12 times, the training 6 times and the data once. How many minutes do you save compared with running all 48 minutes each time?","answer":648,"tolerance":1,"slips":[{"value":264,"say":"That is how long it runs. How much would it have been without the pipeline?"},{"value":912,"say":"That is the time without the pipeline. Now subtract what you still need."}],"hints":["Without: $19 \\times 48$.","With: $12 \\times 2 + 6 \\times 32 + 48$."],"solution":["$19 \\times 48 = 912$ and $24 + 192 + 48 = 264$. The difference is $648$ minutes, nearly 11 hours."]}
```

```exercise
{"id":"parallel","level":3,"q":"After “features” (all together 16 minutes so far), three models are trained: 30, 12 and 20 minutes. Then all are judged together in 2 minutes. How long does the whole thing take if the three can be trained at the same time on three machines?","answer":48,"tolerance":0.1,"slips":[{"value":80,"say":"That is one after the other. At the same time, only the slowest one counts."},{"value":38,"say":"You have to wait for the slowest model, which takes 30 minutes, not 20."}],"hints":["The judging can only begin when all three are finished."],"solution":["$16 + 30 + 2 = 48$ minutes. The longest path through the arrows decides. More machines would not help anymore."]}
```

**A larger challenge.** Take one of your notebooks and cut it into three files: `prepare.py`, `train.py` and `judge.py`. Each one reads files and writes files. Then describe them in a `dvc.yaml`.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Only the depth of the trees has changed. Why does the step that loads the data not run?","options":[
  {"t":"Because it is so slow","why":"The pipeline does not know what is slow. It only compares fingerprints."},
  {"t":"Because its code, its settings and its inputs are the same as before","ok":true,"why":"So its fingerprint is the same, and the result lies on the shelf."},
  {"t":"Because data is loaded only once a day","why":"There is no such rule. If the date changed, it would run at once."}]},
 {"id":"q2","q":"A step asks inside its code for the date of today. What goes wrong?","options":[
  {"t":"The pipeline does not notice that this input has changed, and keeps an old result","ok":true,"why":"A hidden input. Hand the date in from outside, then it is part of the fingerprint."},
  {"t":"Nothing, that is good style","why":"Tomorrow you will get the result of today, and nobody will tell you."},
  {"t":"The computer cannot know the date","why":"It can. That is exactly the problem."}]},
 {"id":"q3","q":"The checking step finds 200 empty cells. What should the pipeline do?","options":[
  {"t":"Fill them with zero and go on","why":"This hides the problem and feeds the model with invented values."},
  {"t":"Skip the check this time","why":"Then the check has no purpose."},
  {"t":"Stop, tell a person, and leave the old model where it is","ok":true,"why":"Yesterday’s model is still useful. One that was trained on broken data is not."}]}
]
```

## Summary

- A pipeline is a row of steps with clear inputs and outputs.
- A fingerprint of code, settings and inputs tells which steps may rest.
- A change travels down to everything that depends on it.
- Every step has to say what it uses. Hidden inputs make old results look new.

## Further reading

- DVC, [Get started: data pipelines](https://doc.dvc.org/start/data-pipelines/data-pipelines): the official tour
- Sculley and others, [Machine learning: the high-interest credit card of technical debt](https://research.google/pubs/machine-learning-the-high-interest-credit-card-of-technical-debt/) (2014): why the model is the smallest part of the system
- joblib, [Memory](https://joblib.readthedocs.io/en/stable/memory.html): what it can do, and what to be careful about
