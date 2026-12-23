## What are we learning?

How to let a computer check every change of your project, so that broken data and broken models never reach a real person.

After this lesson you can:

- write tests for data, for the behaviour of a model and for its quality,
- explain why “it runs without an error” says almost nothing about a model,
- set up a robot on GitHub that runs all tests after every change,
- decide which tests you need, and which are only a burden.

## Why does it matter?

Ordinary software usually breaks loudly: an error message, a white page. A model breaks quietly. If somebody swaps a sign, if a sensor sends Fahrenheit, if a file was loaded twice, the program still starts, and it still gives a number. It is only the wrong number. So we need checks that look at the numbers, and we need them **before** the change goes live, not after the first complaint.

## The idea in plain words

A [[unit-test|test]] is a small program that makes a claim about your program: “rain must cost rides”. If the claim is true, nothing happens. If not, the test shouts.

For machine learning, there are three kinds:

- **Tests of the data**: no empty cells, only possible values, no day twice.
- **Tests of the behaviour**: things that every sensible model does. Rain costs rides. A review with “not” in it changes its meaning. The answer does not depend on the colour of the button.
- **Tests of the quality**: the model has to be better than a simple rule, on data that it has not seen.

Tests only help if they are really run. So a robot does it, after every single change, before anybody may use it. This is called [[continuous-integration|continuous integration]], CI for short. If the robot also puts the change live when all tests are green, people speak of continuous deployment, CD.

::: analogy The checklist of a pilot
A pilot with twenty years of experience goes through the same list before every flight: flaps, fuel, doors. Not because they do not know how to fly, but because everybody forgets something at some point. The list was not thought up at a desk. Behind many of its lines there is a day on which exactly this went wrong.
:::

## See it happen

@lab checks

1. Switch on only “The program starts”. How many of the five broken changes go live?
2. Now find for each broken change one test that stops it.
3. What is the smallest set that stops all five, and lets the good one through?

## The mathematics

Suppose a test notices a certain mistake with the chance $d$. With several tests that look at different things, the mistake has to slip through **all** of them:

$$
P(\text{slips through}) = (1 - d_1)(1 - d_2) \cdots (1 - d_k)
$$

::: symbols
$d_i$ | d i | the chance that test number i notices the mistake
$k$ | k | the number of tests
$1 - d_i$ | one minus d i | the chance that it does not notice it
:::

But every test also makes false alarms. If each one shouts without reason in 1 of 100 cases, then with 50 such tests, about four of ten changes are stopped for nothing ($1 - 0.99^{50} = 39\%$). Soon nobody listens anymore. So a good test is not only strict. It is **quiet** when everything is fine.

::: check Two tests each notice 90% of all mistakes. One friend says: together 99%. Another says: perhaps only 90%. Who is right?
Both can be. If the tests look at different things, it is 99%. If both look at the same column in the same way, the second one adds nothing. So choose tests that are as different as possible.
:::

## A worked example

You want to test a model that says whether a film review is friendly. You cannot test all sentences in the world. But you can write down claims:

| Claim | How to test it |
|---|---|
| “Great film” is friendly | One fixed example |
| The name of the film does not matter | Exchange the name. The answer must stay the same |
| “not” turns the meaning around | “good” against “not good”. The answer must fall |
| It is better than counting nice words | Compare on 500 fresh reviews |

The two in the middle need no correct answers at all! They only compare the model with itself. That makes them cheap, and you can create thousands of them.

## Build it from scratch

Five tests, and five versions of our bike project. Four of them are broken in ways that really happen.

```python A gatekeeper for models
import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL)
days = days[days.date < "2012-09-01"].reset_index(drop=True)
DAY = pd.DataFrame([dict(temp=15.0, humidity=60, wind=12.0, sky="clear", workday=1)])

def train(days):
    recent = days.tail(180)
    X = numbers(recent)
    return np.linalg.solve(X.T @ X + 0.1 * np.eye(X.shape[1]), X.T @ recent.rides)

def numbers(days):
    t = days.temp / 10
    return np.column_stack([np.ones(len(days)), t, t**2, t**3, days.humidity / 100, days.wind / 10,
                            days.sky == "wet", days.workday]).astype(float)

def predict(weights, days):
    return numbers(days) @ weights

# --- tests of the data
def test_no_holes(days, model):
    assert days.notna().all().all(), "there are empty cells"

def test_possible_values(days, model):
    assert days.temp.between(-30, 50).all(), f"a temperature of {days.temp.max():.0f} degrees"

def test_no_double_days(days, model):
    assert days.date.is_unique, f"{days.date.duplicated().sum()} days appear twice"

# --- tests of the model
def test_rain_costs_rides(days, model):
    assert predict(model, DAY.assign(sky="wet"))[0] < predict(model, DAY)[0], "rain brings riders"

def test_better_than_last_week(days, model):
    exam, week = days.tail(28), days.rides.shift(7).tail(28)
    ours, simple = abs(predict(model, exam) - exam.rides).mean(), abs(week - exam.rides).mean()
    assert ours < simple, f"error {ours:.0f}, but copying last week gives {simple:.0f}"

tests = [f for name, f in list(globals().items()) if name.startswith("test_")]

def check(title, days, train=train):
    """Would this change be allowed to go live?"""
    model = train(days.iloc[:-28].dropna())
    problems = []
    for test in tests:
        try:
            test(days, model)
        except AssertionError as error:
            problems.append(f"{test.__name__}: {error}")
    print(f"{title}: {'GOES LIVE' if not problems else 'stopped'}")
    for problem in problems:
        print("   ", problem)

check("as it is", days)
warm = days.copy()
warm.loc[400:, "temp"] = warm.loc[400:, "temp"] * 1.8 + 32
check("Fahrenheit since day 400", warm)
check("one file loaded twice", pd.concat([days, days.tail(90)], ignore_index=True))
check("rain has the wrong sign", days, lambda d: train(d) * np.array([1, 1, 1, 1, 1, 1, -1, 1]))
check("trained on the oldest days", days, lambda d: train(d.head(180)))
```

```output
as it is: GOES LIVE
Fahrenheit since day 400: stopped
    test_possible_values: a temperature of 90 degrees
    test_better_than_last_week: error 564, but copying last week gives 546
one file loaded twice: stopped
    test_no_double_days: 90 days appear twice
rain has the wrong sign: stopped
    test_rain_costs_rides: rain brings riders
trained on the oldest days: stopped
    test_better_than_last_week: error 2163, but copying last week gives 546
```

::: lines
def test_possible_values(days, model): | A test of the data. No table of correct answers is necessary, only common sense
def test_rain_costs_rides(days, model): | A test of the behaviour. The same day twice, once dry and once wet
def test_better_than_last_week(days, model): | A test of the quality. Whoever is worse than copying last week does not need a model
tests = [f for name, f in list(globals().items()) if name.startswith("test_")] | Collects all functions whose name begins with test_. The tool pytest does it in the same way
except AssertionError as error: | assert raises this error when its claim is false. We write it down and go on, so that we see all problems at once
check("rain has the wrong sign", | One minus sign too many. The program runs perfectly, and only one of the five tests notices
:::

Notice that the wrong sign was not found by the test of the quality. There was hardly any rain in the last 28 days. A single number, such as the mean error, hides such things.

## The same thing with a library

In practice you use `pytest`. You write functions that begin with `test_` into a file that begins with `test_`, and that is all.

```text test_model.py
import pytest
from app import predict

@pytest.mark.parametrize("temp", [0, 10, 20, 30])
def test_rain_costs_rides(temp):
    assert predict(temp, "wet") < predict(temp, "clear")

def test_never_below_zero():
    assert predict(-30, "clear") >= 0
```

```text What pytest says when somebody has swapped a sign (shortened)
>       assert predict(temp, "wet") < predict(temp, "clear")
E       AssertionError: assert 6700 < 5100
FAILED test_model.py::test_rain_costs_rides[30]
4 failed, 1 passed in 0.02s
```

And this file tells GitHub to run everything after every change. It is free for public projects.

```text .github/workflows/check.yml
name: check
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
      - run: pip install -r requirements.txt pytest
      - run: pytest
```

Read it from top to bottom: when somebody pushes a change, borrow a fresh computer, fetch the project, install Python and the packages, run the tests. A green tick or a red cross appears next to the change. The fresh computer is worth a lot: “it works on mine” no longer counts.

This website is made in the same way. Every program that you see here was run by such a checker, and its output was compared with the one on the page.

## Common mistakes

::: mistake Making the test fit the mistake
The test fails, the release is in an hour, and somebody raises the limit from 700 to 900. Now it is green, and worthless. If a limit really has to change, then write down why, and let a second person look at it.
:::

- **Testing for an exact number.** `assert error == 698.2` breaks with every new version of a library. Test for limits: better than the simple rule, at most 5% worse than the last model.
- **Tests that need two hours.** Then nobody runs them. Keep a small dataset for the quick tests, and do the long ones at night.
- **Tests that depend on chance.** Set the seed. A test that sometimes fails teaches everybody to press “try again”.

## Try it yourself

```exercise
{"id":"slip","level":1,"q":"Three tests that look at different things notice a mistake with the chances 50%, 60% and 80%. In how many percent of all cases does it slip through?","answer":4,"tolerance":0.1,"slips":[{"value":24,"say":"That is the chance that all three notice it. For slipping through, multiply the chances of not noticing."},{"value":96,"say":"That is the chance that at least one notices it."}],"hints":["$0.5 \\times 0.4 \\times 0.2$"],"solution":["$0.5 \\times 0.4 \\times 0.2 = 0.04$, that is $4$%."]}
```

```exercise
{"id":"alarms","level":2,"q":"You have 20 tests, and each one gives a false alarm in 2% of all runs. In how many percent of the good changes does at least one test shout for nothing? Round to whole numbers.","answer":33,"tolerance":1,"slips":[{"value":40,"say":"Adding counts the cases with two alarms twice. Calculate the chance that all are quiet first."},{"value":67,"say":"That is the chance that all of them are quiet."}],"hints":["All quiet: $0.98^{20}$."],"solution":["$0.98^{20} = 0.668$. So one change in three, $33$%, is stopped for no reason."]}
```

```exercise
{"id":"cost","level":3,"q":"Without tests, 8 of 100 changes break something, and repairing one costs 5 hours. Your tests catch 75% of them (then the repair takes only half an hour), but waiting for them and looking after them costs 0.1 hours for every change. How many hours do you save with 100 changes?","answer":17,"tolerance":0.2,"slips":[{"value":27,"say":"Do not forget that the tests cost 0.1 hours for each of the 100 changes."},{"value":20,"say":"The 6 mistakes that were caught still need half an hour each."}],"hints":["Without tests: $8 \\times 5 = 40$ hours.","With tests: $2 \\times 5 + 6 \\times 0.5 + 100 \\times 0.1$."],"solution":["With tests: $10 + 3 + 10 = 23$ hours. $40 - 23 = 17$ hours saved."]}
```

**A larger challenge.** Put one of your projects on GitHub, with three tests and the file `check.yml`. Then break something on purpose and watch the red cross appear.

## Check your understanding

```quiz
[
 {"id":"q1","q":"The program starts, answers in time and shows no error. What do you know about the model in it?","options":[
  {"t":"It works","why":"In the laboratory, all broken models did exactly this."},
  {"t":"Its predictions are at least plausible","why":"Nobody has looked at them yet."},
  {"t":"Almost nothing","ok":true,"why":"Models break quietly. You need tests that look at the numbers."}]},
 {"id":"q2","q":"Which test needs no correct answers?","options":[
  {"t":"Exchange the name of the film, the answer must stay the same","ok":true,"why":"The model is compared with itself. So you can make thousands of such tests."},
  {"t":"At least 90% of the reviews must be right","why":"For that you need reviews with known answers."},
  {"t":"The error must be below that of the old model","why":"To calculate an error, you need the truth."}]},
 {"id":"q3","q":"A new model has a smaller mean error, but fails the test “rain costs rides”. What do you do?","options":[
  {"t":"Delete the test, the error is what counts","why":"The mean hides that the model is wrong on every rainy day."},
  {"t":"Stop it and find the reason","ok":true,"why":"Something in the data or the code is wrong. On the next rainy day it would show."},
  {"t":"Let it go live and wait for rain","why":"Then your customers do the testing."}]}
]
```

## Summary

- Models break quietly. Test the data, the behaviour and the quality.
- Many tests need no correct answers: they compare the model with itself.
- A robot runs all tests after every change, on a fresh computer.
- Few, different and quiet tests are better than many loud ones.

## Further reading

- GitHub, [Building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python): the official guide
- pytest, [Get started](https://docs.pytest.org/en/stable/getting-started.html): five minutes to the first test
- Ribeiro and others, [Beyond accuracy: behavioral testing of NLP models with CheckList](https://arxiv.org/abs/2005.04118) (2020): where the idea of testing claims about language comes from
