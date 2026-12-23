## What are we learning?

When to calculate predictions the night before, when to calculate them on demand, and why a server that is always busy is a bad idea.

After this lesson you can:

- choose between batch and live prediction for a given problem,
- explain why waiting times explode when a server is nearly full,
- read a median, a 95th and a 99th percentile,
- estimate how many servers you need.

## Why does it matter?

Two services use the same model. One answers in the blink of an eye, the other makes people wait for four seconds now and then, and they leave. The difference is not the model. It is **when** the work is done, and how much room there is for a rush. These are decisions that cost nothing at the beginning, and a lot when they were wrong.

## The idea in plain words

**Batch**: every night, calculate the predictions for everybody, and write them into a table. In the morning, the app only has to look them up. **Live** (or real-time): calculate the moment somebody asks.

Batch is simpler, cheaper, and if something breaks at 3 a.m., you can repair it before breakfast. But it works only if you know the inputs beforehand. Who buys what next week? Batch. Is this card payment a fraud? Live, there is no table for a payment that did not exist a second ago. Many systems mix both: they prepare everything slow at night, and do only the last quick step live.

If you calculate live, people arrive when they want to, not one after another at nice distances. Sometimes three come in the same moment, and two have to wait. The time until the answer is there is called [[latency|latency]]. How many requests per second a system can take is its [[throughput|throughput]].

::: analogy The bakery
Bread is baked at night, because everybody knows that it will be needed. That is batch. A birthday cake with a name on it is made to order. That is live. And now think of the queue: with one shop assistant who is busy for half of the time, you hardly ever wait. If they are busy for 95% of the time, there is a line out of the door every day, although they could *just about* serve everybody.
:::

## See it happen

@lab queue

1. Raise the requests from 8 to 9 and then to 9.5 per second. What happens to the median, and what to the slowest 1%?
2. Compare 8 requests with one server, and then 40 requests with five servers. Each server is equally busy. Is the waiting equally long, too?
3. Go back to one server. What helps more: halving the time that the model needs, or a second server?

## The mathematics

If $\lambda$ people arrive every second and each one needs $s$ seconds, then one server is busy for the share $\rho = \lambda s$ of the time. For arrivals by pure chance, the mean time until the answer is

$$
T = s + \frac{\rho \, s}{2\,(1 - \rho)}
$$

::: symbols
$T$ | T | the mean time from the question to the answer
$s$ | s | the time that the model needs for one request
$\lambda$ | lambda | how many requests arrive in a second
$\rho$ | rho | how busy the server is, between 0 and 1
:::

Look at the bottom of the fraction. If the server is half busy, $1 - \rho$ is 0.5. If it is busy for 95% of the time, it is 0.05, ten times smaller, and the waiting becomes much longer. At $\rho = 1$, the line never ends.

::: check Your server is busy for 90% of the time. Somebody says: “Great, only 10% is wasted!” What do you answer?
That these 10% are the reason why anybody gets an answer in time. They are the room for the next rush, not waste.
:::

## A worked example

The model needs 0.1 seconds, and 9 requests arrive per second.

1. The server is busy for $9 \times 0.1 = 0.9$ of the time.
2. The mean waiting before it is your turn: $0.9 \times 0.1 / (2 \times 0.1) = 0.45$ seconds.
3. Together with your own calculation: $0.55$ seconds. More than four fifths of the time is spent waiting in line.

And that is only the mean. The program below shows that one person in a hundred waits longer than two seconds. That is why services are judged by their slowest 5% or 1%, the [[percentile|percentiles]] p95 and p99, and not by the mean.

## Build it from scratch

Fifty thousand people, one server, one line.

```python How long do people wait?
import random

SERVICE = 0.1  # the model needs 0.1 seconds for each request
rng = random.Random(0)

def times(per_second, people=50_000):
    """How long does each person wait for an answer? One server, one queue."""
    clock = free = 0.0
    waited = []
    for _ in range(people):
        clock += rng.expovariate(per_second)  # somebody arrives
        start = max(clock, free)              # is the server still busy?
        free = start + SERVICE
        waited.append(free - clock)
    return sorted(waited)

def percentile(ordered, p):
    return ordered[int(len(ordered) * p / 100)]

print("requests   busy    mean  median    p95    p99")
for per_second in (1, 5, 8, 9, 9.5):
    t = times(per_second)
    row = [sum(t) / len(t)] + [percentile(t, p) for p in (50, 95, 99)]
    print(f"{per_second:4}/s {per_second * SERVICE:9.0%}",
          *[f"{v:6.2f}" for v in row], "seconds")
```

```output
requests   busy    mean  median    p95    p99
   1/s       10%   0.11   0.10   0.16   0.20 seconds
   5/s       50%   0.15   0.10   0.31   0.44 seconds
   8/s       80%   0.30   0.23   0.76   1.13 seconds
   9/s       90%   0.57   0.41   1.57   2.42 seconds
 9.5/s       95%   0.98   0.70   2.87   3.85 seconds
```

::: lines
clock += rng.expovariate(per_second) | Pure chance: the next person comes after a random time, on average 1 / per_second
start = max(clock, free) | Either the server is free when somebody arrives, or they wait until it is
waited.append(free - clock) | From the question to the finished answer
return ordered[int(len(ordered) * p / 100)] | The value that p% of the people do not exceed
:::

Compare the mean with the formula: at 9 requests per second, it says 0.55. The simulation finds nearly the same.

## The same thing with a library

Why is batch so much cheaper? Because libraries are made for whole tables. Asking a model for one row costs nearly as much as asking for a thousand.

```python One row at a time, or all together
from time import perf_counter

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL)
X = days[["temp", "humidity", "wind", "sky", "workday"]]
columns = make_column_transformer((OneHotEncoder(), ["sky"]), remainder="passthrough")
model = make_pipeline(columns, HistGradientBoostingRegressor(random_state=0))
model.fit(X, days.rides)

def seconds(work):
    start = perf_counter()
    work()
    return perf_counter() - start

model.predict(X)  # the first call is slower, so do not measure it
singly = seconds(lambda: [model.predict(X[i:i + 1]) for i in range(200)]) / 200
together = seconds(lambda: model.predict(X)) / len(X)
print("one request at a time needs less than 0.1 s:", singly < 0.1)
print("all days in one call: more than 50 times faster for each day:",
      singly > 50 * together)
```

```output
one request at a time needs less than 0.1 s: True
all days in one call: more than 50 times faster for each day: True
```

::: lines
model.predict(X)  # the first call is slower | The first call prepares things. If you measure it, you measure the wrong thing
singly = seconds( | 200 separate calls, as in a live service
together = seconds( | One call with all 731 days, as in a nightly batch
:::

On our computer, the big call was about 400 times faster per day. Most of a small call is not calculating, but preparing. Live services use this trick, too: they wait for a few milliseconds, collect the requests that arrive, and send them through the model together. In the lesson on [serving language models](#/learn/serving) you saw the most refined form of it.

A nightly batch is often no more than one line in the timetable of a computer:

```text Every night at 3 a.m. (a line for cron, on Linux)
0 3 * * *  cd /srv/bikes && python predict_tomorrow.py
```

## Common mistakes

::: mistake Live because it sounds modern
“We need real-time AI!” Ask what happens if the prediction is six hours old. If the answer is “nothing”, take a nightly table. It cannot fail in the middle of the day, and you can look at all predictions before anybody sees them.
:::

- **Measuring only the mean.** The angry customers are in the last 1%.
- **Measuring with polite requests.** One after another, in a loop, there is never a line. Real people come at the same time.
- **An old table without a date.** If the nightly program fails, yesterday’s predictions look like today’s. Write the date next to them, and check it.

## Try it yourself

```exercise
{"id":"busy","level":1,"q":"A model needs 0.04 seconds for each request, and 15 requests arrive per second. For what percentage of the time is one server busy?","answer":60,"tolerance":0.5,"slips":[{"value":0.6,"say":"The number is right as a share. The question asks for percent."},{"value":375,"say":"Multiply, do not divide: 15 pieces of work with 0.04 seconds each."}],"hints":["$\\rho = \\lambda s$"],"solution":["$15 \\times 0.04 = 0.6$, so 60% of the time."]}
```

```exercise
{"id":"mean","level":2,"q":"The same server: 0.04 seconds, 15 requests per second. How many milliseconds does an answer take on average, waiting included?","answer":70,"tolerance":1,"slips":[{"value":30,"say":"That is only the waiting. The calculation itself comes on top."},{"value":100,"say":"Do not forget the 2 at the bottom of the fraction."}],"hints":["Waiting: $0.6 \\times 0.04 / (2 \\times 0.4)$ seconds.","That is 0.03 seconds. Now add the 0.04."],"solution":["$0.04 + 0.03 = 0.07$ seconds, that is 70 milliseconds."]}
```

```exercise
{"id":"servers","level":3,"q":"In the evening, 120 requests arrive per second, and each needs 0.05 seconds. No server should be busy for more than 70% of the time. How many servers do you need at least?","answer":9,"tolerance":0.4,"slips":[{"value":6,"say":"With 6 servers, all of them are busy for 100% of the time. The line never ends."},{"value":8,"say":"6 / 0.7 is 8.57. With 8 servers, each is busy for 75%."}],"hints":["All the work together: $120 \\times 0.05 = 6$ servers, fully busy.","$6 / 0.7$, and then round up."],"solution":["$6 / 0.7 = 8.57$, so 9 servers. Each one is then busy for 67% of the time."]}
```

**A larger challenge.** Change the program so that two servers share one line. Then compare it with two separate lines, in which people have to choose one when they arrive. Which plan has the better 99th percentile?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which of these needs live predictions?","options":[
  {"t":"Which customers get a letter next month","why":"Everything is known days before. A table is enough."},
  {"t":"Whether a card payment is a fraud","ok":true,"why":"The payment did not exist a second ago, and the shop is waiting."},
  {"t":"How much bread to bake tomorrow","why":"This is known the evening before. The bakery is even the picture for batch."}]},
 {"id":"q2","q":"The mean is 0.2 seconds, and the 99th percentile is 4 seconds. What does that mean?","options":[
  {"t":"One person in a hundred waits for 4 seconds or longer","ok":true,"why":"On a site with a million visits a day, these are ten thousand angry moments."},
  {"t":"99% of all people wait for 4 seconds","why":"The other way round: 99% wait for less than 4 seconds."},
  {"t":"The measurement must be wrong","why":"Such numbers are normal. The mean simply hides the end of the line."}]},
 {"id":"q3","q":"A server is busy for 95% of the time, and people complain. What helps most?","options":[
  {"t":"Nothing, 95% is still below 100%","why":"The waiting grows with 1 / (1 − ρ). Close to 100% it explodes."},
  {"t":"Asking people to come at other times","why":"It would help a little, but you cannot order people about."},
  {"t":"A second server, or a model that needs half the time","ok":true,"why":"Both bring the server down to about 48%, and the line nearly disappears."}]}
]
```

## Summary

- Batch if the inputs are known in time. Live if they are not. A mix is often best.
- Waiting explodes when a server is nearly full. Leave room for the rush.
- Judge a service by its slowest 5% and 1%, not by its mean.
- Models work much faster on many rows at once.

## Further reading

- Google, [Rules of machine learning](https://developers.google.com/machine-learning/guides/rules-of-ml/): 43 short rules from practice
- Dean and Barroso, [The tail at scale](https://research.google/pubs/the-tail-at-scale/) (2013): why the slowest 1% decide
- Chip Huyen, [Real-time machine learning: challenges and solutions](https://huyenchip.com/2022/01/02/real-time-machine-learning-challenges-and-solutions.html): how companies move from batch to live
