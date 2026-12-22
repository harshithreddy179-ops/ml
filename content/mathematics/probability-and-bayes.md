## What are we learning?

How to put numbers on uncertainty, and how to change your mind by the right amount when evidence arrives. That second part is Bayes’ theorem.

After this lesson you can:

- turn “how likely is this, given that …” into a calculation,
- explain why a positive test for a rare illness is so often a false alarm,
- update a belief step by step as evidence arrives.

## Why does it matter?

A classifier does not say “spam”. It says “spam, 0.93”. To use such a number you must know what it is a probability *of*, and how rare the thing was to begin with. Doctors, judges and engineers get this wrong in well-documented ways.

## The idea in plain words

A test for a rare illness finds 90% of ill people and clears 90% of healthy people. Yours is positive. How worried should you be?

Most people say 90%. Count instead. Of 1,000 people, 10 are ill, and 9 of them test positive. Of the 990 healthy ones, 99 also test positive. So there are 108 positive tests, and only 9 belong to ill people. That is about 8%.

::: idea Rare things stay unlikely after weak evidence
The test did help. It moved you from 1% to 8%. But a small error rate on a huge healthy group produces more alarms than the small ill group can.
:::

## See it happen

Every square is a person. Change how common the illness is, then how good the test is.

@lab bayes

1. Leave the test alone and raise the illness to 30%. The same positive result now means something quite different.
2. With a rare illness, compare the two dials for the test. Which one helps more?
3. Choose **Only positive tests**. You are now looking at exactly the people who matter for the question.

## The mathematics

A [[probability]] is a number from 0 to 1. For events $A$ and $B$:

- **Not:** $P(\text{not }A) = 1 - P(A)$
- **Or:** add $P(A)$ and $P(B)$, then subtract $P(A\text{ and }B)$, which was counted twice
- **[[conditional-probability|Conditional]]:** the share of $B$ in which $A$ also happens,

$$
P(A\mid B) = \frac{P(A\text{ and }B)}{P(B)}
$$

::: symbols
$P(A)$ | P of A | how probable the event $A$ is: 0 means never, 1 means always, 0.25 means one time in four
$P(A\text{ and }B)$ | P of A and B | how often both happen together
$P(A\mid B)$ | P of A given B | how often $A$ happens among the cases in which $B$ happened
:::

Of 100 days, 30 were cloudy, and on 12 of those it rained. Then $P(\text{rain}\mid\text{cloudy}) = 12/30 = 0.4$. The other 70 days do not matter for this question.

Read $\mid$ as “given”. It means *throw away everything outside $B$, then look again*.

**[[independence|Independent]]** events do not inform each other: $P(A\mid B) = P(A)$, which means $P(A\text{ and }B) = P(A)P(B)$.

**[[bayes-theorem|Bayes’ theorem]]** turns a condition round:

$$
P(\text{ill}\mid +) = \frac{P(+\mid\text{ill})\,P(\text{ill})}{P(+)}
$$

::: symbols
$+$ | positive | the test says “ill”
$P(\text{ill}\mid +)$ | ill, given positive | what you want to know
$P(+\mid\text{ill})$ | positive, given ill | what is printed on the packet of the test: how often it finds an ill person
$P(\text{ill})$ | ill | how common the illness is, before any test
$P(+)$ | positive | how often the test says “ill”, for ill and healthy people together
:::

| Name | Here | Value |
|---|---|---|
| Prior | How common the illness is | 0.01 |
| Likelihood | How often ill people test positive | 0.90 |
| Evidence | How often anyone tests positive | $0.9\cdot0.01+0.1\cdot0.99 = 0.108$ |
| Posterior | What you believe now | $0.009/0.108 \approx 0.083$ |

A [[random-variable|random variable]] is a number whose value depends on chance, such as the number of heads in ten tosses. The next lesson describes them.

::: check A test finds every ill person, and wrongly alarms 5% of the healthy ones. One person in 1,000 is ill. You test 20,000 people. What share of the alarms is real?
Count. 20 people are ill, and all of them test positive. Of the 19,980 healthy ones, 999 also test positive. So 20 of 1,019 alarms are real, about 2%. Even a test that misses nobody mostly raises false alarms when the illness is rare enough.
:::

## A worked example

A mailbox gets 40% spam. The word “prize” appears in 20% of spam and in 1% of real mail. A message contains “prize”.

- Spam with the word: $0.4\times0.20 = 0.080$
- Real with the word: $0.6\times0.01 = 0.006$

$$
P(\text{spam}\mid\text{prize}) = \frac{0.080}{0.086}\approx 0.93
$$

A second word multiplies in another pair of numbers, *if* you assume words are independent within each class. That assumption is false and works surprisingly well. The method is called naive Bayes, and you will build it in [a lesson of its own](#/learn/naive-bayes).

## Build it from scratch

```python Bayes by formula, and by counting a million people
import random

def posterior(prior, sensitivity, specificity):
    true_alarm = prior * sensitivity
    false_alarm = (1 - prior) * (1 - specificity)
    return true_alarm / (true_alarm + false_alarm)

print("formula   ", round(posterior(0.01, 0.9, 0.9), 4))

random.seed(1)
positive = ill_and_positive = 0
for _ in range(1_000_000):
    ill = random.random() < 0.01
    test = random.random() < (0.9 if ill else 0.1)
    positive += test
    ill_and_positive += ill and test
print("simulation", round(ill_and_positive / positive, 4))

belief = 0.01
for n in range(1, 4):
    belief = posterior(belief, 0.9, 0.9)
    print(f"after {n} positive tests: {belief:.3f}")
```

```output
formula    0.0833
simulation 0.0854
after 1 positive tests: 0.083
after 2 positive tests: 0.450
after 3 positive tests: 0.880
```

::: lines
def posterior … return true_alarm | `sensitivity` is how often ill people test positive, `specificity` how often healthy people test negative. The answer is the real alarms divided by all alarms
random.seed(1) … ill_and_positive += | Invent a million people. Each one is ill with probability 0.01, and tests positive with probability 0.9 or 0.1. Count all alarms, and count the real ones
print("simulation" | Close to the formula but not equal, because chance was at work
belief = … print(f"after | What you believe after one test is where you start before the next
:::

Yesterday’s posterior is today’s prior. The loop assumes that the tests make *independent* mistakes. If the same protein fools the test every time, repeating it teaches you nothing.

## The same thing with a library

```python Conditional probability in a table
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

print(pd.crosstab(df["island"], df["species"], normalize="index").round(2))
print(pd.crosstab(df["island"], df["species"], normalize="columns").round(2))
```

```output
species    Adelie  Chinstrap  Gentoo
island                              
Biscoe       0.26       0.00    0.74
Dream        0.45       0.55    0.00
Torgersen    1.00       0.00    0.00
species    Adelie  Chinstrap  Gentoo
island                              
Biscoe       0.29        0.0     1.0
Dream        0.37        1.0     0.0
Torgersen    0.34        0.0     0.0
```

::: lines
URL = … df = | The penguins again
normalize="index" | Count every combination, then divide each *row* by its total
normalize="columns" | The same counts, but each *column* divided by its total
:::

The first table is $P(\text{species}\mid\text{island})$ and each row adds to 1. The second is $P(\text{island}\mid\text{species})$ and each column adds to 1. All Gentoo live on Biscoe, but not all birds on Biscoe are Gentoo. Same counts, two different questions.

## Common mistakes

::: mistake Swapping the condition
$P(\text{positive}\mid\text{ill}) = 0.9$ is not $P(\text{ill}\mid\text{positive})$. Most murderers may own knives, but most knife owners are not murderers. In court this is called the prosecutor’s fallacy.
:::

- **Multiplying probabilities of dependent events.** Rain today and rain tomorrow are not independent.
- **Ignoring the base rate.** “99% accurate” says little until you know how rare the thing is.
- **The gambler’s fallacy.** After five heads, a fair coin still gives heads half the time.

## Try it yourself

```exercise
{"id":"given","level":1,"q":"Of 200 mails, 80 are spam. The word “free” stands in 20 of the spam mails. What is $P(\\text{free}\\mid\\text{spam})$?","answer":0.25,"tolerance":0.001,"slips":[{"value":0.1,"say":"That is the share among all mails. “Given spam” means: look only at the 80 spam mails."},{"value":25,"say":"Right idea. A probability is a number between 0 and 1."}],"hints":["Throw away everything that is not spam. How many mails are left?","20 of these 80."],"solution":["Only the 80 spam mails count: $20 / 80 = 0.25$."]}
```

```exercise
{"id":"indep","level":2,"q":"A server fails on 1% of days, independently of a second identical server. On what percentage of days do both work?","answer":98.01,"tolerance":0.001,"slips":[{"value":98,"say":"Very close. That subtracts the days when both fail twice."},{"value":99.99,"say":"That is the chance that at least one works."}],"hints":["The chance that one works is 0.99.","Independent, so multiply."],"solution":["$0.99\\times0.99 = 0.9801$, which is 98.01%."]}
```

```exercise
{"id":"fraud","level":3,"q":"1 in 500 payments is fraud. A detector catches 95% of fraud and wrongly flags 2% of honest payments. Out of 100 flagged payments, about how many are fraud?","answer":8.7,"tolerance":0.3,"slips":[{"value":95,"say":"That is the chance of a flag given fraud. Turn it round."},{"value":0.19,"say":"That is the share of all payments that are caught fraud, in percent. Divide by all flagged ones."}],"hints":["Imagine 50,000 payments. How many are fraud?","95 caught frauds, and 2% of 49,900 honest ones."],"solution":["Out of 50,000: 100 frauds, 95 caught. Honest: 49,900, of which 998 are flagged.","$95/(95+998) \\approx 0.087$, so about 8.7 in 100."]}
```

**A larger challenge.** In the notebook, simulate a famous game show. A prize is behind one of three doors. You pick a door, the host opens another one that is empty, and you may switch. Play 100,000 rounds always staying and 100,000 always switching. Then explain the result with Bayes’ theorem.

## Check your understanding

```quiz
[
 {"id":"q1","q":"The test stays the same but the illness becomes ten times as common. A positive result now means","options":[
  {"t":"the same as before","why":"That is true of the test’s error rates, not of what a result means."},
  {"t":"illness is less likely","why":"The other way round."},
  {"t":"illness is more likely","ok":true,"why":"More of the alarms are real, because there are more ill people to find."}]},
 {"id":"q2","q":"$P(A\\mid B) = P(A)$. What does this say?","options":[
  {"t":"A and B are independent","ok":true,"why":"Knowing B does not change your belief about A."},
  {"t":"A and B cannot happen together","why":"Then $P(A\\mid B)$ would be 0."},
  {"t":"A causes B","why":"Probability alone never says that."}]},
 {"id":"q3","q":"In Bayes’ theorem, what is the prior?","options":[
  {"t":"The first data point you see","why":"Data enters through the likelihood."},
  {"t":"What you believed before this evidence","ok":true,"why":"Often simply how common the thing is."},
  {"t":"The probability of the evidence","why":"That is the denominator."}]}
]
```

## Summary

- “Given” means: shrink the world to the cases that fit, then count.
- $P(A\mid B)$ and $P(B\mid A)$ answer different questions.
- Bayes: prior times likelihood, divided by all the ways the evidence could occur.
- When confused, imagine 1,000 people.

## Further reading

- [3Blue1Brown: Bayes theorem](https://www.3blue1brown.com/lessons/bayes-theorem).
- [Seeing Theory](https://seeing-theory.brown.edu/), interactive probability from Brown University.
