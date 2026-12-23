## What are we learning?

How to read a research paper about machine learning without getting lost, and without believing everything in it.

After this lesson you can:

- read a paper in three rounds, and stop early if it is not worth your time,
- find the one claim that matters and the evidence for it,
- check with a few lines of code whether the numbers can be true,
- recognise the most common weak spots.

## Why does it matter?

Everything in this course was once a paper: gradient boosting, attention, diffusion. New ideas appear there first, often months before anybody explains them in simple words. Whoever can read papers no longer has to wait for a course. But papers are not schoolbooks. They are written by people who want to convince others, for readers who already know a lot. Nobody understands them at the first reading. The people who seem to do so have only learned **what to skip**.

## The idea in plain words

Do not read a paper from the first word to the last. Read it in three rounds, as Srinivasan Keshav suggests in a well-known short text:

1. **Ten minutes.** Title, abstract, pictures, tables, conclusion. What do they claim? Is it interesting for you? Most papers end here, and that is fine.
2. **One hour.** Read everything, but skip the proofs. Mark what you do not understand. At the end, you should be able to explain the main idea to a friend.
3. **Half a day or more.** Only for the few that you really need. Think as if you had to build it yourself. At each step, ask: why like this? What did they not say?

A [[preprint|preprint]] is a paper that its authors have put online themselves, for example on arXiv. Nobody has checked it. With [[peer-review|peer review]], two to four experts have read it before it appeared at a conference or in a journal. That is better, but no guarantee either.

::: analogy The house for sale
The abstract is the advert: bright, spacious, near the park. The pictures were taken on a sunny day. A careful buyer goes there, opens the tap, looks into the cellar, and asks why there is no picture of the north side. They do not think that the seller is lying. They only want to know what they are buying.
:::

## See it happen

@lab paper

1. Read the invented paper once, at normal speed. Would you have believed it?
2. Now look at every number and ask: compared with what?
3. Try to find all seven weak spots without marking a harmless sentence.

## The mathematics

One question costs a minute and disarms many papers: *how sure can they be about this number at all?* If a method got a share $\hat p$ right on $n$ test cases, then the true value lies roughly within

$$
\hat p \pm 2 \sqrt{\frac{\hat p\,(1 - \hat p)}{n}}
$$

::: symbols
$\hat p$ | p hat | the share that was right in the test, for example 0.92
$n$ | n | the number of test cases
$\sqrt{\dots}$ | square root | the standard error. Four times as many cases halve it
:::

If two methods lie closer together than this, the table alone does not show that one is better.

::: check “Our method reaches 92.4%, the best so far reached 91.8%.” What is the first thing you look for?
The number of test cases, and how often they trained. With 500 cases, a gap of 0.6 points is 3 cases.
:::

## A worked example

Take the claim above, tested on 500 cases.

1. $\hat p = 0.924$, so $\hat p (1 - \hat p) = 0.0702$.
2. Divided by 500: 0.00014. The root: 0.0118.
3. Two times that: 2.4 percentage points. So the true value is somewhere between 90.0% and 94.8%.
4. The old method with 91.8% lies in the middle of this range.

The new method *may* be better. The paper has not shown it.

A second trick needs only a pocket calculator. 28 people gave whole marks from 1 to 5, and the paper reports a mean of 3.45. Then the sum of all marks would be $3.45 \times 28 = 96.6$. But a sum of whole numbers is whole. 96 gives 3.43, and 97 gives 3.46. **Nobody can get 3.45.** Something was copied wrongly, or some people are missing. This check is called the GRIM test.

## Build it from scratch

Both checks fit into a few lines.

```python Two questions for every table
from math import sqrt

def interval(right, n, z=1.96):
    """Wilson's 95% interval for a share: which true values fit what was counted?"""
    p = right / n
    middle = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return middle - half, middle + half

def possible(mean, people, places=2):
    """Can whole numbers from this many people have this mean at all?"""
    total = round(mean * people)
    return any(round(t / people, places) == mean for t in (total - 1, total, total + 1))

print("A paper reports: ours 92.4%, theirs 91.8%")
for n in (500, 2_000, 10_000, 100_000):
    (a, b), (c, d) = interval(0.918 * n, n), interval(0.924 * n, n)
    print(f"   tested on {n:7,}: theirs {a:.1%} to {b:.1%}, ours {c:.1%} to {d:.1%}")

print("28 people gave whole marks from 1 to 5. Possible means?")
for mean in (3.57, 3.61, 3.45, 3.75):
    print("  ", mean, "possible" if possible(mean, 28) else "IMPOSSIBLE")
```

```output
A paper reports: ours 92.4%, theirs 91.8%
   tested on     500: theirs 89.1% to 93.9%, ours 89.7% to 94.4%
   tested on   2,000: theirs 90.5% to 92.9%, ours 91.2% to 93.5%
   tested on  10,000: theirs 91.2% to 92.3%, ours 91.9% to 92.9%
   tested on 100,000: theirs 91.6% to 92.0%, ours 92.2% to 92.6%
28 people gave whole marks from 1 to 5. Possible means?
   3.57 possible
   3.61 possible
   3.45 IMPOSSIBLE
   3.75 possible
```

::: lines
def interval(right, n, z=1.96): | A little more exact than the formula above. It also works close to 0% and 100%
def possible(mean, people, places=2): | The GRIM test. We try the whole numbers around the sum
return any(round(t / people, places) == mean | Is there any sum that gives exactly this mean after rounding?
for n in (500, 2_000, 10_000, 100_000): | The same two percentages, with more and more test cases
:::

With 500 cases, the two ranges lie almost on top of each other. Only with 100,000 do they no longer touch.

## The same thing with a library

```python The interval with SciPy
from scipy.stats import binomtest

result = binomtest(462, 500)
low, high = result.proportion_ci(confidence_level=0.95, method="wilson")
print(f"462 of 500 right: {result.statistic:.1%}, between {low:.1%} and {high:.1%}")
```

```output
462 of 500 right: 92.4%, between 89.7% and 94.4%
```

::: lines
result = binomtest(462, 500) | 462 right answers out of 500
result.proportion_ci(confidence_level=0.95, method="wilson") | The same formula as in our own function
:::

And here is a list for the second round. If a good paper is in front of you, you will find an answer to most of these questions.

| Question | A good sign | A warning sign |
|---|---|---|
| Compared with what? | A strong rival, adjusted with the same care | Only an old method with standard settings |
| How was the data split? | By person, by time | “At random”, although pieces belong together |
| How many runs? | Several seeds, with the spread | One number, one run |
| Which part helps? | Each part was removed once | Three ideas at once, and one gets the praise |
| Where does it fail? | A section about limitations | “Solves the problem” |
| Can I check it? | Code and data are online | “Available on request” |

## Common mistakes

::: mistake Getting stuck on page two
There is a formula that you do not understand, so you stop, look up a book, and after three hours you are still on page two. Go on! Often the next picture explains it, or it turns out that you do not need it. Put a question mark at the edge and come back in the third round.
:::

- **Believing the abstract.** It names the best number under the best conditions. The table on page 7 shows the rest.
- **Looking for mistakes only.** Every paper has weak spots. Always ask also: what can I learn from it?
- **Reading without writing.** Three sentences for each paper are enough: What is the claim? What is the evidence? What do I not believe yet?

## Try it yourself

```exercise
{"id":"cases","level":1,"q":"A method gets 85.0% right, the best rival 84.2%, both on the same 1,000 test pictures. How many pictures is the new one better by?","answer":8,"tolerance":0.1,"slips":[{"value":0.8,"say":"These are percentage points. How many pictures of 1,000 is that?"},{"value":850,"say":"That is how many pictures it got right altogether."}],"hints":["0.8% of 1,000"],"solution":["$0.008 \\times 1000 = 8$ pictures. An impressive table looks smaller at once."]}
```

```exercise
{"id":"width","level":2,"q":"A method has 80% right on 400 cases. How many percentage points up and down is the uncertainty, by the formula with the 2?","answer":4,"tolerance":0.05,"slips":[{"value":2,"say":"That is one standard error. The formula takes two of them."},{"value":0.04,"say":"Right as a share. The question asks for percentage points."}],"hints":["$0.8 \\times 0.2 / 400 = 0.0004$","The root of it is 0.02."],"solution":["$2 \\times 0.02 = 0.04$, that is $4$ percentage points: between 76% and 84%."]}
```

```exercise
{"id":"grim","level":3,"q":"In a study, 15 people gave whole marks. Four papers report these means: 3.47, 3.52, 3.60 and 3.73. Which one is impossible?","answer":3.52,"tolerance":0.004,"slips":[{"value":3.47,"say":"52 / 15 = 3.4667, rounded 3.47. Possible."},{"value":3.6,"say":"54 / 15 = 3.60 exactly."},{"value":3.73,"say":"56 / 15 = 3.7333, rounded 3.73. Possible."}],"hints":["Calculate 52/15, 53/15, 54/15, 55/15 and 56/15."],"solution":["The possible means are 3.47, 3.53, 3.60, 3.67 and 3.73. So $3.52$ cannot be right."]}
```

**A larger challenge.** Take the paper [Dropout](https://jmlr.org/papers/v15/srivastava14a.html) (2014). Do only the first round, with a clock: ten minutes. Then write three sentences: claim, evidence, doubt. After that, look at our lesson on [training deep networks](#/learn/training-deep-networks) again.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What do you do in the first ten minutes?","options":[
  {"t":"Read the introduction carefully, word by word","why":"Then the time is over, and you do not know the result yet."},
  {"t":"Check the proofs","why":"This belongs to the third round, and only for a few papers."},
  {"t":"Look at title, abstract, pictures, tables and conclusion, and decide whether to go on","ok":true,"why":"Most papers may end here. This keeps time for the important ones."}]},
 {"id":"q2","q":"What does “preprint” tell you?","options":[
  {"t":"The authors put it online themselves, and no expert has checked it yet","ok":true,"why":"It can be excellent. But you are the first reviewer."},
  {"t":"It is wrong","why":"Many famous papers began as preprints."},
  {"t":"It has been printed in a journal","why":"The other way round: it is the version before that."}]},
 {"id":"q3","q":"A paper compares its new network, chosen from 60 attempts, with an old method in its standard settings. What is wrong?","options":[
  {"t":"Old methods should not be used for comparisons","why":"They should! They are often surprisingly strong."},
  {"t":"The effort was not the same, so nobody knows whether the idea or the effort helped","ok":true,"why":"The rival needs as many attempts. In the next lesson you will see how much this changes."},
  {"t":"60 attempts are too few","why":"The number is not the problem, but that only one side got them."}]}
]
```

## Summary

- Read in three rounds: ten minutes, one hour, half a day. Most papers end after the first.
- Ask of every number: compared with what, on how many cases, in how many runs?
- Small gaps on small tests show nothing.
- Write down three sentences: claim, evidence, doubt.

## Further reading

- S. Keshav, [How to read a paper](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf): two and a half pages, the original of the three rounds
- [arXiv, machine learning](https://arxiv.org/list/cs.LG/recent): the new preprints of every day
- Lipton and Steinhardt, [Troubling trends in machine learning scholarship](https://arxiv.org/abs/1807.03341) (2018): four bad habits, with examples
