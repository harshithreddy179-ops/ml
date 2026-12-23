## What are we learning?

How to decide whether one model is really better than another, or whether it was only lucky with the test.

After this lesson you can:

- compare two models on the cases where they disagree,
- say what a p-value means, and what it does not mean,
- give the size of a difference together with its uncertainty,
- explain why the best of twenty attempts so often looks “significant”.

## Why does it matter?

Model A has 94.4%, model B has 95.0%. Is B better? In a company, this question decides which model goes live. In a paper, it decides who is in the title. Most people simply look at the larger number. But the test consists of some cases that were picked by chance. With other cases, the order might be reversed. There are simple tools that tell you how seriously you should take the gap, and they need only a few lines.

## The idea in plain words

Both models answered the **same** questions. Where both are right, you learn nothing about the difference. The same is true where both are wrong. Only the cases count in which **exactly one** of them is right.

Now imagine that both are equally good. Then each of these cases is a coin toss: sometimes A is lucky, sometimes B. So count: only A was right in 5 cases, only B in 8. Would you be surprised by 5 heads and 8 tails? No. By 2 and 40? Certainly. This test is named after Quinn McNemar and is known as the [[mcnemar-test|McNemar test]].

The [[p-value|p-value]] says how often a coin would give at least such a lopsided result. A small one means: chance alone hardly explains this.

::: analogy Two pupils, one exam
Both pupils solve the same 500 tasks. The easy ones are solved by both, the impossible ones by nobody. If you want to know who is better, look at the few tasks that only one of them solved. Everything else is only noise in the mark.
:::

## See it happen

@lab paired

1. Find two models that 500 questions cannot tell apart.
2. Now take a pair with a clear winner, and lower the number of questions. When does the winner disappear?
3. Look at the questions that both answer correctly. Why does the test ignore them?

## The mathematics

Only A is right in $b$ cases, only B in $c$ cases. If both were equally good, the larger of the two would come from tossing a coin $n = b + c$ times:

$$
p = 2 \sum_{k = \max(b, c)}^{n} \binom{n}{k} \left( \tfrac12 \right)^{n}
$$

::: symbols
$b, c$ | b and c | in how many cases only A, or only B, was right
$n$ | n | the cases in which exactly one of them was right
$\binom{n}{k}$ | n choose k | the number of ways in which exactly k of n tosses show heads
$p$ | p | how often a coin would give a result at least this lopsided. The 2 counts both directions
:::

People often use the limit $p < 0.05$. It is only a habit. And mind what it means: not “B is better with 95% certainty”, but “if both were equally good, we would see something like this in fewer than 5 of 100 cases”.

::: check Only A was right in 1 case, only B in 4. Is that enough?
No. Five coin tosses with 4 or 5 on one side are common: p = 0.375. Even 0 against 5 gives 0.0625.
:::

## A worked example

500 pictures. Only A was right in 2 cases, only B in 8. So $n = 10$.

1. How often do 10 tosses show 8, 9 or 10 heads? $45 + 10 + 1 = 56$ of $2^{10} = 1024$ ways.
2. That is 0.0547. Both directions: $p = 0.109$.
3. So B is ahead by 6 pictures, and this still happens in 11 of 100 cases if both are equally good.

If you had 2 against 12, $p$ would be 0.013. Four more pictures change the verdict.

## Build it from scratch

We compare two real models. Then we ask how large the difference is, and at the end we let twenty useless ideas compete.

```python Lucky or better?
import random
from math import comb

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16, y, train_size=300, test_size=500, stratify=y, random_state=0)
a = LogisticRegression(max_iter=1000).fit(X_train, y_train).predict(X_test) == y_test
b = SVC().fit(X_train, y_train).predict(X_test) == y_test
only_a, only_b = int(sum(a & ~b)), int(sum(b & ~a))
print(f"A {a.mean():.1%}, B {b.mean():.1%}. Only A is right: {only_a}, only B: {only_b}")

# How surprising is this if both were equally good? Then each case is a coin toss.
n = only_a + only_b
p = 2 * sum(comb(n, k) for k in range(max(only_a, only_b), n + 1)) / 2**n
print(f"p-value of the coin test: {min(p, 1):.4f}")

# How large is the difference? Draw the 500 pictures again and again.
rng = random.Random(0)
gap = [int(q) - int(r) for q, r in zip(b, a)]
means = sorted(sum(rng.choices(gap, k=500)) / 500 for _ in range(4000))
print(f"B is better by {sum(gap) / 500:+.1%}, plausible: {means[100]:+.1%} to {means[3899]:+.1%}")

# Twenty new ideas that are all worth nothing, compared with A
lucky = 0
for paper in range(1000):
    best = 0
    for idea in range(20):
        wins = sum(rng.random() < 0.5 for _ in range(30))  # 30 cases decide, by coin
        best = max(best, wins)
    lucky += best >= 21  # 21 of 30 gives p < 0.05
print(f"at least one of 20 useless ideas looks “significant”: {lucky / 1000:.0%}")
```

```output
A 94.4%, B 95.0%. Only A is right: 5, only B: 8
p-value of the coin test: 0.5811
B is better by +0.6%, plausible: -0.8% to +2.0%
at least one of 20 useless ideas looks “significant”: 38%
```

::: lines
only_a, only_b = int(sum(a & ~b)), int(sum(b & ~a)) | The sign ~ means “not”. So: A is right and B is not, and the other way round
p = 2 * sum(comb(n, k) | The formula from above
gap = [int(q) - int(r) for q, r in zip(b, a)] | For each picture: +1 if only B is right, −1 if only A, otherwise 0
means = sorted(sum(rng.choices(gap, k=500)) / 500 | The bootstrap: draw 500 pictures with putting back, 4,000 times. The middle 95% are plausible
lucky += best >= 21 | 21 of 30 is the first result with p < 0.05
:::

First result: B is ahead by 0.6 points, but the plausible values reach from −0.8 to +2.0. Zero lies in the middle of it. The data does not say which of the two is better.

The last line is the most important one for your daily work. All twenty ideas were worth **nothing**. In more than one of three cases, at least one of them looks “significant” all the same. This is the problem of [[multiple-comparisons|multiple comparisons]].

## The same thing with a library

```python With SciPy
import numpy as np
from scipy.stats import binomtest, bootstrap, false_discovery_control

print("coin test:", round(binomtest(26, 34).pvalue, 4))
gap = np.repeat([1, 0, -1], [26, 466, 8])
interval = bootstrap((gap,), np.mean, method="BCa", rng=0).confidence_interval
print(f"difference: {interval.low:+.1%} to {interval.high:+.1%}")
p = [0.003, 0.02, 0.04, 0.3, 0.6]
print("corrected for five attempts:", false_discovery_control(p).round(3))
```

```output
coin test: 0.0029
difference: +1.6% to +6.0%
corrected for five attempts: [0.015 0.05  0.067 0.375 0.6  ]
```

::: lines
binomtest(26, 34).pvalue | Only one was right in 34 cases, 26 times it was the new model. This gap is no coincidence
bootstrap((gap,), np.mean, method="BCa", rng=0) | The same drawing as ours, with a small correction for lopsided data
false_discovery_control(p) | Raises the p-values because there were five attempts. After that, only the first one is still clearly below 0.05
:::

And which number belongs into a report? Not the p-value alone. Write the **size** and the **range**: “B is better by 3.6 points (95% interval: 1.6 to 6.0, 500 cases)”. Then everybody can judge for themselves whether this is worth the effort.

## Common mistakes

::: mistake “Not significant” means “the same”
A test with 30 cases finds hardly anything, no matter how different the models are. No proof of a difference is not a proof of equality. Look at the range: if it goes from −0.1 to +0.1, they are practically equal. If it goes from −5 to +5, you know nothing.
:::

- **Significant is not important.** With a million cases, a difference of 0.02 points becomes “highly significant”. Nobody will notice it.
- **Trying until it works.** Whoever tests twenty variants has to say so, and correct for it.
- **Treating repeated cases as independent.** Ten pictures of the same patient are not ten patients. Draw whole patients in the bootstrap.

## Try it yourself

```exercise
{"id":"disagree","level":1,"q":"Both models are right in 430 of 500 cases, and both are wrong in 30. How many cases does the McNemar test look at?","answer":40,"tolerance":0.1,"slips":[{"value":70,"say":"The 30 cases in which both are wrong say nothing about the difference either."},{"value":460,"say":"These are exactly the cases that it ignores."}],"hints":["$500 - 430 - 30$"],"solution":["$500 - 460 = 40$ cases in which exactly one of them was right."]}
```

```exercise
{"id":"pvalue","level":2,"q":"Only A is right in 1 case, only B in 7. How large is the p-value? Three decimal places.","answer":0.07,"tolerance":0.001,"slips":[{"value":0.035,"say":"That is one direction. Double it."},{"value":0.0625,"say":"Do not forget the case with 8 of 8: there are 8 + 1 ways."}],"hints":["8 tosses, 7 or 8 on one side: $8 + 1 = 9$ ways of $2^8 = 256$."],"solution":["$2 \\times 9 / 256 = 0.0703$. Close to the usual limit, but above it."]}
```

```exercise
{"id":"twenty","level":3,"q":"You test 14 useless ideas, each with the limit p < 0.05. In how many percent of all cases does at least one look significant? Whole numbers.","answer":51,"tolerance":1,"slips":[{"value":70,"say":"14 times 5% counts cases with two hits twice. Calculate the chance that none looks significant."},{"value":49,"say":"That is the chance that none of them does."}],"hints":["No hit at all: $0.95^{14}$."],"solution":["$0.95^{14} = 0.488$, so $51$%. With 14 ideas, a false discovery is as likely as a coin toss."]}
```

**A larger challenge.** Take two models from an earlier project and write the honest sentence for a report: size of the difference, range, number of cases, and how many variants you had tried before.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does p = 0.03 mean here?","options":[
  {"t":"B is better with a certainty of 97%","why":"The most common misunderstanding of all. The p-value starts from the assumption that both are equal."},
  {"t":"If both were equally good, such a lopsided result would appear in 3 of 100 cases","ok":true,"why":"It describes how well chance explains the data. It does not say how large the difference is."},
  {"t":"B is better by 3 points","why":"The p-value contains no size."}]},
 {"id":"q2","q":"With 2 million cases, B is better by 0.01 points, p < 0.001. Do you exchange the model?","options":[
  {"t":"Yes, it is highly significant","why":"It exists, but it is tiny. A change costs work and risk."},
  {"t":"No, because p should be larger","why":"The p-value is fine. It just answers another question."},
  {"t":"Probably not, the difference is real but too small to matter","ok":true,"why":"Significant means “not chance”. Whether it is worth it, only the size can tell."}]},
 {"id":"q3","q":"A colleague has tried 25 variants, and one has p = 0.04. What do you suggest?","options":[
  {"t":"Test this one again, with fresh data","ok":true,"why":"One lucky hit among 25 is normal. If it is real, it will show again."},
  {"t":"Publish it quickly","why":"Among 25 useless variants, on average one would look like this."},
  {"t":"Try 25 more","why":"This only makes more lucky hits."}]}
]
```

## Summary

- Compare two models on the same cases, and count only those in which exactly one is right.
- The p-value tells how well chance explains the result. Not how large it is, and not how certain.
- Report size, range and number of cases.
- Whoever tries many things finds something by luck. Test the winner on fresh data.

## Further reading

- Dietterich, [Approximate statistical tests for comparing supervised classification learning algorithms](https://doi.org/10.1162/089976698300017197) (1998): why McNemar’s test is a good choice
- Dror and others, [The hitchhiker’s guide to testing statistical significance in NLP](https://aclanthology.org/P18-1128/) (2018): which test for which measure
- American Statistical Association, [Statement on p-values](https://doi.org/10.1080/00031305.2016.1154108) (2016): six sentences that everybody should know
