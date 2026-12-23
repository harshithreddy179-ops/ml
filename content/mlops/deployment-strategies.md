## What are we learning?

How to give a new model to real people without risking everything at once.

After this lesson you can:

- describe four ways of releasing a new version,
- weigh how fast a problem is noticed against how many people it hits,
- calculate how many visitors a fair comparison needs,
- plan the way back before you go forward.

## Why does it matter?

All tests are green, the error on old data is smaller, and still the new model can fail with real people. Perhaps it is slower. Perhaps it recommends things that look good on paper and that nobody wants. You only find out when it is live. The question is: how many people have to suffer until you notice? With a clever plan, ten instead of ten thousand.

## The idea in plain words

There are four well-known plans, from bold to careful:

- **All at once.** The old one goes, the new one comes. Simple, and dangerous.
- **[[canary-release|Canary]].** First 5% of the visitors get the new version. If all goes well, 20%, 50%, 100%. If an alarm sounds, all go back at once.
- **[[shadow-deployment|Shadow]].** The new model gets all the real questions and answers them, but nobody sees its answers. You compare them in peace. Nobody can be harmed. But you do not learn either how people would react.
- **[[ab-test|A/B test]].** Half and half, for a fixed time, to find out which one is really better. This is an experiment, not a protection.

::: analogy The bird in the mine
In the past, miners took a canary with them underground. The bird reacted to poisonous gas earlier than people. When it stopped singing, everybody ran. That is where the name of the plan comes from. Today it is a small group of visitors, and nobody has to die. They may see an error message, though, so keep the group small.
:::

## See it happen

@lab rollout

1. Give a version with 20% errors to everybody at once, and then only to a canary group. How many people are hit in each case?
2. Which plan stops sooner? Why does that not mean less damage?
3. Now set the errors of the new version to 3%. How long does the alarm take, and does it always notice?

## The mathematics

The alarm compares two error rates. If the difference is much larger than what chance does, it sounds:

$$
z = \frac{\hat p_{\text{new}} - \hat p_{\text{old}}}{\sqrt{\hat p (1 - \hat p) \left( \frac{1}{n_{\text{new}}} + \frac{1}{n_{\text{old}}} \right)}}
$$

::: symbols
$\hat p_{\text{new}}, \hat p_{\text{old}}$ | p hat new, p hat old | the share of errors with the new and with the old version
$\hat p$ | p hat | the share of errors of both together
$n_{\text{new}}, n_{\text{old}}$ | n new, n old | how many people have seen each version
$z$ | z | the difference, measured in units of chance (standard errors)
:::

Usually, a $z$ of 2 counts as remarkable. But we look again and again, after every hundred visitors. Whoever looks often will see something strange by chance at some point. So our alarm waits for $z > 4$. The more often you look, the stricter you have to be.

::: check The canary has 40 visitors and 2 errors, that is 5%. The old version has 2%. Do you stop?
Not yet. One or two errors in 40 are well within chance. Wait for more visitors. But if there were 12 errors in 40, you would not need any formula.
:::

## A worked example

The old version makes 2% errors, the new one 20%. 20,000 people come on this day.

- **All at once**, noticed only in the evening: $20{,}000 \times 0.2 = 4{,}000$ people are hit.
- **Half and half** with an alarm: it sounds after about 260 visitors. About 130 of them saw the new version, and 26 are hit.
- **Canary with 5%**: the alarm needs longer, about 1,070 visitors. But only about 50 of them saw the new version, and 10 are hit.

The canary is slower **and** does less harm. Both are true at the same time, because it is not the time that counts, but the number of people who meet the mistake.

## Build it from scratch

We play each case two hundred times, because a single day is a matter of luck.

```python A release with an alarm
import random

def release(share, bad, people=20_000, good=0.02, look_every=100, seed=0):
    """Sends a share of the visitors to the new version and watches its error rate."""
    rng = random.Random(seed)
    seen, errors = [0, 0], [0, 0]
    for person in range(1, people + 1):
        new = rng.random() < share
        seen[new] += 1
        errors[new] += rng.random() < (bad if new else good)
        if person % look_every == 0 and min(seen) >= 50:
            old_rate, new_rate = errors[0] / seen[0], errors[1] / seen[1]
            rate = sum(errors) / sum(seen)
            noise = (rate * (1 - rate) * (1 / seen[0] + 1 / seen[1])) ** 0.5
            if new_rate - old_rate > 4 * noise:
                return "stopped", person, errors[1]
    return "went live", people, errors[1]

def often(share, bad, runs=200):
    results = [release(share, bad, seed=s) for s in range(runs)]
    stopped = [r for r in results if r[0] == "stopped"]
    mean = lambda k, rows: sum(r[k] for r in rows) / max(len(rows), 1)
    return len(stopped) / runs, mean(1, stopped), mean(2, results)

print("new version  share  stopped  after visitors  people hit")
for bad in (0.20, 0.05, 0.02):
    for share in (0.5, 0.05):
        rate, after, hit = often(share, bad)
        print(f"{bad:7.0%} bad  {share:5.0%}  {rate:7.0%}  {after:14.0f}  {hit:10.0f}")
```

```output
new version  share  stopped  after visitors  people hit
    20% bad    50%     100%             257          26
    20% bad     5%     100%            1068          10
     5% bad    50%     100%            2588          64
     5% bad     5%      98%            7340          19
     2% bad    50%       0%               0         200
     2% bad     5%       2%            1850          20
```

::: lines
new = rng.random() < share | Chance decides who sees the new version. Nobody may choose
if person % look_every == 0 and min(seen) >= 50: | After every 100 visitors, but not before both groups have at least 50
noise = (rate * (1 - rate) * (1 / seen[0] + 1 / seen[1])) ** 0.5 | How large a difference chance alone would make
if new_rate - old_rate > 4 * noise: | A strict limit, because we look 200 times
return "stopped", person, errors[1] | All go back to the old version
:::

Look at the last two rows. This new version is not worse at all. With 5%, the alarm stops it in 2 of 100 cases all the same. This is the price of watching: from time to time a good version has to try again.

## The same thing with a library

SciPy checks a single comparison. And the second part answers the question that you should ask **before** an A/B test: how many people do we need at all?

```python Is it chance, and how many visitors do we need?
from math import ceil

from scipy.stats import fisher_exact, norm

# a canary: 1,000 visitors saw the new version, 19,000 the old one
table = [[34, 1000 - 34], [380, 19000 - 380]]
result = fisher_exact(table, alternative="greater")
print(f"new 3.4% errors, old 2.0% errors: p = {result.pvalue:.4f}")

def visitors(old, new, sure=0.95, find=0.8):
    """How many people does each version need, so that we find this difference?"""
    z = norm.ppf(1 - (1 - sure) / 2) + norm.ppf(find)
    return ceil(z**2 * (old * (1 - old) + new * (1 - new)) / (new - old) ** 2)

for new in (0.10, 0.04, 0.03, 0.022):
    print(f"to find {new:.1%} errors instead of 2.0%: {visitors(0.02, new):7,} each")
```

```output
new 3.4% errors, old 2.0% errors: p = 0.0032
to find 10.0% errors instead of 2.0%:     135 each
to find 4.0% errors instead of 2.0%:   1,139 each
to find 3.0% errors instead of 2.0%:   3,823 each
to find 2.2% errors instead of 2.0%:  80,679 each
```

::: lines
table = [[34, 1000 - 34], [380, 19000 - 380]] | One row for each version: with an error, without an error
result = fisher_exact(table, alternative="greater") | The exact test for small numbers. It asks: is the new one worse?
z = norm.ppf(1 - (1 - sure) / 2) + norm.ppf(find) | 95% sure not to be fooled by chance, and 80% sure to find the difference if there is one
(new - old) ** 2 | The difference stands below the line, squared. Half the difference needs four times as many people
:::

An error rate of 10% shows up with 135 people. For 2.2% in place of 2.0%, you need more than 80,000 in each group. So a small shop cannot measure small improvements with an A/B test, no matter how long it stares at the numbers.

In real systems, the share is not decided in your program, but at the entrance: in the load balancer, or in tools such as Argo Rollouts. Many platforms offer canary releases as a setting.

## Common mistakes

::: mistake Stopping when it looks good
“After two days, B is ahead, let us stop here!” Chance is ahead sometimes, too. If you look every day and stop at the first good moment, you will celebrate many winners that are none. Fix the length before you begin, and keep to it. Or use a method that is made for looking often.
:::

- **No way back.** If the new version has changed the database, the old one may no longer run. Plan the way back first, and practise it.
- **Changing two things at once.** A new model and a new button: which one was it?
- **People who jump back and forth.** The same person must always see the same version. Divide by a fingerprint of the customer number, not by throwing dice on every visit.

## Try it yourself

```exercise
{"id":"hit","level":1,"q":"A canary group gets 4% of the visitors. The new version makes 25% errors, and the alarm sounds after 1,500 visitors. How many people were hit by an error of the new version, on average?","answer":15,"tolerance":0.2,"slips":[{"value":375,"say":"Only 4% of the 1,500 saw the new version."},{"value":60,"say":"That is how many people saw it. A quarter of them were hit."}],"hints":["$1500 \\times 0.04 = 60$ people saw the new version."],"solution":["$60 \\times 0.25 = 15$ people."]}
```

```exercise
{"id":"z","level":2,"q":"The new version: 60 errors with 1,000 visitors. The old one: 40 errors with 1,000 visitors. How large is z? (Both together: 100 of 2,000, so p = 0.05.) Two decimal places.","answer":2.05,"tolerance":0.03,"slips":[{"value":2.9,"say":"Under the root, both groups count: 1/1000 + 1/1000."},{"value":4.1,"say":"Check the root: 0.05 · 0.95 · 0.002 = 0.000095, and its root is 0.00975."}],"hints":["Above the line: $0.06 - 0.04 = 0.02$.","Below: $\\sqrt{0.05 \\times 0.95 \\times 0.002}$."],"solution":["$0.02 / 0.00975 = 2.05$. Remarkable if you look only once. Not enough for our alarm, which looks 200 times."]}
```

```exercise
{"id":"duration","level":3,"q":"To find a certain improvement, you need 3,823 visitors for each of the two versions. Your site has 600 visitors a day. All of them take part, half and half. How many whole days does the test take?","answer":13,"tolerance":0.4,"slips":[{"value":7,"say":"You need 3,823 for each version, so 7,646 in total."},{"value":12,"say":"12 days bring only 7,200 visitors. Round up."}],"hints":["$2 \\times 3823 = 7646$ visitors","Divide by 600 and round up."],"solution":["$7646 / 600 = 12.7$, so $13$ days. In practice, take 14, so that every day of the week appears equally often."]}
```

**A larger challenge.** Extend the program: begin with 5%, and after every 2,000 visitors without an alarm go to 20%, 50% and 100%. How many people are hit now by the version with 5% errors?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You want to know whether a new model breaks under real questions, and nobody may be harmed. Which plan?","options":[
  {"t":"Shadow","ok":true,"why":"It gets all the real questions, but nobody sees its answers."},
  {"t":"A/B test","why":"Half of the people would see the answers of the new model."},
  {"t":"All at once","why":"That is the most dangerous plan of all."}]},
 {"id":"q2","q":"What can a shadow release not tell you?","options":[
  {"t":"Whether the new model is fast enough","why":"It can. It works under the real load."},
  {"t":"How people react to the new answers","ok":true,"why":"Nobody sees them. For that you need a canary or an A/B test."},
  {"t":"How often both models disagree","why":"This is exactly what you can count."}]},
 {"id":"q3","q":"Why does the canary with 5% do less harm, although its alarm sounds later?","options":[
  {"t":"Because it makes fewer errors","why":"The version is the same in both cases."},
  {"t":"Because the alarm is stricter","why":"It uses the same limit."},
  {"t":"Because far fewer people see the new version until then","ok":true,"why":"Damage is time multiplied by the share. The share falls more than the time grows."}]}
]
```

## Summary

- Give a new version to a few people first. Shadow for watching, canary for protection, A/B for a decision.
- An alarm compares error rates with chance. If you look often, be strict.
- Small differences need enormous numbers of visitors. Calculate them before you begin.
- Plan the way back before you go forward.

## Further reading

- Martin Fowler’s site, [Canary release](https://martinfowler.com/bliki/CanaryRelease.html): the idea on one page
- Google, [Canarying releases](https://sre.google/workbook/canarying-releases/): how a company with billions of users does it
- Evan Miller, [How not to run an A/B test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html): why stopping early fools you
