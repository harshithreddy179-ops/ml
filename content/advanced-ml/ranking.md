## What are we learning?

How to judge a ranked list, such as the first row of a film service or a page of search results. And what to do when a person or a film is so new that nothing is known about them, the famous [[cold-start|cold start]].

After this lesson you can:

- compute [[ndcg|NDCG]], the most common measure for ranked lists, by hand,
- compare recommenders fairly, and notice when one of them is just popular,
- plan for newcomers, and explain why a good test score is not yet a good recommender.

## Why does it matter?

You see five films on your screen, not five hundred. Whether the model is off by half a star for a film on place 340 matters to nobody. What matters is the *top* of the list.

So a recommender with a better average error can be the worse recommender. The measure has to look where people look.

## The idea in plain words

Three simple questions about the first $k$ places:

- **How many of them are good?** This is [[precision]] at $k$. Of five suggestions, three were liked: 60%.
- **How many of the good ones are in there?** This is [[recall]] at $k$. There were ten films you would have liked, and three made it: 30%.
- **Are the best ones at the very top?** Precision cannot see this. Two good films on places 1 and 2 give the same precision as on places 4 and 5.

The third question needs a finer measure. Give every film points for how good it is, and every place a weight: place 1 counts fully, later places less and less. Multiply and add. Then divide by the best possible sum, so that a perfect order gets exactly 1. That is NDCG.

::: analogy A shop window
A shop has one window with a few good places at eye level and some in the corners. The owner is not judged by how many good articles are in the window, but by whether the best ones are at eye level. An article in the storeroom sells nothing, however good it is.
:::

::: check A list shows ten films that everyone loves. Precision is excellent. What could still be wrong?
It may be the same list for everybody. People had seen those films already, or would have found them anyway. And thousands of other films never get a chance to be discovered. Good measures alone do not notice this.
:::

## See it happen

Put the films in order yourself. The words say how much you would really like each of them.

@lab order {}

1. Move “Signal Lost” to the top. Which measure reacts most?
2. Set the screen to 3 films. Can you find two different orders with the same precision but a different NDCG?
3. Press **Worst order**, then repair it. How few moves bring NDCG above 0.9?

## The mathematics

A list shows films with the grades $g_1, g_2, \dots$ from top to bottom. The *discounted cumulative gain* of the first $k$ places is

$$
\text{DCG@}k = \sum_{i=1}^{k}\frac{2^{g_i} - 1}{\log_2(i + 1)}
$$

::: symbols
$i$ | i | the place in the list, starting with 1 at the top
$g_i$ | g i | how good the film on place $i$ really is, for example 0 to 4
$2^{g_i} - 1$ | two to the g i, minus one | the points. Grades 0, 1, 2, 3, 4 give 0, 1, 3, 7, 15, so favourites count far more
$\log_2(i + 1)$ | log base two of i plus one | the discount: 1 for the first place, 1.58 for the second, 2 for the third
:::

The *ideal* DCG is the same sum for the best possible order. Then

$$
\text{NDCG@}k = \frac{\text{DCG@}k}{\text{ideal DCG@}k}
$$

NDCG lies between 0 and 1. Compute it for every person and take the average.

When there is just one right answer per person, simpler measures do: the *hit rate* (is it among the first $k$?) and the [[mrr|mean reciprocal rank]], which gives 1 for place one, $\frac12$ for place two, $\frac13$ for place three.

## A worked example

A list of three films has the grades 3, 0, 2 from top to bottom.

- Points: $2^3 - 1 = 7$, then $0$, then $2^2 - 1 = 3$.
- $\text{DCG} = \dfrac{7}{1} + \dfrac{0}{1.585} + \dfrac{3}{2} = 8.5$.
- Best order 3, 2, 0: $\dfrac{7}{1} + \dfrac{3}{1.585} + 0 = 8.89$.
- $\text{NDCG} = 8.5 / 8.89 = 0.956$.

If the film with grade 0 stood on top, as 0, 3, 2, the DCG would be $0 + 4.42 + 1.5 = 5.92$ and the NDCG only 0.67. The first place is expensive.

## Build it from scratch

Four ways to fill the first five places: at random, the most watched films, the best average, and the hidden tastes of the [last lesson](#/learn/matrix-factorization). The people’s hidden stars are the judges.

```python Four recommenders, judged at the top of the list
import numpy as np
import pandas as pd

stars = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/ratings.csv")
hidden = stars.sample(frac=0.3, random_state=0)

def grid(t):
    return t.pivot(index="person", columns="film", values="stars").reindex(index=range(1, 451), columns=range(1, 49))

known, truth = grid(stars.drop(hidden.index)), grid(hidden).to_numpy()
seen, watched = known.notna().to_numpy(), known.notna().sum().to_numpy(float)
fair = ((known.sum() + 5 * known.stack().mean()) / (watched + 5)).to_numpy()

def hidden_tastes(k=3, penalty=2.0):             # alternating least squares
    gap = (known - fair).to_numpy()
    mood = np.nansum(gap, axis=1) / (seen.sum(axis=1) + 3)
    gap = np.where(seen, gap - mood[:, None], 0)
    p, q = np.zeros((450, k)), np.random.default_rng(0).normal(0, 0.1, (48, k))
    for _ in range(15):
        for u, s in enumerate(seen):
            p[u] = np.linalg.solve(q[s].T @ q[s] + penalty * np.eye(k), q[s].T @ gap[u, s])
        for i, s in enumerate(seen.T):
            q[i] = np.linalg.solve(p[s].T @ p[s] + penalty * np.eye(k), p[s].T @ gap[s, i])
    return fair + mood[:, None] + p @ q.T

def dcg(grades):
    return np.sum((2.0**grades - 1) / np.log2(np.arange(2, len(grades) + 2)))

ways = {"at random": np.random.default_rng(0).random((450, 48)), "most watched": np.tile(watched, (450, 1)),
        "best average": np.tile(fair, (450, 1)), "hidden tastes": hidden_tastes()}
for name, score in ways.items():
    ndcg = []
    for u in range(450):
        judged = np.flatnonzero(~np.isnan(truth[u]))
        if len(judged) >= 5:
            grades = truth[u, judged] - 1        # one star is worth nothing
            shown = grades[np.argsort(-score[u, judged])[:5]]
            ndcg.append(dcg(shown) / dcg(np.sort(grades)[::-1][:5]))
    top = np.argsort(-np.where(seen, -9, score), axis=1)[:, :5]
    print(f"{name:14} NDCG@5 {np.mean(ndcg):.2f}   different films shown: {len(np.unique(top))} of 48")
```

```output
at random      NDCG@5 0.78   different films shown: 48 of 48
most watched   NDCG@5 0.75   different films shown: 20 of 48
best average   NDCG@5 0.84   different films shown: 10 of 48
hidden tastes  NDCG@5 0.94   different films shown: 40 of 48
```

::: lines
known, truth = | Seven tenths of the stars are for learning, the rest are the judges
fair = | A careful average: every film gets five ordinary stars for free, so that a film with two ratings cannot win by luck
def hidden_tastes … return fair | The tastes, solved alternately for people and films. The habits are taken out first
def dcg … return np.sum | The formula from above
ways = | Four tables of scores, one column per film. For the first three only the last one is personal
judged = … grades = | We can only judge films that this person has really rated
shown = … ndcg.append | The grades in the order of the list, divided by the best possible order
top = … print | What would really be shown: the best five among the films the person has *not* seen
:::

Two surprises. First, *most watched* is worse than chance. In this data, popular films are not better films. They are only watched more. Second, look at the last column. The best average shows the same ten films to everyone. The personal model lets 40 of the 48 films find an audience.

::: note Why is chance so good?
Random order reaches 0.78, because each person has rated only a handful of hidden films, and most of those were liked. So never read an NDCG alone. Compare it with a random order and with the best simple rule on the same data.
:::

## The same thing with a library

`ndcg_score` is part of scikit-learn. We use it to answer the question of the cold start: how many stars do we need before we know a person? A third of the people are kept out completely and arrive as newcomers.

```python How quickly do we get to know somebody?
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score

stars = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/ratings.csv")
table = stars.pivot(index="person", columns="film", values="stars")
newcomer = table.index % 3 == 0
old, new = table[~newcomer], table[newcomer]

mean = np.nanmean(old)
fair = (old.sum() + 5 * mean) / (old.notna().sum() + 5)
gap = (old - fair).sub((old - fair).mean(axis=1), axis=0).fillna(0)
traits = 5 * TruncatedSVD(3, random_state=0).fit(gap).components_.T        # three traits per film
columns = np.column_stack([np.ones(48), traits])

for told in [0, 1, 2, 5, 8]:
    results = []
    for person, row in new.iterrows():
        mine = row.dropna().sample(frac=1, random_state=int(person))
        if len(mine) < 16:
            continue
        tell, judge = mine[:told], mine[8:]
        score = fair.copy()                                                # nothing known: the average
        if told:
            taste = Ridge(alpha=1, fit_intercept=False).fit(columns[tell.index - 1], tell - fair[tell.index])
            score += columns @ taste.coef_
        results.append(ndcg_score([2**(judge - 1) - 1], [score[judge.index]], k=5))
    print(f"after {told} stars: NDCG@5 {np.mean(results):.2f}")
```

```output
after 0 stars: NDCG@5 0.75
after 1 stars: NDCG@5 0.79
after 2 stars: NDCG@5 0.82
after 5 stars: NDCG@5 0.86
after 8 stars: NDCG@5 0.87
```

::: lines
old, new = | The film traits are learned from 300 people. The other 150 are strangers
gap = … traits = | How each star differs from the usual, blanks as 0. `TruncatedSVD` finds the three directions that explain most, one trait each
tell, judge = | The newcomer tells us a few stars. Other stars of the same person are the judges
taste = | A ridge regression with one row per star: which mix of traits explains them? The penalty keeps the taste small while there is little evidence
ndcg_score | Points of the judges’ films in the first list, our scores in the second. `k=5` looks at the top five
:::

The first star already helps, and after five the newcomer is well understood. That is why many services ask you to pick three things you like when you sign up.

**Newcomers, a small plan:**

| Who is new | What to do |
|---|---|
| A person | Show what is generally good, ask for a few favourites, learn from every click |
| A film | Use its description ([content-based](#/learn/collaborative-filtering)), show it to a few people on purpose, then learn |
| The whole service | No data, no model. Begin with careful selections by people |

**How large systems do it.** Nobody scores a million films for every visit. A fast first stage picks a few hundred candidates, for example by hidden tastes. A slower and better model, often gradient boosting or a network, puts them in order. A last step applies rules: not five parts of the same series, some variety, nothing already seen.

## Common mistakes

::: mistake Believing that the test on old data is the truth
The hidden stars exist only for films that people chose themselves, often because the *old* recommender had shown them. A new system that suggests something unexpected cannot be judged: nobody has rated it. The final test is an [[ab-test|A/B test]]: show the old lists to one random group and the new ones to another, and compare what people do.
:::

- **The feedback loop.** What is shown gets clicked, what is clicked is learned, what is learned is shown. After a while the model only confirms itself. Reserve a small share of places for exploring.
- **Optimising clicks alone.** Outrage and cheap thumbnails get clicks. Ask what a *good* visit is: finished films, returning people, few regrets.
- **Splitting at random when time matters.** Recommending last year’s films with the help of this year’s stars is easy. Split by time where you can.

## Try it yourself

```exercise
{"id":"dcg","level":1,"q":"A list of two films has the grades 1 and 2, from top to bottom. What is its DCG? Two decimals. Use $\\log_2 3 = 1.585$.","answer":2.89,"tolerance":0.01,"slips":[{"value":3.63,"say":"That is the best possible order, with the grade 2 on top."},{"value":4,"say":"Divide the points of the second place by 1.585."}],"hints":["The points are $2^1 - 1 = 1$ and $2^2 - 1 = 3$.","$1/1 + 3/1.585$."],"solution":["$1 + 1.89 = 2.89$."]}
```

```exercise
{"id":"mrr","level":2,"q":"For four searches, the right answer stood on places 1, 4, 2 and nowhere in the list. What is the mean reciprocal rank?","answer":0.4375,"tolerance":0.003,"slips":[{"value":0.583,"say":"The search without a hit counts too, with 0. Divide by 4."},{"value":2.33,"say":"That is the average place. Take 1 divided by each place first."}],"hints":["$1$, $\\frac14$, $\\frac12$ and $0$.","Divide the sum by four."],"solution":["$(1 + 0.25 + 0.5 + 0)/4 = 1.75/4 = 0.4375$."]}
```

```exercise
{"id":"ndcg","level":3,"q":"Grades from top to bottom: 0, 3, 1. What is NDCG@3? Use the discounts 1, 1.585 and 2. Two decimals.","answer":0.64,"tolerance":0.011,"slips":[{"value":4.92,"say":"That is the DCG. Divide it by the DCG of the best order."},{"value":0.59,"say":"In the best order the grade 1 stands on place 2, with the discount 1.585."}],"hints":["DCG: $0 + 7/1.585 + 1/2 = 4.92$.","Best order 3, 1, 0: $7 + 1/1.585 = 7.63$."],"solution":["$4.92 / 7.63 = 0.64$.","The favourite film slipped from place 1 to place 2, and that alone costs more than a third."]}
```

**A larger challenge.** Add variety: take the ten best films for a person, and choose five of them so that no genre appears more than twice. How much NDCG does it cost? Would you accept the price?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Model A misses by 0.70 stars on average, model B by 0.75. Model B has the better NDCG@5. Which one would you show to people?","options":[
  {"t":"Model A, because its error is smaller","why":"Its smaller error may come from films far down the list, which nobody sees."},
  {"t":"Model B, because it puts the right films at the top","ok":true,"why":"People see the top. Then confirm it with an A/B test."},
  {"t":"Neither, the two measures contradict each other","why":"They answer different questions."}]},
 {"id":"q2","q":"Which list has the higher NDCG but the same precision at 4? Both show two good and two bad films.","options":[
  {"t":"good, good, bad, bad","ok":true,"why":"Half are good in both lists, but here the good ones stand on the valuable places."},
  {"t":"bad, bad, good, good","why":"Same precision, yet the good films stand where they count less."},
  {"t":"They are equal in both","why":"Precision ignores the order. NDCG does not."}]},
 {"id":"q3","q":"A film was shown to nobody because its predicted score was low, so it never got any ratings. What is this called, and what helps?","options":[
  {"t":"Overfitting, and a larger penalty","why":"A penalty would only pull it towards the average. It still would not be shown."},
  {"t":"A missing value, and filling in the average","why":"That does not create new evidence."},
  {"t":"A feedback loop, and showing some uncertain films on purpose","ok":true,"why":"Without a little exploring, the system never learns that it was wrong."}]}
]
```

## Summary

- Judge a recommender by the top of its list. Precision counts hits, NDCG also rewards the right order.
- Compare with random order and with simple rules, and look at how many different things are shown.
- Newcomers: start with what is generally good, ask a little, learn quickly. New things: use their description.
- Old data can only judge what was shown before. An A/B test with real people decides.

That was the last lesson of the module, and of Level 2. Put it to work in the project [Build a film recommender](#/projects/film-recommender).

## Further reading

- [scikit-learn: Ranking metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#multilabel-ranking-metrics), including `ndcg_score`.
- [Evaluating Recommendation Systems](https://www.microsoft.com/en-us/research/publication/evaluating-recommendation-systems/), Shani and Gunawardana, a thorough chapter from accuracy to trust.
- [Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/), Covington and others, 2016, on the two stages of a very large system.
