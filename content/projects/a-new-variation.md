## The problem

You have an idea that improves a well-known method. Is it any good? And is it new? Most ideas fail one of these two questions, and finding out quickly is what researchers do all day.

Here is the idea. In [nearest neighbours](#/learn/k-nearest-neighbours) every neighbour has one vote. But some of them carry a wrong label. Such a teacher can be recognised: its own neighbours disagree with it. So let us give each teacher a weight, its **trust**, and see whether the method gets better when labels are wrong.

You will test this idea with all your strength *against* it. What happens then is the real content of this project.

## What you need

[Nearest neighbours](#/learn/k-nearest-neighbours), [designing experiments](#/learn/designing-experiments), [ablation studies](#/learn/ablation-studies) and [comparing two models](#/learn/comparing-models). About four hours.

## The data

Three small datasets that come with scikit-learn: 900 handwritten digits, 178 wines from three growers, and 569 measurements of breast tumours. All three are quite clean. You disturb the labels of the teachers yourself, and only these, so that you know how much is wrong.

## What you will have at the end

A hypothesis, a fair competition on three datasets with three levels of wrong labels and 20 splits each, an answer that you did not wish for, and a one-page report that you can show to anybody.

## Step by step

1. **Write the hypothesis** so that it can fail: “If a share of the training labels is wrong, votes weighted by trust are right more often than plain votes.” Add when you would give it up.
2. **Build plain voting and trust** in the same program. Only the weights may differ.
3. **Test each part on six points** that you can count by hand.
4. **First experiment:** both sides with $k=5$, on three datasets, with 0%, 20% and 40% wrong labels. Enjoy the result.
5. **Now attack your idea.** What could give the *same* advantage without anything new? Write down three candidates before you read on.
6. **Second experiment:** each side may choose its own $k$ on the training part. A larger $k$ also drowns wrong labels, and it costs nothing.
7. **Search for the idea in the literature.** Try the words that others might have used: *weighted nearest neighbor*, *noisy labels*, *bad hubs*.
8. **Write the report,** including the part that hurts.

::: check Trust brings 6.8 points at k = 5 and nothing if both sides choose their k. Was the work for nothing?
No. You now know *why* the idea seemed to work: it repairs a badly chosen k. You also know a simpler repair. A result like this saves other people months, if you publish it. And it cost you an afternoon, not a year.
:::

## The mathematics

The trust of a teacher is the share of its own neighbours that agree with it, moved a little away from zero:

$$
t_i = \frac{a_i + \frac12}{k + 1}
$$

::: symbols
$t_i$ | t i | the trust in teacher number i
$a_i$ | a i | how many of its k nearest neighbours carry the same label
$k$ | k | how many neighbours are asked
$\frac12$ | one half | a small gift, so that nobody loses the vote completely
:::

A new point $x$ gets the class with the largest sum of trust:

$$
\hat y(x) = \underset{c}{\operatorname{argmax}} \sum_{i \in N_k(x)} t_i \cdot [y_i = c]
$$

::: symbols
$\hat y(x)$ | y hat of x | the predicted class
$N_k(x)$ | N k of x | the k nearest teachers of x
$[y_i = c]$ | one or zero | 1 if teacher i carries the label c, otherwise 0
$\operatorname{argmax}$ | arg max | the class c for which the sum is largest
:::

With $t_i = 1$ for everybody, this is the old method. That makes the comparison clean: one line of code decides.

## Starter code

```starter
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

KS = [1, 3, 5, 9, 15, 25]

def distances(P, Q):
    """Squared distance from every row of P to every row of Q. This one is ready."""
    return (P**2).sum(1)[:, None] + (Q**2).sum(1) - 2 * P @ Q.T

def between(X):
    """Distances among the teachers. Nobody is a neighbour of itself."""
    own = distances(X, X)
    np.fill_diagonal(own, np.inf)
    return own

def votes(D, y, k, weight):
    """One row for each row of D, one column for each class: the summed weights
    of the k nearest teachers that carry this label."""
    # your code
    return np.zeros((len(D), y.max() + 1))

def trust(own, y, k):
    """Your idea. One weight for each teacher: (agreeing neighbours + 0.5) / (k + 1)."""
    # your code
    return np.ones(len(y))

def disturb(y, noise, rng):
    """A copy of y in which each label is wrong with the chance noise."""
    # your code
    return y

def score(D, y, k, truth, use_trust, own):
    """Percentage of right answers."""
    weight = trust(own, y, k) if use_trust else np.ones(len(y))
    return (votes(D, y, k, weight).argmax(1) == truth).mean() * 100

def choose_k(own, y, use_trust):
    """The best k for this side, chosen on the teachers only."""
    # your code
    return 5
```

```tests
P = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
label = np.array([0, 0, 1, 1, 1, 1])
table = votes(distances(np.array([[0.4]]), P), label, 3, np.ones(6))
assert table.tolist() == [[2, 1]], "at 0.4 the three nearest teachers vote 2 to 1"
heavy = votes(distances(np.array([[0.4]]), P), label, 3, np.array([1, 1, 5, 1, 1, 1.0]))
assert heavy.tolist() == [[2, 5]], "use the weight of each teacher"

t = trust(between(P), label, 2)
assert np.allclose(t, [1.5 / 3, 1.5 / 3, 0.5 / 3, 2.5 / 3, 2.5 / 3, 2.5 / 3]), "check the formula of trust"

rng = np.random.default_rng(0)
clean = rng.integers(0, 3, 5000)
dirty = disturb(clean, 0.2, rng)
assert 0.18 < (dirty != clean).mean() < 0.22, "about 20% of the labels should be wrong"
assert set(dirty) <= {0, 1, 2}, "disturb invents classes that do not exist"
assert (disturb(clean, 0, rng) == clean).all(), "without noise nothing may change"

X, y = load_digits(return_X_y=True)
A, B, a, b = train_test_split(X[:900], y[:900], test_size=0.4, random_state=0, stratify=y[:900])
own, D = between(A), distances(B, A)
assert score(D, a, 5, b, False, own) > 95, "plain voting should read over 95% on clean labels"
bad = disturb(a, 0.4, np.random.default_rng(0))
plain, new = score(D, bad, 5, b, False, own), score(D, bad, 5, b, True, own)
assert new > plain + 2, "with 40% wrong labels and k = 5, trust should help"
k = choose_k(own, bad, False)
assert k == max(KS, key=lambda k: score(own, bad, k, bad, False, own)), "choose on the teachers"
assert score(D, bad, k, b, False, own) > plain, "a well chosen k should help the old method too"
print(f"All tests passed. At k = 5: {plain:.1f} plain, {new:.1f} trust. "
      f"Plain with k = {k}: {score(D, bad, k, b, False, own):.1f}")
```

## Hints

::: hint How do I find the k nearest without sorting everything?
`np.argpartition(D, k, axis=1)[:, :k]` puts the k smallest of each row in front, in any order. For voting the order does not matter.
:::
::: hint How do I add up the votes?
`np.add.at(out, (rows, y[near]), weight[near])`, where `rows` is `np.arange(len(D))[:, None]`. Unlike `out[...] += ...`, it also counts correctly if the same place appears several times.
:::
::: hint How can trust use votes?
Let the teachers vote about each other, with equal weights: `votes(own, y, k, np.ones(len(y)))`. Then look in each row at the column of the teacher's own label.
:::
::: hint How do I choose k without touching the exam?
Ask each teacher about its own label and let the others answer. `own` already prevents that a teacher votes for itself. The labels are partly wrong, but they are wrong for every k, so the best k still stands out.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

KS = [1, 3, 5, 9, 15, 25]

def distances(P, Q):
    return (P**2).sum(1)[:, None] + (Q**2).sum(1) - 2 * P @ Q.T

def votes(D, y, k, weight):
    """Row by row: the k nearest teachers vote, each with its own weight."""
    near = np.argpartition(D, k, axis=1)[:, :k]
    out = np.zeros((len(D), y.max() + 1))
    np.add.at(out, (np.arange(len(D))[:, None], y[near]), weight[near])
    return out

def trust(own, y, k):
    """Which share of the neighbours of a teacher agrees with its label? Never quite 0."""
    agree = votes(own, y, k, np.ones(len(y)))[np.arange(len(y)), y]
    return (agree + 0.5) / (k + 1)

def between(X):
    """Distances among the teachers. Nobody is a neighbour of itself."""
    own = distances(X, X)
    np.fill_diagonal(own, np.inf)
    return own

def disturb(y, noise, rng):
    """Gives this share of the labels a wrong value."""
    y, wrong = y.copy(), rng.random(len(y)) < noise
    classes = y.max() + 1
    y[wrong] = (y[wrong] + rng.integers(1, classes, wrong.sum())) % classes
    return y

def score(D, y, k, truth, use_trust, own):
    weight = trust(own, y, k) if use_trust else np.ones(len(y))
    return (votes(D, y, k, weight).argmax(1) == truth).mean() * 100

def choose_k(own, y, use_trust):
    """Every teacher is asked about its own label, answered by the others. Same for both rivals."""
    return max(KS, key=lambda k: score(own, y, k, y, use_trust, own))

def trial(X, y, noise, seed):
    rng = np.random.default_rng(seed)
    A, B, a, b = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)
    scale = StandardScaler().fit(A)
    A, B, a = scale.transform(A), scale.transform(B), disturb(a, noise, rng)
    own, D = between(A), distances(B, A)
    fixed = [score(D, a, 5, b, use, own) for use in (False, True)]
    tuned = [score(D, a, choose_k(own, a, use), b, use, own) for use in (False, True)]
    return fixed + tuned

if __name__ == "__main__":
    print("                 k = 5             each with its best k")
    print("data    noise  plain trust  difference   plain trust  difference")
    for name, load in [("digits", load_digits), ("wine", load_wine), ("cancer", load_breast_cancer)]:
        X, y = load(return_X_y=True)
        for noise in (0, 0.2, 0.4):
            r = np.array([trial(X[:900], y[:900], noise, seed) for seed in range(20)])
            cells = []
            for plain, new in ((0, 1), (2, 3)):
                d = r[:, new] - r[:, plain]
                half = 2.093 * d.std(ddof=1) / 20**0.5
                cells.append(f"{r[:, plain].mean():5.1f} {r[:, new].mean():5.1f} {d.mean():+5.1f} ± {half:3.1f}")
            print(f"{name:7} {noise:4.0%}  {'   '.join(cells)}")
```

```output
                 k = 5             each with its best k
data    noise  plain trust  difference   plain trust  difference
digits    0%   96.5  96.0  -0.5 ± 0.2    96.7  96.7  -0.1 ± 0.2
digits   20%   94.0  94.9  +0.9 ± 0.5    94.2  94.4  +0.2 ± 0.5
digits   40%   83.0  89.9  +6.8 ± 1.1    90.7  90.6  -0.1 ± 1.3
wine      0%   95.0  94.7  -0.3 ± 0.3    95.2  94.8  -0.4 ± 0.9
wine     20%   90.8  92.6  +1.8 ± 1.6    93.7  93.1  -0.6 ± 1.0
wine     40%   74.3  80.9  +6.6 ± 2.1    87.6  87.5  -0.1 ± 3.1
cancer    0%   96.4  95.8  -0.6 ± 0.3    96.1  95.8  -0.3 ± 0.5
cancer   20%   90.4  93.0  +2.6 ± 0.7    94.4  93.2  -1.2 ± 1.3
cancer   40%   66.9  71.4  +4.5 ± 1.4    77.4  75.6  -1.8 ± 3.4
```
:::

Read the left half first. With 40% wrong labels, trust wins on all three datasets, by 4.5 to 6.8 points. Many people would stop here and write the paper.

Now the right half. As soon as both sides may choose their k, **no advantage is left** in any of the nine rows. On clean labels at $k=5$ the idea even does a little harm, because honest teachers near a border lose trust as well.

And is it new? No. Weighting neighbours by how often they mislead others was studied in 2009, by Radovanović, Nanopoulos and Ivanović, in [Nearest Neighbors in High-Dimensional Data: The Emergence and Influence of Hubs](https://icml.cc/imls/conferences/2009/papers/360.pdf). They count how often a point appears as a “bad” neighbour. Our trust is a close relative. They work with data of many dimensions, where some points become neighbours of very many others, so their results do not contradict yours.

A fair abstract could read: *“We weight neighbours by the agreement of their own neighbourhood. At a fixed k = 5 this raises the accuracy by up to 6.8 points when 40% of the labels are wrong. The advantage disappears when both methods choose k on the training data. We conclude that on these three small datasets, choosing k is the simpler remedy.”*

One warning belongs in the report. The 20 splits share most of their rows, so they are not 20 independent experiments. The true uncertainty is somewhat larger than the ± values say.

## Common mistakes

- **Falling in love with the idea.** Ask on the first day: what is the simplest thing that would do the same job?
- **Tuning only your own side.** Then you measure effort, not ideas.
- **Reporting only the best row.** Digits with 40% noise at $k=5$ looks wonderful. The other eight rows belong to the truth.
- **Searching the literature at the end.** An hour of searching on the first day can save the whole project.
- **Hiding a negative result.** Somebody else will have the same idea next year.

## Take it further

- Look for a situation in which trust *does* win against a well chosen k. For example: only one region of the data has wrong labels, so that no single k fits everywhere. Write the prediction down first.
- Use trust for something else: show the 20 least trusted teachers to a person. How many of them really are wrong?
- Add a third rival, votes weighted by distance.
- Now your own idea. Use the same eight steps.
