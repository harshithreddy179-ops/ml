## The problem

You have found a paper with a clever method, but no code that you trust. What now? You turn the equations into a program, line by line, and prove with tests that it does what the paper says. This skill opens the whole library of research to you.

The paper is a good first choice: short, clear and very influential. It is *Isolation Forest* by Fei Tony Liu, Kai Ming Ting and Zhi-Hua Zhou, [IEEE ICDM 2008](https://doi.org/10.1109/ICDM.2008.17). Its idea fits into one sentence: a strange point is easy to separate from the others, so a few random cuts are enough to leave it alone.

## What you need

[Finding the odd one out](#/learn/anomaly-detection), [reading a paper](#/learn/reading-papers) and [decision trees](#/learn/decision-trees). About three hours. Everything you need from the paper is explained on this page, so you do not have to buy anything.

## The data

First, points in a plane that you make yourself, because there you *know* which ones are strange. Then the handwritten digits of scikit-learn with only 15 sevens left in. A seven is not strange in itself. It is strange because there are so few.

## What you will have at the end

About 50 lines that rebuild the method without a machine learning library, tests that hold for *every* correct version, a comparison with the scikit-learn implementation, and a check of the most surprising claim of the paper.

## Step by step

1. **Make a list of the parts.** One equation for the expected path, three small algorithms, one equation for the score. Each becomes one function.
2. **Equation 1, `mean_path`.** Check it by hand for small $n$. Two points need exactly one cut, but the equation says 0.15. The approximation inside it is poor for tiny numbers. Later descriptions of the method therefore set $c(2)=1$ and $c(1)=0$. Papers have corners like this, and you find them only by computing.
3. **Algorithm 2, `grow`.** Pick a random column, then a random place between its smallest and largest value. Cut. Repeat on both sides, until one point is left or the height limit is reached.
4. **Algorithm 3, `path_length`.** Follow a point down to its leaf and count the cuts. If the leaf still holds several points, add `mean_path` of their number: the cuts that you did not make.
5. **Test before you go on.** Each point lands in exactly one leaf. No leaf is deeper than the limit. And the best test: without a limit, the average path must agree with equation 1.
6. **Algorithm 1, `forest`,** and **equation 2, `scores`.**
7. **Compare with the library.** The scores cannot be equal, because the cuts are random. The *ranking* of the points must be very similar.
8. **Check a claim.** The paper says that each tree should see only a *small* part of the data, and that this can be better than all of it. That sounds wrong. Try it with 100 strange points that stand close together.

::: check Your scores and those of the library differ in the second decimal. Is your program wrong?
Not necessarily. Both throw dice, and not the same ones. Run your own version with two seeds, and see how far *these* results are apart. Only a difference that is clearly larger than this needs an explanation.
:::

## The mathematics

**Equation 1.** The average number of cuts that isolate one of $n$ ordinary points:

$$
c(n) = 2\,H(n-1) - \frac{2(n-1)}{n}, \qquad H(i) \approx \ln(i) + 0.5772
$$

::: symbols
$c(n)$ | c of n | the average path length for n points without anything special
$H(i)$ | H of i | the sum $1 + \frac12 + \frac13 + \dots + \frac1i$, called the harmonic number
$\ln$ | natural logarithm | here a quick way to come close to this sum
$0.5772$ | Euler's constant | the gap between the sum and the logarithm for large $i$
:::

For 256 points that gives $c(256) = 10.2$. An ordinary point needs about ten cuts.

**Equation 2.** The score compares the mean path of a point with this expectation:

$$
s(x) = 2^{-\frac{E(h(x))}{c(n)}}
$$

::: symbols
$s(x)$ | s of x | the score of point x, between 0 and 1. Higher is stranger
$h(x)$ | h of x | the path length of x in one tree
$E(h(x))$ | E of h of x | its mean over all trees
$n$ | n | how many points each tree has seen, usually 256
:::

Test it with two values in your head. A path as long as expected gives $2^{-1} = 0.5$. A path of almost zero gives $2^0 = 1$.

**The height limit** is $\lceil \log_2 n \rceil$, so 8 for 256 points. Strange points leave early. Everything deeper would cost time and tell nothing new.

## Starter code

```starter
import random
from math import ceil, log, log2

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

def mean_path(n):
    """Equation 1: the average number of cuts that isolate one of n ordinary points."""
    # your code
    return 1.0

def grow(X, height, limit, rng):
    """Algorithm 2. Return {"size": n} for a leaf, or a dictionary with
    feature, cut, left and right. rng is a random.Random."""
    # your code
    return {"size": len(X)}

def path_length(x, node):
    """Algorithm 3: the cuts on the way down, plus mean_path of what was left uncut."""
    # your code
    return 1.0

def forest(X, trees=100, sample=256, seed=0):
    """Algorithm 1. Return the list of trees and the sample size that was used."""
    rng = random.Random(seed)
    sample = min(sample, len(X))
    # your code: each tree gets its own random rows, none of them twice
    return [grow(X, 0, 0, rng)], sample

def scores(model, X):
    """Equation 2: one number between 0 and 1 for each row of X."""
    # your code
    return np.full(len(X), 0.5)
```

```tests
assert mean_path(1) == 0 and mean_path(2) == 1, "one point needs no cut, two points need one"
assert abs(mean_path(256) - 10.2448) < 0.001, "check equation 1 with n = 256"
rng = np.random.default_rng(0)
crowd = rng.normal(0, 1, (400, 3))

def leaves(node, depth=0):
    if "size" in node:
        return [(node["size"], depth)]
    return leaves(node["left"], depth + 1) + leaves(node["right"], depth + 1)

tree = grow(crowd, 0, 8, random.Random(1))
found = leaves(tree)
assert sum(size for size, _ in found) == 400, "every point must land in exactly one leaf"
assert max(depth for _, depth in found) <= 8, "stop at the height limit"
assert min(size for size, _ in found) >= 1, "a cut must leave points on both sides"
same = grow(np.ones((5, 2)), 0, 8, random.Random(0))
assert same == {"size": 5}, "five equal points cannot be cut"

# without a limit, the mean depth must agree with equation 1
deep = [np.mean([path_length(x, grow(crowd[:64], 0, 99, random.Random(s))) for x in crowd[:64]])
        for s in range(60)]
assert abs(np.mean(deep) - mean_path(64)) < 0.6, "your mean depth does not agree with equation 1"

model = forest(crowd, seed=3)
assert len(model[0]) == 100 and model[1] == 256, "100 trees with 256 points each"
s = scores(model, np.vstack([np.zeros(3), np.full(3, 9.0)]))
assert 0 < s[0] < 0.5 < s[1] < 1, f"the middle has {s[0]:.2f}, a far point {s[1]:.2f}"
assert np.allclose(s, scores(forest(crowd, seed=3), np.vstack([np.zeros(3), np.full(3, 9.0)])))
ours = scores(model, crowd)
theirs = -IsolationForest(random_state=0).fit(crowd).score_samples(crowd)
match = np.corrcoef(ours, theirs)[0, 1]
assert match > 0.95, f"only {match:.2f} correlation with the library"
print(f"All tests passed. Correlation with the scores of the library: {match:.3f}")
```

## Hints

::: hint Which columns may I cut?
Only those in which the points still differ. If all values of a column are equal, there is no place for a cut. If no column is left, return a leaf, even if it holds many points.
:::
::: hint How do I choose at random without NumPy surprises?
`rng.choice(list)` takes one element, `rng.uniform(low, high)` a number in between, and `rng.sample(range(len(X)), sample)` gives different row numbers. All belong to Python's own `random`.
:::
::: hint My mean path is too short by several cuts.
Did you add `mean_path(node["size"])` at the leaf? Without it, a point in a crowded leaf looks as if it had been isolated.
:::
::: hint All my trees are equal.
Create `rng` once in `forest` and pass the same one to every tree. If you create it again inside the loop, each tree throws the same dice.
:::
::: solution One solution, once you have tried
```python One solution
import random
from math import ceil, log, log2

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

def mean_path(n):
    """Equation 1: how many cuts isolate a point on average, if nothing is special about it."""
    if n < 2:
        return 0.0
    if n == 2:
        return 1.0
    return 2 * (log(n - 1) + 0.5772156649) - 2 * (n - 1) / n

def grow(X, height, limit, rng):
    """Algorithm 2: a random feature, a random cut, and again on both sides."""
    if height >= limit or len(X) <= 1:
        return {"size": len(X)}
    low, high = X.min(axis=0), X.max(axis=0)
    useful = np.flatnonzero(high > low)
    if len(useful) == 0:
        return {"size": len(X)}  # all points are the same: nothing left to cut
    feature = rng.choice(useful.tolist())
    cut = rng.uniform(low[feature], high[feature])
    left = X[:, feature] < cut
    return {"feature": feature, "cut": cut,
            "left": grow(X[left], height + 1, limit, rng),
            "right": grow(X[~left], height + 1, limit, rng)}

def path_length(x, node):
    """Algorithm 3: count the cuts on the way to the leaf of x."""
    steps = 0
    while "feature" in node:
        node = node["left"] if x[node["feature"]] < node["cut"] else node["right"]
        steps += 1
    return steps + mean_path(node["size"])

def forest(X, trees=100, sample=256, seed=0):
    """Algorithm 1: every tree sees a small random part of the data."""
    rng = random.Random(seed)
    sample = min(sample, len(X))
    limit = ceil(log2(sample))
    return [grow(X[rng.sample(range(len(X)), sample)], 0, limit, rng) for _ in range(trees)], sample

def scores(model, X):
    """Equation 2: 1 is very strange, 0.5 is ordinary."""
    trees, sample = model
    depth = np.array([[path_length(x, tree) for tree in trees] for x in X])
    return 2 ** (-depth.mean(axis=1) / mean_path(sample))

def auc(X, truth, seeds=range(3), **how):
    """1 means that every strange point scores higher than every ordinary one."""
    return np.mean([roc_auc_score(truth, scores(forest(X, seed=s, **how), X)) for s in seeds])

def library(X, truth, seeds=range(3)):
    return np.mean([roc_auc_score(truth, -IsolationForest(random_state=s).fit(X).score_samples(X))
                    for s in seeds])

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    crowd = rng.normal(0, 1, (1000, 2))
    lonely = rng.uniform(4, 7, (20, 2)) * rng.choice([-1, 1], (20, 2))
    X, y = load_digits(return_X_y=True)
    rows = np.r_[np.flatnonzero(y != 7), np.flatnonzero(y == 7)[:15]]
    print("mean AUC of several forests   ours  library")
    for name, data, truth, seeds in [
            ("20 lonely points", np.vstack([crowd, lonely]), np.arange(1020) >= 1000, range(3)),
            ("15 sevens among digits", X[rows], y[rows] == 7, range(6))]:
        print(f"{name:27} {auc(data, truth, seeds):6.3f} {library(data, truth, seeds):8.3f}")

    print("\n100 strange points that stand close together")
    band = np.vstack([crowd, rng.normal(3.5, 0.2, (100, 2))])
    for sample in (8, 32, 128, 256, 1000):
        print(f"  {sample:4} points for each tree: AUC {auc(band, np.arange(1100) >= 1000, sample=sample):.3f}")

    corners = np.vstack([crowd * 0.4 + 4, crowd * 0.4 - 4])
    model = forest(corners)
    print("\ntwo crowds, at (4, 4) and (-4, -4). Scores of three places")
    for name, place in [("in a crowd  (4, 4)", (4, 4)), ("empty corner (4, -4)", (4, -4)),
                        ("outside (9.7, 9.7)", (9.7, 9.7))]:
        print(f"  {name:22} {scores(model, np.array([place]))[0]:.2f}")
```

```output
mean AUC of several forests   ours  library
20 lonely points             1.000    1.000
15 sevens among digits       0.777    0.772

100 strange points that stand close together
     8 points for each tree: AUC 1.000
    32 points for each tree: AUC 1.000
   128 points for each tree: AUC 0.963
   256 points for each tree: AUC 0.939
  1000 points for each tree: AUC 0.920

two crowds, at (4, 4) and (-4, -4). Scores of three places
  in a crowd  (4, 4)     0.44
  empty corner (4, -4)   0.61
  outside (9.7, 9.7)     0.72
```
:::

Three findings, and each deserves a sentence in your report.

- **It is the same method.** On the sevens, both versions reach an AUC of about 0.77. This also shows that a rare digit is not easy to find.
- **The surprising claim holds, in this situation.** With 32 points for each tree the strange group is found perfectly. With all 1,000 points it gets worse. The strange points protect each other: in a full picture they form a small crowd, and separating a crowd takes many cuts. A small sample contains only a few of them.
- **There is a blind spot.** The empty corner at $(4, -4)$ is just as far from the nearest crowd as the point outside, but gets a clearly lower score. All cuts run parallel to the axes, and in each single direction 4 and −4 are ordinary values. In 2018 this led to a new paper, [Extended Isolation Forest](https://arxiv.org/abs/1811.02141), which cuts at an angle.

## Common mistakes

- **Writing everything first and testing at the end.** With five functions and dice, you will not find the mistake. Test each part alone.
- **Reading the code of somebody else first.** Then you copy their decisions without noticing them. Compare afterwards.
- **Using all points for each tree,** because more data must be better. Here it is not.
- **Forgetting that rows are drawn without repetition.** The paper samples without putting back.
- **Comparing random programs with `==`.** Compare rankings, means over several seeds, or properties that always hold.

## Take it further

- Cut at an angle: replace the random column by a random direction. Does the empty corner get the score that it deserves?
- Measure the time for 1,000, 10,000 and 100,000 points. The paper claims that it grows in a straight line. Does it?
- Choose your own paper. Good candidates have fewer than five equations and results on small data. Your chosen [direction](#/specializations) lists several papers.
