## What are we learning?

How to find groups in data that has no labels, with the most used [[clustering]] algorithm: **[[k-means|K-means]]**. And how to choose the number of groups without fooling yourself.

After this lesson you can:

- run K-means by hand on a few points,
- choose a number of groups, and say what that number does not prove,
- notice when it has stopped too early.

## Why does it matter?

Labels are expensive, and data is not. Grouping customers, compressing colours, finding typical days in the use of electricity: none of these come with an answer sheet. K-means is fast enough for millions of rows, and simple enough to explain to anyone.

## The idea in plain words

Guess where the centres of $K$ groups might be. Then repeat two rules until nothing moves:

1. every point joins its nearest centre,
2. every centre moves to the average of its points.

::: analogy Ice cream carts on a beach
Three carts open at random places. Every visitor walks to the nearest cart. Each evening, each cart moves to the middle of its own customers. After a few days the carts stop moving. Whether they ended up well depends on where they began.
:::

## See it happen

@lab kmeans {"data":"three"}

1. Drag all three centres into one corner, then press **Run**.
2. Press **Random start** and **Run** until you see it settle badly. The message tells you when.
3. Choose **No groups at all**. K-means reports three tidy groups. It always will.
4. Choose **Stretched**. The shapes are obvious to you, and K-means cuts them the wrong way.

## The mathematics

K-means tries to make the squared distances to the centres small. The sum is called **[[inertia]]**:

$$
J=\sum_{i=1}^{n}\lVert x_i-\mu_{c(i)}\rVert^2
$$

::: symbols
$J$ | the inertia | one number for how tightly the groups sit around their centres
$c(i)$ | c of i | the group that point $i$ belongs to
$\mu_{c(i)}$ | mu c of i | the centre of that group
$\lVert x_i-\mu_{c(i)}\rVert^2$ | the squared distance | from the point to its own centre
:::

Neither rule can raise it. Rule 1 chooses the nearest centre for each point. Rule 2 works because the average is the point with the smallest sum of squared distances. There are only finitely many ways to assign points, so it must stop.

::: check Why does a centre move to the average of its points, and not to their median?
Because the average is the place with the smallest sum of *squared* distances, and that is what J adds up. If J added plain distances instead, the median would be the right place, coordinate by coordinate. That variant exists. It is called K-medians, and it is calmer when there are outliers.
:::

But it stops at *a* low point, not always *the* lowest. Two habits help:

- **K-means++**: pick each new starting centre far from those already chosen, with probability proportional to the squared distance.
- Run it several times and keep the lowest $J$.

**How many groups?** $J$ always falls as $K$ grows. With $K=n$ it is zero. So look instead for:

- the **elbow**, where the curve stops falling steeply, or
- the **[[silhouette]]**. For each point, let $a$ be the average distance to its own group, and $b$ to the nearest other group:

$$
s=\frac{b-a}{\max(a,b)}
$$

::: symbols
$a$ | a | the average distance to the other points of its own group
$b$ | b | the average distance to the points of the nearest *other* group
$\max(a,b)$ | the larger of the two | keeps the result between −1 and 1
:::

Close to 1 means well placed, 0 means on the border, negative means probably in the wrong group.

## A worked example

Points on a line: 1, 2, 9, 10. Start with centres 1 and 2.

- Round 1: 1 joins the first. 2, 9 and 10 join the second. The centres move to 1 and 7.
- Round 2: 2 is now closer to 1. The groups are {1, 2} and {9, 10}. The centres move to 1.5 and 9.5.
- Round 3: nothing changes. $J=4\cdot0.5^2=1$.

## Build it from scratch

```python Two rules in a loop
import numpy as np

rng = np.random.default_rng(3)
X = np.vstack([rng.normal(c, 0.8, (50, 2)) for c in [(0, 0), (4, 0), (12, 0), (16, 0)]])

def kmeans(X, centres):
    for step in range(100):
        d = ((X[:, None] - centres) ** 2).sum(2)          # squared distance of every point to every centre
        owner = d.argmin(1)
        new = np.array([X[owner == k].mean(0) if np.any(owner == k) else centres[k] for k in range(len(centres))])
        if np.allclose(new, centres):
            break
        centres = new
    return centres, owner, ((X - centres[owner]) ** 2).sum(), step

results = []
for run in range(8):
    centres, owner, J, steps = kmeans(X, X[rng.choice(len(X), 4, replace=False)])
    results.append(J)
print("inertia of eight runs:")
print(np.round(results))
print("group sizes in the last one:", np.bincount(owner))
print("rounds until it stopped:", steps)
```

```output
inertia of eight runs:
[646. 617. 640. 256. 608. 614. 611. 620.]
group sizes in the last one: [  9  48  43 100]
rounds until it stopped: 3
```

::: lines
X = np.vstack | Four invented groups in a row, around 0, 4, 12 and 16
d = … owner = | Rule 1: find the nearest centre for every point
new = | Rule 2: every centre moves to the average of its points. A centre without points stays where it is
if np.allclose … break | Nothing has moved, so we are done
results = … results.append(J) | Eight runs, each starting from four points picked at random
print("inertia … print(np.round(results)) | Very different results for the same data
:::

Only one of the eight starts found the good arrangement. The others stopped with two centres sharing one group while two groups shared one centre. The inertia tells you which run to keep.

## The same thing with a library

```python Choosing K
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv").dropna()
X = StandardScaler().fit_transform(df[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]])
print("K  inertia  silhouette")
for k in range(2, 7):
    m = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"{k}  {m.inertia_:7.0f}  {silhouette_score(X, m.labels_):10.3f}")

m = KMeans(3, n_init=10, random_state=0).fit(X)
print(pd.crosstab(df["species"], m.labels_))
```

```output
K  inertia  silhouette
2      553       0.531
3      371       0.446
4      294       0.399
5      229       0.374
6      200       0.364
col_0        0    1   2
species                
Adelie     124    0  22
Chinstrap    5    0  63
Gentoo       0  119   0
```

::: lines
X = StandardScaler() | Four measurements of each penguin, scaled
for k in … print(f"{k} | `n_init=10` starts ten times and keeps the best. Read downwards: the inertia always falls, the silhouette does not
m = KMeans(3 … print(pd.crosstab | Compare the groups with the species, which the algorithm has never seen
:::

The silhouette prefers two groups, though there are three species: two of them have similar bodies. It is not wrong. It answers “which grouping is most compact?”, which is not the same as “how many species?”.

## Common mistakes

::: mistake Taking the groups as a discovery
K-means finds $K$ groups in anything, even in pure noise. Before you give the groups names, check that they come back on another sample, and that they are useful for something.
:::

- **Not scaling.** Distance again. Income in rupees will drown age in years.
- **Trusting one start.** Set `n_init` to 10 or more.
- **Expecting it to find odd shapes.** It likes round groups of similar width. For others, see the [next lessons](#/learn/density-and-hierarchy).

**Strengths:** very fast, simple, and the centres are easy to describe. **Weaknesses:** needs $K$, is pulled by outliers, and assumes round groups. **Use it** for a first look, and to compress data into typical examples. **It fails** on rings, stretched shapes and groups of very different sizes.

## Try it yourself

```exercise
{"id":"centre","level":1,"q":"A group holds the points (1, 2), (3, 6) and (5, 4). What is the second coordinate of its new centre?","answer":4,"tolerance":0.001,"slips":[{"value":3,"say":"That is the first coordinate."},{"value":12,"say":"Divide the sum by 3."}],"hints":["Average 2, 6 and 4."],"solution":["12/3 = 4"]}
```

```exercise
{"id":"sil","level":2,"q":"A point has an average distance of 2 to its own group and 5 to the nearest other one. What is its silhouette?","answer":0.6,"tolerance":0.001,"slips":[{"value":1.5,"say":"Divide by the larger of the two."},{"value":-0.6,"say":"It is b minus a."}],"hints":["(5 − 2) / 5"],"solution":["0.6"]}
```

```exercise
{"id":"stuck","level":3,"q":"The points 1, 2, 9, 10 and 30 lie on a line. K-means with two groups can stop at {1, 2} and {9, 10, 30}, with an inertia of about 281. What is the inertia of the arrangement {1, 2, 9, 10} and {30}?","answer":65,"tolerance":0.01,"slips":[{"value":16.25,"say":"The inertia is the sum of the squared distances, not their average."},{"value":22,"say":"Square the distances before you add them."}],"hints":["The centre of 1, 2, 9 and 10 is 5.5. The single point 30 is its own centre.","The distances are 4.5, 3.5, 3.5 and 4.5."],"solution":["$4.5^2 + 3.5^2 + 3.5^2 + 4.5^2 = 20.25 + 12.25 + 12.25 + 20.25 = 65$, and the point 30 adds 0.","That is far below 281, yet from the first arrangement no single step leads there. And notice what the better one does: it spends a whole group on one outlier."]}
```

**A larger challenge.** In the notebook, write the start of K-means++: pick the first centre at random, and each further one with a probability proportional to its squared distance from the nearest centre so far (`rng.choice(len(X), p=...)`). In how many of 100 runs does it find the good arrangement, compared with plain random starts?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why can you not choose K by taking the lowest inertia?","options":[
  {"t":"Inertia falls with every extra group, down to zero","ok":true,"why":"With one group per point, every distance is 0."},
  {"t":"Inertia depends on the random start","why":"It does, but that can be repaired by several starts."},
  {"t":"Inertia ignores the distances between groups","why":"True, but that is not what breaks this method."}]},
 {"id":"q2","q":"Two runs with the same K give different groups. What happened?","options":[
  {"t":"A bug in the library","why":"It is normal behaviour."},
  {"t":"They settled in different low points","ok":true,"why":"The start decides. Keep the run with the lower inertia."},
  {"t":"The data has no groups","why":"This can happen with clear groups too."}]},
 {"id":"q3","q":"What is a good use of K-means when you do have labels?","options":[
  {"t":"Replacing the classifier","why":"It ignores the labels, so it would usually be worse."},
  {"t":"None at all","why":"It is still useful for looking at the inside of a class."},
  {"t":"Finding different kinds within one class","ok":true,"why":"For example, several types of fraud that need different answers."}]}
]
```

## Summary

- Join the nearest centre, move to the average, repeat.
- It goes downhill, but may stop too early. Start several times.
- Elbow and silhouette help to choose K. Neither proves that groups exist.
- Round groups only, and scaled features only.

## Further reading

- [Arthur and Vassilvitskii, k-means++: The Advantages of Careful Seeding](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html), with a picture comparing many methods.
