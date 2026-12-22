## What are we learning?

Two other ways to find groups. **[[dbscan|DBSCAN]]** looks for crowded places, finds groups of any shape, and leaves lonely points alone. **[[hierarchical-clustering|Hierarchical clustering]]** keeps a record of how groups join, so that you can choose the level of detail afterwards.

## Why does it matter?

K-means asks you for the number of groups and then forces every point into one. Often you know neither the number nor whether every point belongs anywhere. Positions of taxis, stars in the sky, and faulty readings from a sensor all look like this.

## The idea in plain words

**DBSCAN.** Draw a small circle around a point. If at least a few others are inside, the place is crowded, and the point is a **core**. Walk from core to core as long as the circles reach. Everything you can reach is one group. Points that nobody reaches are **noise**.

**Hierarchical.** Start with every point as its own group. Join the two closest groups. Again, and again, until one is left. The record of the joins is a tree, the **[[dendrogram]]**.

::: analogy An evening in the park
From above you see clumps of people. A clump may be long and winding, along a path. You know that a couple standing apart belongs to no clump. You did not decide in advance how many clumps there should be. That is DBSCAN.
:::

## See it happen

@lab density {"data":"moons"}

1. Press **Watch it spread**, and see one group run along its crescent.
2. Make the reach longer until the two crescents melt into one, then shorter until they crumble.
3. Drag the probe into an empty place. How many points are in reach?

Now the record of joins. Drag the dashed line.

@lab dendro {"data":"three"}

1. Cut in the longest gap. That gives three groups.
2. Choose **Stretched** with **Closest pair**, then with **Furthest pair**.
3. Choose **No groups at all**. The joins grow steadily, with no clear gap.

## The mathematics

**DBSCAN** has two dials, $\varepsilon$ and `min_samples`. The neighbourhood of $p$ is

$$
N_\varepsilon(p)=\{q:\ d(p,q)\le\varepsilon\}
$$

- $p$ is a **core** if $|N_\varepsilon(p)|\ge$ `min_samples`, counting $p$ itself.
- A point within reach of a core, but not a core, is a **border** point.
- Everything else is noise.

To choose $\varepsilon$: for every point, compute the distance to its $k$-th neighbour, sort these, and look for the bend.

**Hierarchical** needs a distance between *groups*, called the **[[linkage]]**:

| Linkage | Distance between groups A and B | Tends to give |
|---|---|---|
| Single | The closest pair | Long chains |
| Complete | The furthest pair | Compact groups |
| Average | The average over all pairs | Something in between |
| Ward | How much the inertia would grow | Round groups of similar size, like K-means |

## A worked example

Points on a line: 0, 1, 1.5, 6, 6.5 and 12. Take $\varepsilon=1$ and `min_samples` 3.

- 1 reaches 0, 1 and 1.5. That is three, so it is a core.
- 0 reaches only itself and 1. It is a border point of 1’s group. The same is true of 1.5.
- 6 and 6.5 reach only each other. Two is not enough: noise. So is 12.

With `min_samples` 2, the pair {6, 6.5} would be a group. The dials decide what counts as a crowd.

## Build it from scratch

```python DBSCAN with a queue
import numpy as np

def dbscan(X, eps, need):
    near = [np.flatnonzero(np.linalg.norm(X - x, axis=1) <= eps) for x in X]
    label = np.full(len(X), -1)                       # -1 means noise
    group = 0
    for i in range(len(X)):
        if label[i] != -1 or len(near[i]) < need:
            continue                                  # already placed, or not a core
        label[i] = group
        queue = [i]
        while queue:
            p = queue.pop()
            if len(near[p]) < need:
                continue                              # border points do not spread further
            for q in near[p]:
                if label[q] == -1:
                    label[q] = group
                    queue.append(q)
        group += 1
    return label

line = np.array([[0], [1], [1.5], [6], [6.5], [12.0]])
print("need 3:", dbscan(line, 1, 3))
print("need 2:", dbscan(line, 1, 2))
```

```output
need 3: [ 0  0  0 -1 -1 -1]
need 2: [ 0  0  0  1  1 -1]
```

## The same thing with a library

```python Three methods on two crescents
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

X, truth = make_moons(400, noise=0.06, random_state=0)
rng = np.random.default_rng(0)
X = np.vstack([X, rng.uniform([-1.5, -1], [2.5, 1.5], (20, 2)) * 1.6])     # 20 strays
truth = np.r_[truth, np.full(20, -1)]

methods = {
    "K-means": KMeans(2, n_init=10, random_state=0),
    "Ward": AgglomerativeClustering(2, linkage="ward"),
    "single": AgglomerativeClustering(2, linkage="single"),
    "DBSCAN": DBSCAN(eps=0.16, min_samples=6),
    "HDBSCAN": HDBSCAN(min_cluster_size=20, copy=True),
}
for name, m in methods.items():
    got = m.fit_predict(X)
    print(f"{name:8} groups {len(set(got) - {-1})}   noise {np.sum(got == -1):3}   agreement with the truth {adjusted_rand_score(truth, got):.2f}")
```

```output
K-means  groups 2   noise   0   agreement with the truth 0.22
Ward     groups 2   noise   0   agreement with the truth 0.21
single   groups 2   noise   0   agreement with the truth 0.01
DBSCAN   groups 2   noise  16   agreement with the truth 0.98
HDBSCAN  groups 2   noise  19   agreement with the truth 0.97
```

The adjusted Rand score is 1 for identical groupings and about 0 for random ones. Single linkage fails here for a simple reason: with two groups allowed, it spends the second one on a single stray. **HDBSCAN** is a newer relative that tries all reaches at once, so groups may differ in density.

## Common mistakes

::: mistake One reach for groups of different density
DBSCAN uses the same $\varepsilon$ everywhere. If one group is dense and another thin, no value suits both. Use HDBSCAN.
:::

- **Many features.** Distances become alike, and no $\varepsilon$ separates near from far. Reduce the dimensions first.
- **Calling every noise point an error.** It may be the most interesting row in the table.
- **Hierarchical clustering on large data.** It needs all pairwise distances: 100,000 rows make 5 billion pairs.

## Try it yourself

```exercise
{"id":"core","q":"With ε = 2 and min_samples = 3, the points are 0, 1, 3, 5 and 9 on a line. How many are core points?","answer":2,"tolerance":0.01,"slips":[{"value":1,"say":"Check both 1 and 3. The distance limit includes exactly 2."},{"value":3,"say":"5 reaches only 3 and itself."},{"value":4,"say":"A core needs three points in reach, counting itself."}],"hints":["1 reaches 0, 1 and 3.","3 reaches 1, 3 and 5."],"solution":["There are 2 core points, namely the points 1 and 3.","The points 0 and 5 reach only one neighbour besides themselves, and 9 reaches nobody."]}
```

```exercise
{"id":"joins","q":"Hierarchical clustering starts with 50 points. How many joins until one group is left?","answer":49,"tolerance":0.01,"slips":[{"value":50,"say":"Each join removes one group, and you stop at one."},{"value":25,"say":"Each join combines two groups, but the result still has to join others."}],"hints":["Every join lowers the number of groups by one."],"solution":["49"]}
```

## Check your understanding

```quiz
[
 {"id":"q1","q":"You search for groups of shops in GPS data, and many shops stand alone. Which method fits best?","options":[
  {"t":"K-means","why":"It would force each lonely shop into a group and shift the centres."},
  {"t":"Ward linkage","why":"It also assigns every point."},
  {"t":"DBSCAN","ok":true,"why":"It finds dense places of any shape and marks the rest as noise."}]},
 {"id":"q2","q":"What does the height of a join in a dendrogram tell you?","options":[
  {"t":"How far apart the two groups were when they joined","ok":true,"why":"A long stretch without joins suggests a natural number of groups."},
  {"t":"How many points were joined","why":"That is the width below it."},
  {"t":"The order in which the points were entered","why":"The order of the leaves only avoids crossing lines."}]},
 {"id":"q3","q":"DBSCAN calls 70% of your points noise. What do you try first?","options":[
  {"t":"Raise min_samples","why":"That makes it even harder to be a core."},
  {"t":"A longer reach ε","ok":true,"why":"Then more places count as crowded. Check the distances to the k-th neighbour."},
  {"t":"Delete the noise","why":"It would throw away most of the data because of one setting."}]}
]
```

## Summary

- DBSCAN: crowded places joined by reach, any shape, with noise allowed.
- Hierarchical: join the closest, cut the tree where you like.
- The linkage decides which shapes you get.
- Neither needs the number of groups in advance, but both have dials that matter.

## Further reading

- [Ester and others, A Density-Based Algorithm for Discovering Clusters](https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf), the DBSCAN paper.
- [How HDBSCAN works](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html), with step-by-step pictures.
