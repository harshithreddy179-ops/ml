## What are we learning?

How to draw a map of data with many dimensions so that similar things lie side by side. The two best-known tools are **[[tsne|t-SNE]]** and **[[umap|UMAP]]**. You will also learn what such maps do *not* say, which matters more.

After this lesson you can:

- read a map of high-dimensional data without being fooled by it,
- say what perplexity means,
- measure how well the neighbours were kept.

## Why does it matter?

These colourful maps are everywhere: cells in biology, words in language models, songs on a streaming service. They are among the most useful pictures in machine learning, and the most often misread.

## The idea in plain words

PCA makes a shadow. Points far apart in space can fall on the same spot of the shadow. t-SNE gives up on shadows. It asks for one thing only: *whoever is close neighbours in the full space should be close neighbours on the map.*

It starts with a random heap on the plane. Then every pair of neighbours pulls together, and all points push each other away. It lets go and waits until everything settles.

::: analogy A seating plan for a wedding
You try to seat 300 guests in a room so that friends sit together. You will manage most friendships. But whether the cousins’ table stands next to the window or the door means nothing, and neither does the empty space between two tables.
:::

## See it happen

300 images of handwritten digits. The algorithm sees 64 pixels for each, and never the labels.

@lab embed {"method":"tsne"}

1. Watch it sort the digits. Point at some that sit in the wrong group. Would you have read them correctly?
2. Compare with **PCA**.
3. Set **perplexity** to 3. Groups crumble into pieces that mean nothing.
4. Choose **What the algorithm knows**. How many groups would you count without the labels?

## The mathematics

For each pair, turn distance into a probability of being neighbours. In the full space, use a bell curve:

$$
p_{j\mid i}\propto e^{-\lVert x_i-x_j\rVert^2/2\sigma_i^2}
$$

::: symbols
$p_{j\mid i}$ | p j given i | how strongly point $i$ regards point $j$ as a neighbour
$\lVert x_i-x_j\rVert^2$ | the squared distance | between the two in the full space, with all its dimensions
$\sigma_i$ | sigma i | the width of the bell around point $i$
$\propto$ | is proportional to | afterwards the values are divided by their sum, so that they add up to 1
:::

Every point gets its own width $\sigma_i$, chosen so that it has a certain effective number of neighbours. This number is the **[[perplexity]]**, usually 5 to 50. On the map, use a curve with heavier tails:

$$
q_{ij}\propto\frac{1}{1+\lVert y_i-y_j\rVert^2}
$$

::: symbols
$y_i,\; y_j$ | y i and y j | the places of the two points on the map. These are not labels
$q_{ij}$ | q i j | how strongly the two are neighbours on the map
:::

Then move the points $y_i$ by gradient descent, to make the two sets of probabilities agree:

$$
\text{KL}(P\,\Vert\,Q)=\sum_{i\ne j}p_{ij}\ln\frac{p_{ij}}{q_{ij}}
$$

::: symbols
$P,\; Q$ | P and Q | all neighbourhoods in the full space, and all neighbourhoods on the map
$\text{KL}(P\,\Vert\,Q)$ | the K L divergence of P and Q | how badly the map imitates the real neighbourhoods. 0 means perfectly
$\ln\frac{p_{ij}}{q_{ij}}$ | the logarithm of the ratio | 0 when both agree about this pair
:::

This measure is lopsided on purpose. Placing true neighbours far apart is expensive ($p$ large, $q$ small). Placing strangers fairly close is cheap. So neighbourhoods are kept, and large distances are not.

::: check You run t-SNE twice, and the two pictures look different. Is something broken?
No. It starts from a random heap, and many arrangements keep the neighbourhoods equally well, for example the same map turned or mirrored. What should stay the same is who sits next to whom. Compare that, and not the pictures.
:::

**Why the heavy tails?** In 64 dimensions a point can have many neighbours all at the same distance. On a plane there is no room. The heavier tail allows moderately distant points to sit much further out, which leaves space between groups.

**UMAP** follows the same plan: a graph of neighbours, then a layout with pull and push. It uses another measure of disagreement, and samples only a few of the pushes. It is usually faster on large data, and it can place new points on an existing map.

## A worked example

One point has three others at squared distances 1, 1 and 9, with $2\sigma^2=2$.

The bell curve gives $e^{-0.5}=0.607$ twice, and $e^{-4.5}=0.011$. As shares: 0.495, 0.495 and 0.009.

The effective number of neighbours is 2 to the power of the entropy, here about 2.1. The third point hardly counts. To reach a perplexity of 3, σ would have to grow until the far point counted as much as the near ones.

## Build it from scratch

The full method needs a page of code. This is its first half: finding the width that gives the wanted perplexity.

```python Every point gets its own width
import numpy as np

def shares(d2, sigma):
    p = np.exp(-(d2 - d2.min()) / (2 * sigma ** 2))
    return p / p.sum()

def perplexity(p):
    p = p[p > 0]
    return 2 ** -(p * np.log2(p)).sum()

def find_sigma(d2, wanted):
    low, high = 1e-3, 1e3
    for _ in range(60):                        # halve the interval again and again
        mid = (low * high) ** 0.5
        low, high = (mid, high) if perplexity(shares(d2, mid)) < wanted else (low, mid)
    return mid

rng = np.random.default_rng(0)
crowd = rng.normal(0, 0.3, (100, 5))
sparse = rng.normal(8, 3.0, (100, 5))
X = np.vstack([crowd, sparse])
for name, i in [("in the crowd", 0), ("in the sparse group", 150)]:
    d2 = np.delete(((X - X[i]) ** 2).sum(1), i)
    s = find_sigma(d2, 20)
    print(f"{name:20} sigma {s:.2f}   perplexity {perplexity(shares(d2, s)):.1f}")
```

```output
in the crowd         sigma 0.19   perplexity 20.0
in the sparse group  sigma 2.67   perplexity 20.0
```

::: lines
def shares … return p / p.sum() | Squared distances go in, and shares that add up to 1 come out
def perplexity … return 2 ** | 2 to the power of the [[entropy]]: the effective number of neighbours
def find_sigma … return mid | Too few effective neighbours? Make the bell wider. Too many? Narrower. Each round halves the range in which the answer lies
crowd = … X = | A dense group and a sparse one, with 100 points each
for name, i in … print(f"{name | One point from each group, both with a perplexity of 20
:::

The dense and the sparse group get very different widths. On the map, both will appear about equally large. So **the size of a group on the map says nothing about its size in reality.**

## The same thing with a library

```python How well are neighbours kept?
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

X, y = load_digits(return_X_y=True)
X = X[:900] / 16
for name, method in [("PCA", PCA(2)), ("t-SNE, perplexity 5", TSNE(perplexity=5, random_state=0)), ("t-SNE, perplexity 30", TSNE(perplexity=30, random_state=0))]:
    print(f"{name:21} trustworthiness {trustworthiness(X, method.fit_transform(X), n_neighbors=10):.3f}")
```

```output
PCA                   trustworthiness 0.803
t-SNE, perplexity 5   trustworthiness 0.990
t-SNE, perplexity 30  trustworthiness 0.993
```

::: lines
X, y = … X = X[:900] | 900 pictures of digits
for name, method in … print(f"{name | Three maps of the same data. `fit_transform` gives each digit two coordinates, and `trustworthiness` compares the neighbours on the map with the real ones
:::

Trustworthiness is 1 if all neighbours on the map are neighbours in reality. UMAP is a separate package: `pip install umap-learn`, then `umap.UMAP(n_neighbors=15, min_dist=0.1).fit_transform(X)`.

## Common mistakes

::: mistake Reading distances between groups
Two groups at opposite ends of the map are not necessarily more different than two that lie side by side. Run it again with another seed, and they may have changed places.
:::

- **Seeing groups that do not exist.** Low perplexity makes clumps out of pure noise. Try several values and believe only what stays.
- **Clustering the map.** Cluster the original data, or a PCA of it. Use the map to *look* at the result.
- **Feeding the map to a classifier.** Plain t-SNE has no way to place new points.
- **Thousands of raw features.** Reduce to about 50 with PCA first. It is faster and removes noise.

## Try it yourself

```exercise
{"id":"tail","level":1,"q":"On the map, two points are at distance 3. What is $1/(1+d^2)$?","answer":0.1,"tolerance":0.001,"slips":[{"value":0.25,"say":"Square the distance first."}],"hints":["1 / (1 + 9)"],"solution":["0.1"]}
```

```exercise
{"id":"perp","level":2,"q":"A point gives equal shares to 8 neighbours and zero to all others. What is its perplexity?","answer":8,"tolerance":0.01,"slips":[{"value":3,"say":"That is the entropy in bits. Perplexity is 2 to that power."}],"hints":["The entropy of 8 equal shares is 3 bits.","2³"],"solution":["8. Perplexity counts effective neighbours."]}
```

```exercise
{"id":"uneven","level":3,"q":"A point gives the shares $\\tfrac12$, $\\tfrac14$ and $\\tfrac14$ to three neighbours. What is its perplexity? Give two decimals.","answer":2.83,"tolerance":0.01,"slips":[{"value":1.5,"say":"That is the entropy in bits. Raise 2 to that power."},{"value":3,"say":"That would be right for three equal shares."}],"hints":["$\\log_2 \\tfrac12 = -1$ and $\\log_2 \\tfrac14 = -2$.","The entropy is $\\tfrac12 \\cdot 1 + \\tfrac14 \\cdot 2 + \\tfrac14 \\cdot 2$."],"solution":["The entropy is $0.5 + 0.5 + 0.5 = 1.5$ bits.","$2^{1.5} = 2.83$. A little less than three neighbours, because one of them dominates."]}
```

**A larger challenge.** In the notebook, shuffle every column of the digits separately. That destroys all structure, but every pixel keeps its values. Map the result with the perplexities 5, 30 and 100. What do you see, and how would you convince a colleague that those groups are not real?

## Check your understanding

```quiz
[
 {"id":"q1","q":"On a t-SNE map, group A is twice as wide as group B. What follows?","options":[
  {"t":"A is more varied than B","why":"Each point’s width was adapted to its surroundings, which evens out densities."},
  {"t":"A contains twice as many points","why":"More points take more room, but width alone does not tell you."},
  {"t":"Nothing about their real spread","ok":true,"why":"The method does not preserve the sizes of groups."}]},
 {"id":"q2","q":"You need two numbers per row as input for a model that will later see new rows. Which method?","options":[
  {"t":"PCA","ok":true,"why":"It is a fixed formula that can be applied to any new row."},
  {"t":"t-SNE","why":"It has no formula for new points."},
  {"t":"Either one","why":"Only one of them can treat rows it has not seen."}]},
 {"id":"q3","q":"How do you check whether the groups on a map are real?","options":[
  {"t":"Look whether they are clearly separated","why":"Clear gaps can appear in noise."},
  {"t":"Vary the seed and the perplexity, and check in the original space","ok":true,"why":"Real structure survives, and can also be measured without the map."},
  {"t":"Run it for longer","why":"That only settles the layout."}]}
]
```

## Summary

- t-SNE and UMAP keep neighbours together, not distances.
- Perplexity is the effective number of neighbours.
- Group sizes, gaps and positions on the map carry little or no meaning.
- Use them for looking. Do the measuring in the original space.

## Further reading

- [Wattenberg, Viégas and Johnson, How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/). Interactive, and essential.
- [van der Maaten and Hinton, Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html)
- [UMAP documentation: How UMAP works](https://umap-learn.readthedocs.io/en/latest/how_umap_works.html)
