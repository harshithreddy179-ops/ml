## The problem

A shop asks: “What kinds of customers do we have?” Find groups, draw them in two dimensions, describe each in one sentence a shopkeeper would understand, and argue that they are not an accident of the algorithm.

## What you need

[K-means](#/learn/k-means), [Gaussian mixtures](#/learn/gaussian-mixtures), [PCA](#/learn/pca), and a look at [what t-SNE maps do not say](#/learn/tsne-and-umap).

## The data

500 customers in [shoppers.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/shoppers.csv): visits per month, average basket in rupees, share bought on offer, share bought after 6 pm, and days since the last visit. **This data is simulated**, and some customers follow no pattern at all.

## What you will have at the end

A number of groups you can defend, a profile of each, one picture, and a test of stability.

## Step by step

1. Look at each column. Which are skewed? Consider a logarithm for the basket and for the days.
2. Scale. Then compute the inertia and the silhouette for 2 to 8 groups.
3. The silhouette may prefer 2. Is that answer useful to the shop? Look at 4 and 5 as well.
4. Describe every group by its *medians*, in original units.
5. Flatten the scaled data with PCA to two numbers per customer, and draw it. How much of the spread does the picture show?
6. Stability: cluster two random halves separately, then compare how they group the same customers.
7. Give each group a name and one action.

## The mathematics

To compare two groupings of the same customers, count pairs. The **Rand index** is the share of pairs on which both agree: together in both, or apart in both. The *adjusted* version subtracts what chance would give:

$$
\text{ARI}=\frac{\text{RI}-\mathbb E[\text{RI}]}{\max(\text{RI})-\mathbb E[\text{RI}]}
$$

1 means identical, 0 means no better than chance. The names of the groups do not matter, only who is with whom.

## Starter code

```starter
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/shoppers.csv"

def prepare(df):
    """Return a scaled array, with skewed columns tamed first."""
    # your code
    return df.to_numpy()

def stability(X, k, seed=0):
    """Fit K-means on two random halves, let both label all of X, return the adjusted Rand index."""
    # your code
    return 0.0
```

```tests
import numpy as np
df = pd.read_csv(URL)
X = prepare(df)
assert X.shape == (500, 5)
assert np.allclose(X.mean(0), 0, atol=1e-6) and np.allclose(X.std(0), 1, atol=0.01), "scale every column"
real = np.mean([stability(X, 4, s) for s in range(10)])
noise = np.random.default_rng(0).normal(size=X.shape)
fake = np.mean([stability(noise, 4, s) for s in range(10)])
assert real > 0.7, f"four groups should come back: {real:.2f}"
assert fake < real - 0.2, "noise should be less stable than the data"
print(f"All tests passed. Stability: shoppers {real:.2f}, pure noise {fake:.2f}")
```

## Hints

::: hint Which columns are skewed?
The basket and the days since the last visit have long tails. `np.log1p` calms them.
:::
::: hint How do I compare two halves that contain different people?
Fit one K-means on each half. Both can then `predict` a group for *all* 500 customers. Compare these two lists with `adjusted_rand_score`.
:::
::: hint How do I describe a group?
`df.assign(group=labels).groupby("group").median()`. Then look for the column in which the group differs most from the overall median.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/shoppers.csv"

def prepare(df):
    df = df.copy()
    for column in ["average_basket", "days_since_last", "visits_per_month"]:
        df[column] = np.log1p(df[column])
    return StandardScaler().fit_transform(df)

def stability(X, k, seed=0):
    rows = np.random.default_rng(seed).permutation(len(X))
    half = len(X) // 2
    a, b = (KMeans(k, n_init=10, random_state=seed).fit(X[part]) for part in (rows[:half], rows[half:]))
    return adjusted_rand_score(a.predict(X), b.predict(X))

df = pd.read_csv(URL)
X = prepare(df)
for k in range(2, 8):
    print(k, "groups, stability", np.mean([stability(X, k, s) for s in range(10)]).round(2))
labels = KMeans(4, n_init=10, random_state=0).fit_predict(X)
print(df.assign(group=labels).groupby("group").median().round(2).to_string())
```

```output
2 groups, stability 0.99
3 groups, stability 0.42
4 groups, stability 0.98
5 groups, stability 0.98
6 groups, stability 0.86
7 groups, stability 0.75
       visits_per_month  average_basket  share_on_offer  share_after_6pm  days_since_last
group                                                                                    
0                   7.1           426.0            0.26             0.15              4.0
1                   1.0          4018.5            0.12             0.70             43.5
2                   4.0           687.0            0.69             0.44              8.0
3                   2.1           790.0            0.13             0.19             11.0
```
:::

## Common mistakes

- Clustering the two-dimensional picture instead of the data.
- Group names that flatter: “loyal premium customers” for people who came twice.
- Forgetting that some customers fit nowhere. Forcing them into a group blurs its profile.

## Take it further

- Use DBSCAN to separate the customers without a pattern first. Do the groups become clearer?
- Come back with a second sample a “month” later. Do people stay in their groups?
