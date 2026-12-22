## What are we learning?

Soft clustering. Instead of “this point belongs to group 2”, a **[[gaussian-mixture|Gaussian mixture]]** says “70% group 2, 30% group 1”. It is fitted with the **[[em-algorithm|EM algorithm]]**, one of the great ideas of statistics.

## Why does it matter?

Groups in the real world overlap and are rarely round. A mixture can stretch and tilt its groups, tells you how unsure it is, and gives a probability to every place. That makes it useful for spotting what is unusual. And the pattern behind EM, guessing the hidden part and then improving the model, returns in speech recognition and in modern generative models.

## The idea in plain words

Imagine that each point was made in two steps. First, one of $K$ groups was drawn by lot. Then a point was drawn from that group’s bell-shaped cloud. We see the points, but not the lots.

If we knew the groups, fitting each cloud would be easy: take the mean and the spread. If we knew the clouds, the groups would be easy: see which cloud explains a point best. We know neither. So start with a guess and take turns:

- **E step:** given the clouds, compute how much each point belongs to each of them.
- **M step:** given these shares, refit each cloud, counting every point in proportion.

::: analogy Two voices in one recording
If you knew each voice, you could tell who speaks when. If you knew who speaks when, you could learn each voice. Begin with a rough guess about either and go back and forth. Both become clear together.
:::

## See it happen

@lab kmeans {"data":"long","method":"soft","elbow":false}

1. Press **Run**. Round clouds stretch and tilt until they lie along the two groups.
2. Switch to **K-means** on the same data. It cuts across them.
3. Look at the pale places between the groups: there the model admits that it does not know.

## The mathematics

The density of the whole mixture, with shares $\pi_k$ that add up to 1:

$$
p(x)=\sum_{k=1}^{K}\pi_k\,\mathcal N(x\mid\mu_k,\Sigma_k)
$$

**E step.** The responsibility of group $k$ for point $i$ is [Bayes’ theorem](#/learn/probability-and-bayes):

$$
r_{ik}=\frac{\pi_k\,\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\,\mathcal N(x_i\mid\mu_j,\Sigma_j)}
$$

**M step.** With $n_k=\sum_i r_{ik}$, the effective number of points in the group:

$$
\mu_k=\frac1{n_k}\sum_i r_{ik}\,x_i,\qquad \pi_k=\frac{n_k}{n}
$$

$$
\Sigma_k=\frac1{n_k}\sum_i r_{ik}\,(x_i-\mu_k)(x_i-\mu_k)^\top
$$

These are the ordinary formulas for mean and covariance, with weights. Each round can only raise the likelihood of the data, or leave it unchanged.

K-means is the special case with round clouds of equal, vanishing size. Then the shares become 0 or 1.

**How many groups?** The likelihood always rises with $K$. The **[[bic|BIC]]** charges for each of the $p$ adjustable numbers:

$$
\text{BIC}=p\ln n-2\ln\hat L
$$

Lower is better.

## A worked example

Two groups on a line, each with share 0.5 and standard deviation 1, centred at 0 and 4. Where does the point 1.5 belong?

The densities are proportional to $e^{-1.5^2/2}=0.325$ and $e^{-2.5^2/2}=0.044$.

$$
r_1=\frac{0.325}{0.325+0.044}=0.88
$$

88% to the first group. The point 2 lies exactly in the middle and is shared half and half.

## Build it from scratch

```python EM on a line
import numpy as np

rng = np.random.default_rng(0)
x = np.concatenate([rng.normal(160, 6, 300), rng.normal(178, 7, 200)])     # heights of two hidden groups

mu, sd, share = np.array([150.0, 190.0]), np.array([10.0, 10.0]), np.array([0.5, 0.5])
for step in range(201):
    dens = share * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    if step in (0, 1, 5, 20, 200):
        print(f"step {step:3}  log-likelihood {np.log(dens.sum(1)).sum():9.2f}  means {mu.round(1)}  spreads {sd.round(1)}  shares {share.round(2)}")
    r = dens / dens.sum(1, keepdims=True)                                   # E: who explains each point?
    n = r.sum(0)                                                            # M: refit with those shares
    mu = (r * x[:, None]).sum(0) / n
    sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / n)
    share = n / len(x)
```

```output
step   0  log-likelihood  -2249.28  means [150. 190.]  spreads [10. 10.]  shares [0.5 0.5]
step   1  log-likelihood  -1877.88  means [159.9 178.1]  spreads [6.4 6.7]  shares [0.61 0.39]
step   5  log-likelihood  -1877.62  means [159.8 178.1]  spreads [6.2 6.6]  shares [0.6 0.4]
step  20  log-likelihood  -1877.53  means [159.6 177.9]  spreads [6.1 6.8]  shares [0.59 0.41]
step 200  log-likelihood  -1877.49  means [159.3 177.5]  spreads [5.9 7. ]  shares [0.58 0.42]
```

The likelihood never falls. The means approach 160 and 178, although nobody told the program who belongs where.

## The same thing with a library

```python Groups, doubts and BIC
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv").dropna()
X = StandardScaler().fit_transform(df[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]])
for k in range(1, 7):
    print(k, "groups, BIC", round(GaussianMixture(k, covariance_type="tied", n_init=5, random_state=0).fit(X).bic(X), 1))

gm = GaussianMixture(3, covariance_type="tied", n_init=5, random_state=0).fit(X)
print("agreement with the species:  mixture", round(adjusted_rand_score(df["species"], gm.predict(X)), 2),
      "  K-means", round(adjusted_rand_score(df["species"], KMeans(3, n_init=10, random_state=0).fit_predict(X)), 2))
sure = gm.predict_proba(X).max(1)
print("points it is less than 90% sure of:", int((sure < 0.9).sum()), "of", len(X))
```

```output
1 groups, BIC 3040.3
2 groups, BIC 2599.2
3 groups, BIC 2456.2
4 groups, BIC 2442.0
5 groups, BIC 2459.3
6 groups, BIC 2470.5
agreement with the species:  mixture 0.96   K-means 0.8
points it is less than 90% sure of: 10 of 333
```

BIC narrowly prefers four groups to three. A difference this small is no verdict, and here we know better: there are three species. `tied` means that all groups share one shape. With less freedom there are fewer numbers to estimate, and here that fits: the three species differ in place more than in shape.

## Common mistakes

::: mistake A group that collapses onto one point
If a cloud shrinks onto a single point, its density there grows without limit, and so does the likelihood. Libraries add a small amount to every spread (`reg_covar`) to prevent it. If a group has a tiny share, be suspicious.
:::

- **One start.** EM climbs to a nearby peak, not the highest. Use `n_init`.
- **Full covariances in many dimensions.** 50 features need 1,275 numbers per group. Choose `diag` or `tied`.
- **Taking the bells literally.** A curved group may be covered by several bells. More components do not mean more real groups.

## Try it yourself

```exercise
{"id":"resp","q":"For one point, share × density is 0.03 for group A and 0.01 for group B. What is the responsibility of A?","answer":0.75,"tolerance":0.001,"slips":[{"value":0.03,"say":"Divide by the sum over the groups."},{"value":3,"say":"That is the ratio. Turn it into a share."}],"hints":["0.03 / (0.03 + 0.01)"],"solution":["0.75"]}
```

```exercise
{"id":"mean","q":"Two points, 10 and 20, have responsibilities 0.2 and 0.8 for a group. What is the new mean of the group?","answer":18,"tolerance":0.001,"slips":[{"value":15,"say":"Weight the points by their responsibilities."}],"hints":["(0.2 × 10 + 0.8 × 20) / (0.2 + 0.8)"],"solution":["2 + 16 = 18"]}
```

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does the E step compute?","options":[
  {"t":"New centres and spreads","why":"That is the M step."},
  {"t":"How much each group is responsible for each point","ok":true,"why":"It applies Bayes’ theorem with the current clouds."},
  {"t":"The error of the model","why":"The likelihood can be read off along the way, but it is not the purpose."}]},
 {"id":"q2","q":"When would you prefer a mixture to K-means?","options":[
  {"t":"Groups overlap and are stretched in different directions","ok":true,"why":"Each group has its own covariance, and shares express the overlap."},
  {"t":"You have a billion rows and little time","why":"K-means is much cheaper."},
  {"t":"The groups are rings","why":"Neither suits rings. Think of DBSCAN."}]},
 {"id":"q3","q":"Why not choose the number of groups by the highest likelihood?","options":[
  {"t":"Likelihoods of different models may not be compared","why":"On the same data they may."},
  {"t":"The likelihood is hard to compute","why":"It is a by-product of the E step."},
  {"t":"It never falls when a group is added","ok":true,"why":"That is why BIC charges for each extra number."}]}
]
```

## Summary

- A mixture explains data as several overlapping bells.
- EM takes turns: responsibilities, then refit.
- K-means is the limit with round clouds and hard decisions.
- BIC balances fit against the number of dials.

## Further reading

- [scikit-learn: Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html)
- [Deisenroth, Faisal and Ong, Mathematics for Machine Learning](https://mml-book.github.io/), chapter 11. Free.
