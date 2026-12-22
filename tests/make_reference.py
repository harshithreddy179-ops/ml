"""Writes tests/reference.json: what scikit-learn, SciPy, statsmodels and SHAP answer on small datasets.

The unit tests hold the site's own JavaScript implementations against these numbers.
Run it again only to change the dataset:  python3 tests/make_reference.py
"""
import json
from pathlib import Path

import numpy as np
import shap
from scipy.cluster.hierarchy import linkage
from scipy.special import logit
from scipy.stats import norm
from sklearn.calibration import calibration_curve
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, ndcg_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

X, y = make_moons(60, noise=0.18, random_state=4)
X = np.round(X * 2, 4)
grid = np.array([[a + 0.03, b + 0.07] for a in range(-3, 5) for b in range(-2, 4)])
start = X[:3]
x = np.round(np.linspace(0.3, 9.7, 20), 4)
target = np.round(np.sin(x) * 3 + x + np.random.default_rng(2).normal(0, 0.4, 20), 4)
powers = np.stack([(x / 5 - 1) ** k for k in range(1, 7)], 1)
ridge = Ridge(alpha=0.5).fit(powers, target)
lasso = Lasso(alpha=0.5, tol=1e-10, max_iter=100_000).fit(powers, target)
k_means = KMeans(3, init=start, n_init=1, tol=0).fit(X)
mixture = GaussianMixture(3, means_init=start, reg_covar=0, tol=1e-10, max_iter=2000).fit(X)
wide = np.round(np.random.default_rng(1).normal(size=(30, 4)) @ np.diag([3, 2, 1, 0.5]), 4)
share = lambda model: model.fit(X, y).predict_proba(grid)[:, 1].round(8).tolist()
scores = np.round(X[:, 0] - X[:, 1])
stage = GradientBoostingRegressor(n_estimators=30, learning_rate=0.2, max_depth=2, random_state=0)

# Promised chances, and what happened.
rng = np.random.default_rng(6)
told = np.round(rng.uniform(0.02, 0.98, 400), 4)
came = (rng.random(400) < 1 / (1 + np.exp(-logit(told) / 2 - 0.3))).astype(int)
curve = LogisticRegression(alpha=0, tol=1e-12, max_iter=1000).fit(logit(told)[:, None], came)
asked = np.round(np.linspace(0.03, 0.97, 25), 4)
often, said = calibration_curve(came, told, n_bins=10, strategy="uniform")

# Eight years of an invented monthly series.
months = np.arange(96)
series = np.round(40 + 0.3 * months + 6 * np.sin(2 * np.pi * months / 12) + rng.normal(0, 1.2, 96), 4)
parts = seasonal_decompose(series, period=12)
hidden = lambda v: [None if np.isnan(q) else float(q) for q in v]
alpha, beta, gamma = 0.3, 0.1, 0.2
level = series[:12].mean()
winters = ETSModel(series[12:], error="add", trend="add", seasonal="add", seasonal_periods=12, initialization_method="known", initial_level=level,
                   initial_trend=(series[12:24].mean() - level) / 12, initial_seasonal=series[:12] - level)
# This class moves slope and season by the surprise itself, so its dials are products of ours.
winters = winters.smooth([alpha, alpha * beta, gamma * (1 - alpha)])
past = np.stack([series[3 - k:-k] for k in (1, 2, 3)], 1)
line = LinearRegression().fit(past, series[3:])

# Twelve tries of an expensive experiment.
tried = np.round(rng.random((12, 2)), 4)
score = np.round(np.sin(3 * tried[:, 0]) - (tried[:, 1] - 0.4) ** 2, 4)
places = np.round(rng.random((15, 2)), 4)
expected, unsure = GaussianProcessRegressor(RBF(0.2, "fixed"), alpha=1e-3, optimizer=None, normalize_y=True).fit(tried, score).predict(places, return_std=True)
z = (expected - score.max()) / unsure

# Fair shares, for a model that the test writes down once more in JavaScript.
judge = lambda A: A[:, 0] * A[:, 1] + 2 * A[:, 2] - np.where(A[:, 3] > 0, A[:, 0], 0)
crowd = np.round(rng.normal(size=(20, 4)), 4)
person = np.array([[1.5, -0.7, 0.4, 0.9]])
shares = shap.explainers.Exact(judge, shap.maskers.Independent(crowd))(person)
grades = [3, 0, 2, 1, 0, 3]

# Linear models on a table with four columns.
amount = np.round(wide @ [1.5, 0, -2, 0.1] + 3 + np.random.default_rng(3).normal(0, 0.5, 30), 4)
yes = (amount > np.median(amount)).astype(int)
flat = lambda model: [float(np.ravel(model.intercept_)[0]), *np.ravel(model.coef_).tolist()]

answer = {
    "points": [{"x": float(a), "y": float(b), "label": int(c)} for (a, b), c in zip(X, y)], "grid": grid.tolist(),
    "knn": share(KNeighborsClassifier(5)), "bayes": share(GaussianNB()), "tree": share(DecisionTreeClassifier(max_depth=3, random_state=0)),
    "svm": SVC(C=2, gamma=0.5, tol=1e-8).fit(X, y).decision_function(grid).round(6).tolist(),
    "line": np.stack([x, target], 1).tolist(), "ridge": [float(ridge.intercept_), *ridge.coef_.tolist()], "lasso": [float(lasso.intercept_), *lasso.coef_.tolist()],
    "boosted": stage.fit(x[:, None], target).predict(x[:, None]).tolist(),
    "inertia": k_means.inertia_, "silhouette": float(silhouette_score(X, k_means.labels_)), "dbscan": DBSCAN(eps=0.6, min_samples=4).fit(X).labels_.tolist(),
    "joins": {kind: linkage(X, kind)[:, 2].round(8).tolist() for kind in ("single", "complete", "average", "ward")},
    "likelihood": float(mixture.score(X) * len(X)),
    "wide": wide.tolist(), "variance": PCA().fit(wide).explained_variance_.tolist(),
    "scores": scores.tolist(), "auc": float(roc_auc_score(y, scores)),
    "promises": {"p": told.tolist(), "y": came.tolist(), "platt": [float(curve.coef_[0, 0]), float(curve.intercept_[0])], "at": asked.tolist(),
                 "isotonic": IsotonicRegression(out_of_bounds="clip").fit(told, came).predict(asked).tolist(), "brier": float(brier_score_loss(came, told)), "said": said.tolist(), "often": often.tolist()},
    "series": {"v": series.tolist(), "trend": hidden(parts.trend), "season": parts.seasonal.tolist(), "rest": hidden(parts.resid), "acf": acf(series, nlags=15).tolist(),
               "dials": [alpha, beta, gamma], "winters": winters.forecast(12).tolist(), "line": [float(line.intercept_), *line.coef_.tolist()]},
    "tries": {"x": tried.tolist(), "y": score.tolist(), "at": places.tolist(), "mean": expected.tolist(), "sd": unsure.tolist(), "gain": ((expected - score.max()) * norm.cdf(z) + unsure * norm.pdf(z)).tolist()},
    "credit": {"crowd": crowd.tolist(), "x": person[0].tolist(), "base": float(shares.base_values[0]), "values": shares.values[0].tolist()},
    "table": {"y": amount.tolist(), "yes": yes.tolist(), "ridge": flat(Ridge(alpha=2).fit(wide, amount)), "lasso": flat(Lasso(alpha=0.3, tol=1e-12, max_iter=100_000).fit(wide, amount)),
              "logistic": flat(LogisticRegression(alpha=0.5, tol=1e-12, max_iter=5000).fit(wide, yes))},
    "ranked": {"average": float(average_precision_score([g > 0 for g in grades], [6, 5, 4, 3, 2, 1])), "grades": grades, "ndcg": float(ndcg_score([[2 ** g - 1 for g in grades]], [[6, 5, 4, 3, 2, 1]]))},
}
Path(__file__).with_name("reference.json").write_text(json.dumps(answer))
