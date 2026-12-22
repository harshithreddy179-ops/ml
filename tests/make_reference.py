"""Writes tests/reference.json: what scikit-learn and SciPy answer on one small dataset.

The unit tests hold the site's own JavaScript implementations against these numbers.
Run it again only to change the dataset:  python3 tests/make_reference.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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
stage = GradientBoostingRegressor(n_estimators=30, learning_rate=0.2, max_depth=2, random_state=0, criterion="squared_error")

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
}
Path(__file__).with_name("reference.json").write_text(json.dumps(answer))
