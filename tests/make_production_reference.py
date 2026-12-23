"""Writes tests/reference-production.json: answers of scikit-learn, SciPy, Gymnasium and NetworkX.

The unit tests of the laboratories of modules 21 to 24 hold the site's JavaScript against them.
Run it again only to change the examples:  python3 tests/make_production_reference.py
"""
import json
from pathlib import Path

import gymnasium
import networkx
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import binomtest
from sklearn.linear_model import Ridge

here = Path(__file__).parent
rng = np.random.default_rng(5)
days = pd.read_csv(here.parent / "assets/data/bikes.csv").head(200)
t = days.temp / 10
X = np.column_stack([np.ones(200), t, t**2, t**3, days.sky == "cloudy", days.sky == "wet",
                     days.humidity / 100, days.workday]).astype(float)

a, b = rng.normal(0, 1, 300), rng.normal(0.4, 1.2, 200)
edges = np.quantile(a, [0.2, 0.4, 0.6, 0.8])
p, q = (np.maximum(np.bincount(np.searchsorted(edges, v), minlength=5) / len(v), 0.001) for v in (a, b))

# The slippery-free walk: exact values of the maze by value iteration.
world = ["S..#....", ".#...##.", ".#.#....", "...#.#.X", ".#...#.G"]
value = np.zeros((5, 8))
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
for _ in range(400):
    for r in range(5):
        for c in range(8):
            if world[r][c] in "#XG":
                continue
            options = []
            for dr, dc in moves:
                y, x = r + dr, c + dc
                if not (0 <= y < 5 and 0 <= x < 8) or world[y][x] == "#":
                    y, x = r, c
                options.append({"G": 20, "X": -20}.get(world[y][x], -1 + 0.95 * value[y, x]))
            value[r, c] = max(options)

pole = gymnasium.make("CartPole-v1").unwrapped
pole.reset(seed=0)
pole.state = np.array([0.03, -0.02, 0.04, 0.01])
walk = [pole.state.tolist()]
pushes = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
for push in pushes:
    pole.step(push)
    walk.append([float(v) for v in pole.state])

club = networkx.karate_club_graph()
swing = solve_ivp(lambda t, s: [s[1], -0.6 * s[1] - 5 * s[0]], (0, 6), [1, 0],
                  t_eval=[0, 1, 2.5, 6], rtol=1e-10, atol=1e-12)
out = {
    "bikes": Ridge(alpha=0.1, fit_intercept=False).fit(X, days.rides).coef_.tolist(),
    "psi": {"a": a.tolist(), "b": b.tolist(), "value": float(((q - p) * np.log(q / p)).sum())},
    "coin": [[x, y, float(binomtest(x, x + y).pvalue)] for x, y in [(3, 9), (10, 10), (31, 14), (0, 5)]],
    "maze": value.round(9).tolist(),
    "pole": {"pushes": pushes, "walk": walk},
    "club": {"edges": sorted(sorted(e) for e in club.edges()),
             "teacher": [n for n in club if club.nodes[n]["club"] == "Mr. Hi"]},
    "spring": swing.y[0].tolist(),
}
(here / "reference-production.json").write_text(json.dumps(out))
