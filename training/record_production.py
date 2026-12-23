"""Records the experiments behind four laboratories of Phase 7 (about two minutes).

    python3 training/record_production.py

assets/data/runs.json     48 training runs on the bike data, with everything that a tracker would note
assets/data/luck.json     3 activation functions with 40 seeds each, and 5 classifiers on the same 500 digits
assets/data/parcels.json  six model files, taken apart without loading them
"""
import hashlib
import json
import os
import pathlib
import pickle
import pickletools
import warnings
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
OUT = pathlib.Path(__file__).parent.parent / "assets/data"
write = lambda name, value: (OUT / name).write_text(json.dumps(value, separators=(",", ":"), ensure_ascii=False) + "\n")

# ---- runs
days = pd.read_csv(OUT / "bikes.csv")
days["wet"] = (days.sky == "wet").astype(int)
clean, leaky = days[days.date < "2012-07-01"], days[days.date < "2012-10-01"]  # the second file contains the exam
exam, later = days[(days.date >= "2012-07-01") & (days.date < "2012-10-01")], days[days.date >= "2012-10-01"]
mark = lambda table: hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()[:6]
MODELS = {"line": lambda s: Ridge(1.0), "forest": lambda s: RandomForestRegressor(100, min_samples_leaf=3, random_state=s), "boosting": lambda s: HistGradientBoostingRegressor(max_iter=80, learning_rate=0.08, min_samples_leaf=8, random_state=s)}
COLUMNS = {"weather": ["temp", "humidity", "wind"], "weather, rain, workday": ["temp", "humidity", "wind", "wet", "workday"]}
runs = []
for i, (model, columns, window) in enumerate(product(MODELS, COLUMNS, (30, 60, 120, 365, 547))):
    seed = None if model == "forest" and i % 5 == 1 else 0
    fitted = MODELS[model](seed).fit(clean.tail(window)[COLUMNS[columns]], clean.tail(window).rides)
    runs.append((model, columns, window, seed, mark(clean), fitted))
for model, window in product(MODELS, (60, 120, 365)):  # somebody took the newer file, and did not notice
    fitted = MODELS[model](0).fit(leaky.tail(window)[COLUMNS["weather, rain, workday"]], leaky.tail(window).rides)
    runs.append((model, "weather, rain, workday", window, 0, mark(leaky), fitted))
order = np.random.default_rng(4).permutation(len(runs))
rows = []
for k, i in enumerate(order):
    model, columns, window, seed, data, fitted = runs[i]
    miss = lambda t: round(float(abs(fitted.predict(t[COLUMNS[columns]]) - t.rides).mean()))
    rows.append([k + 1, model, columns, window, seed, data, miss(exam), miss(later)])
write("runs.json", {"clean": mark(clean), "leaky": mark(leaky), "rows": rows})
print(pd.DataFrame(rows, columns=["run", "model", "columns", "days", "seed", "data", "exam", "later"]).sort_values("exam").head(16).to_string())

# ---- luck
X, y = load_digits(return_X_y=True)
Xa, Xt, ya, yt = train_test_split(X / 16, y, train_size=300, test_size=797, stratify=y, random_state=0)
net = lambda act, seed: round(100 * MLPClassifier((32,), activation=act, max_iter=60, learning_rate_init=0.01, random_state=seed).fit(Xa, ya).score(Xt, yt), 2)
scores = {act: Parallel(4, prefer="threads")(delayed(net)(act, s) for s in range(40)) for act in ("relu", "tanh", "logistic")}
print({a: (np.mean(v).round(2), np.std(v, ddof=1).round(2)) for a, v in scores.items()})
Xb, Xe, yb, ye = train_test_split(X / 16, y, train_size=300, test_size=500, stratify=y, random_state=0)
JUDGED = {"support vector machine": SVC(), "logistic regression": LogisticRegression(max_iter=1000), "3 nearest neighbours": KNeighborsClassifier(3), "small network": MLPClassifier((32,), max_iter=300, random_state=0), "decision tree": DecisionTreeClassifier(random_state=0)}
right = {name: "".join(map(str, (m.fit(Xb, yb).predict(Xe) == ye).astype(int))) for name, m in JUDGED.items()}
print({n: v.count("1") for n, v in right.items()})
write("luck.json", {"seeds": scores, "right": right})

# ---- parcels: what a file would do, read without doing it
class Runs:
    def __init__(self, call, *args): self.call, self.args = call, args
    def __reduce__(self): return self.call, self.args
def steps(data):
    """The functions that a pickle file fetches and calls, in order. Nothing is run."""
    out, seen, memo = [], [None, None], []
    for code, value, _ in pickletools.genops(data):
        if code.name == "MEMOIZE":
            memo.append(seen[-1])
        elif code.name in ("BINGET", "LONG_BINGET"):
            seen.append(memo[value])
        elif code.name == "STACK_GLOBAL":
            out.append(["takes", f"{seen[-2]}.{seen[-1]}"])
            seen.append(None)
        elif code.name in ("REDUCE", "NEWOBJ", "NEWOBJ_EX", "BUILD"):
            out.append(["fills in" if code.name == "BUILD" else "calls", ""])
            seen.append(None)
        elif "UNICODE" in code.name:
            seen.append(value)
        elif code.name not in ("PROTO", "FRAME", "MARK", "STOP"):
            seen.append(None)
    return out
fitted = Ridge().fit(clean[["temp", "humidity", "wind"]].to_numpy(), clean.rides)
quiet = {"weights": [131.2, -24.6, -38.0], "start": 4021.5}
parcels = {"ridge": steps(pickle.dumps(fitted)), "numbers": steps(pickle.dumps(quiet)),
           "shell": steps(pickle.dumps([quiet, Runs(os.system, "echo this could be any command")])),
           "code": steps(pickle.dumps({"weights": Runs(eval, "[print('hello'), [1.0, 2.0]][1]")}))}
write("parcels.json", parcels)
print(json.dumps(parcels)[:1500])
