"""Writes assets/data/mistakes.json for the "Read the mistakes" laboratory.

A small sentiment model is trained on 3,500 film review sentences and judged on 500 others.
The file keeps those 500, what the model said, and for each wrong answer the words that pushed it there.

    python3 training/build_mistakes.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent.parent / "assets/data"
train, test = train_test_split(pd.read_csv(DATA / "reviews.csv"), test_size=500, stratify=pd.read_csv(DATA / "reviews.csv").positive, random_state=1)
words = TfidfVectorizer(token_pattern=r"[a-z']+", min_df=2, sublinear_tf=True)
model = LogisticRegression(max_iter=2000).fit(words.fit_transform(train.text), train.positive)
seen = words.transform(test.text)
chance = model.predict_proba(seen)[:, 1].round(2)
names = words.get_feature_names_out()

items = []
for i, (truth, text) in enumerate(zip(test.positive, test.text)):
    item = {"t": text, "y": int(truth), "p": float(chance[i])}
    if (chance[i] > 0.5) != truth:
        row = seen[i].tocoo()
        push = sorted(((names[j], v * model.coef_[0, j]) for j, v in zip(row.col, row.data)), key=lambda pair: -abs(pair[1]))
        item["why"] = [[word, round(float(value), 2)] for word, value in push[:6] if abs(value) >= 0.05]
    items.append(item)
wrong = sum("why" in item for item in items)
(DATA / "mistakes.json").write_text(json.dumps({"trained": len(train), "items": items}, separators=(",", ":")))
print(len(items), "sentences,", wrong, "wrong,", (DATA / "mistakes.json").stat().st_size // 1024, "KB")
