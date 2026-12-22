"""Trains the handwriting model used on the home page and writes the files the browser loads.

    python3 training/train_digits.py

Data: "Optical Recognition of Handwritten Digits", E. Alpaydin and C. Kaynak, UCI Machine Learning
Repository, CC BY 4.0. scikit-learn ships 1,797 of its images, 8 by 8 pixels each, written by 13 people.

Model: softmax regression. 64 inputs, 10 outputs, 650 numbers in total. It is deliberately the
simplest model that works, so that every prediction can be traced back to single pixels.
"""
import json
import pathlib

import numpy as np
from scipy.ndimage import affine_transform
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"
DIGITS = "0123456789abcdefg"                      # one character per pixel, 0 to 16


def bend(image, rng):
    """One slightly rotated, slanted, stretched, shifted, thinner or bolder version of a digit."""
    big = np.kron(image.reshape(8, 8), np.ones((4, 4)))
    turn, slant = rng.uniform(-0.16, 0.16), rng.uniform(-0.4, 0.4)
    wide, tall = rng.uniform(0.88, 1.12, 2)
    move = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ np.array([[1 / tall, 0], [slant, 1 / wide]])
    centre = np.array([15.5, 15.5])
    bent = affine_transform(big, move, offset=centre - move @ centre + rng.uniform(-1.5, 1.5, 2), order=1)
    return np.clip(bent.reshape(8, 4, 8, 4).mean((1, 3)), 0, 1).ravel() ** np.exp(rng.uniform(-0.3, 0.3))


def pack(images):
    return ["".join(DIGITS[int(v)] for v in row) for row in images]


images, labels = load_digits(return_X_y=True)
train_x, test_x, train_y, test_y = train_test_split(images, labels, test_size=450, random_state=0, stratify=labels)

# Visitors draw with a mouse or a finger, not like the 13 original writers. So the model also practises
# on eight bent copies of every training digit. The test digits are left exactly as they were written.
COPIES = 8
rng = np.random.default_rng(0)
practice_x = np.vstack([train_x / 16] + [[bend(x, rng) for x in train_x / 16] for _ in range(COPIES)])
practice_y = np.tile(train_y, COPIES + 1)
model = LogisticRegression(max_iter=1000).fit(practice_x, practice_y)
weights, bias = model.coef_.round(3), model.intercept_.round(3)

# Score the rounded weights, because those are what the browser runs.
scores = test_x / 16 @ weights.T + bias
guess = scores.argmax(axis=1)
accuracy = float((guess == test_y).mean())
train_accuracy = float(((train_x / 16 @ weights.T + bias).argmax(axis=1) == train_y).mean())
print(f"train accuracy {train_accuracy:.4f}, test accuracy {accuracy:.4f} ({int((guess != test_y).sum())} wrong of {len(test_y)})")
print(confusion_matrix(test_y, guess))

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "digits.json").write_text(json.dumps({
    "source": "UCI Optical Recognition of Handwritten Digits, CC BY 4.0",
    "trained_on": len(train_y), "train_accuracy": round(train_accuracy, 4), "test_accuracy": round(accuracy, 4),
    "weights": weights.tolist(), "bias": bias.tolist(),
    "test": pack(test_x), "labels": "".join(map(str, test_y)),
}, separators=(",", ":")))

# The home page field: 3s and 8s placed by two measurements anyone can check by eye.
rng = np.random.default_rng(3)
threes, eights = (rng.choice(np.flatnonzero(labels == d), 90, replace=False) for d in (3, 8))
order = np.stack([threes, eights], axis=1).ravel()   # alternate, so any prefix stays balanced
(OUT / "field.json").write_text(json.dumps({"images": pack(images[order]), "labels": "".join(map(str, labels[order]))}, separators=(",", ":")))
print({p.name: p.stat().st_size for p in OUT.iterdir()})
print("mean ink per image", (images / 16).sum(1).mean().round(1), "mean row profile", (images / 16).reshape(-1, 8, 8).sum(2).mean(0).round(1), "cols", (images / 16).reshape(-1, 8, 8).sum(1).mean(0).round(1))
