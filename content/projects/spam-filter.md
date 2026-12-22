## The problem

Build a filter that catches spam but almost never hides a real message. Missing one advert is a nuisance. Losing a message from your family is a disaster.

## What you need

[Naive Bayes](#/learn/naive-bayes), [precision and recall](#/learn/precision-and-recall) and [thresholds](#/learn/roc-and-thresholds).

## The data

2,135 real text messages in [messages.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/messages.csv), 335 of them spam. They come from the SMS Spam Collection by T. Almeida and J. M. Gómez Hidalgo (UCI, CC BY 4.0). We removed exact copies and messages about sex, and took a random part of the normal ones. The messages are from around 2006 to 2011, mostly from Britain and Singapore.

## What you will have at the end

A classifier of your own making, a threshold chosen so that at most 1 in 200 normal messages is hidden, and a list of the messages it gets wrong.

## Step by step

1. Read twenty messages of each kind. Which signs do you notice, besides words?
2. Split off a test set, keeping the share of spam.
3. Write `tokens(text)`: lower case, words, and useful extras. For example, turn every long number into the token `<number>`.
4. Count words per class on the training part, with smoothing. Score a message as the sum of its evidence.
5. Choose the threshold on a validation part, so that at most 0.5% of the normal messages are flagged.
6. Test once. Report precision and recall, and read every error.

## The mathematics

The score is the logarithm of the odds:

$$
s(m)=\ln\frac{P(\text{spam})}{P(\text{fine})}+\sum_{w\in m}\ln\frac{P(w\mid\text{spam})}{P(w\mid\text{fine})}
$$

A threshold of 0 treats both errors as equally bad. If hiding a real message is 200 times as bad, the threshold for a well-calibrated score would be $\ln200\approx5.3$. Naive Bayes is overconfident, so measure instead of trusting the formula.

## Starter code

```starter
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/messages.csv"

def tokens(text):
    """Turn a message into a list of tokens. Long numbers become '<number>'."""
    # your code
    return text.split()

class Filter:
    def fit(self, texts, is_spam):
        # your code: count the tokens of each class
        return self

    def score(self, text):
        """Return the evidence for spam. Higher means more suspicious."""
        # your code
        return 0.0
```

```tests
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
assert "<number>" in tokens("Call 09061701461 NOW") and "now" in tokens("Call 09061701461 NOW")
df = pd.read_csv(URL)
A, B, a, b = train_test_split(df["text"], df["kind"] == "spam", stratify=df["kind"], test_size=0.3, random_state=0)
f = Filter().fit(list(A), list(a))
s = np.array([f.score(t) for t in B])
assert np.isfinite(s).all(), "smooth the counts: some scores are infinite"
assert np.isfinite(f.score("zzzz qqqq")), "unknown words must not break it"
auc = roc_auc_score(b, s)
assert auc > 0.96, f"AUC {auc:.3f}, aim for more than 0.96"
cut = np.quantile(s[~b.to_numpy()], 0.995)
print(f"All tests passed. AUC {auc:.3f}. Hiding 1 in 200 real messages, it catches {np.mean(s[b.to_numpy()] > cut):.0%} of the spam")
```

## Hints

::: hint How do I split into words?
`re.findall(r"[a-z']+|\d+|[£$!]", text.lower())` keeps words, numbers and a few signs. Replace each token of five or more digits by `<number>`.
:::
::: hint Some scores are infinite
A word was never seen in one class. Add 1 to every count, and add the size of the vocabulary to the total.
:::
::: hint What about words I have never seen?
Skip them. They were seen in neither class, so they carry no evidence.
:::
::: solution One solution, once you have tried
```python One solution
import re
from collections import Counter
from math import log

import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/messages.csv"

def tokens(text):
    found = re.findall(r"[a-z']+|\d+|[£$!]", text.lower())
    return ["<number>" if t.isdigit() and len(t) >= 5 else t for t in found]

class Filter:
    def fit(self, texts, is_spam):
        self.counts = {True: Counter(), False: Counter()}
        for text, spam in zip(texts, is_spam):
            self.counts[bool(spam)].update(tokens(text))
        self.words = set(self.counts[True]) | set(self.counts[False])
        self.total = {k: sum(c.values()) + len(self.words) for k, c in self.counts.items()}
        share = sum(map(bool, is_spam)) / len(is_spam)
        self.start = log(share / (1 - share))
        return self

    def evidence(self, word):
        return log((self.counts[True][word] + 1) / self.total[True]) - log((self.counts[False][word] + 1) / self.total[False])

    def score(self, text):
        return self.start + sum(self.evidence(w) for w in tokens(text) if w in self.words)

df = pd.read_csv(URL)
f = Filter().fit(df["text"], df["kind"] == "spam")
print(sorted(f.words, key=f.evidence)[-6:][::-1])
print(round(f.score("Call 09061701461 now to claim your prize"), 1), round(f.score("are you home for lunch"), 1))
```

```output
['<number>', '150', 'nokia', 'uk', 'co', 'tone']
14.5 -7.7
```
:::

## Common mistakes

- Reporting accuracy. “Never spam” already scores 84% here.
- Testing on copies. The original collection holds many exact copies. If one is in training and its twin in the test, the score is a memory test.
- Assuming that it works today. These messages are more than ten years old. Spam has learned since then.

## Take it further

- Use pairs of words (“call now”) as tokens. Does it help?
- Compare with logistic regression on `TfidfVectorizer`.
- Attack your own filter: change a spam message as little as possible until it passes.
