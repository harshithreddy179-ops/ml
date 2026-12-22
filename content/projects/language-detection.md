## The problem

Name the language of a sentence, without a dictionary, from its letters alone. Twelve languages, among them two pairs that are hard to tell apart: Hindi and Marathi share a script, and Spanish and Portuguese share most of their words.

## What you need

[Naive Bayes](#/learn/naive-bayes) or [vectors and cosine similarity](#/learn/vectors), and dictionaries in Python.

## The data

879 sentences in [languages.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/languages.csv), from the Universal Declaration of Human Rights, which the United Nations publishes in hundreds of languages. So every language says the same things, and a model cannot cheat by learning the topic.

## What you will have at the end

A function that names the language of any text you type, a 12 by 12 confusion matrix, and a feeling for how short a text can be before it fails.

## Step by step

1. Look at one sentence per language. Which can you recognise by the script alone?
2. Count the **n-grams**: all runs of three characters, spaces included. “the” gives ` th`, `the` and `he `.
3. Build a profile of each language from the training sentences.
4. Score a new sentence against each profile, and take the best.
5. Compute the confusion matrix. Which pairs are confused?
6. Cut the test sentences to 5, 10, 20 and 40 characters. Plot the accuracy against the length.

## The mathematics

Treat a profile as a [vector](#/learn/vectors) with one component per n-gram, and compare with the cosine:

$$
\cos(a,b)=\frac{\sum_g a_g\,b_g}{\lVert a\rVert\,\lVert b\rVert}
$$

Or treat it as naive Bayes over n-grams. Overlapping n-grams are certainly not independent, and it works all the same.

## Starter code

```starter
def ngrams(text, n=3):
    """All runs of n characters of the lower-case text, with one space added at each end."""
    # your code
    return []

class LanguageGuesser:
    def fit(self, texts, languages):
        # your code: one profile per language
        return self

    def predict(self, text):
        """Return the name of the most likely language."""
        # your code
        return "English"
```

```tests
import pandas as pd
from sklearn.model_selection import train_test_split
assert ngrams("Hi") == [" hi", "hi "], ngrams("Hi")
df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/languages.csv")
A, B, a, b = train_test_split(df["text"], df["language"], stratify=df["language"], test_size=0.3, random_state=0)
g = LanguageGuesser().fit(list(A), list(a))
full = sum(g.predict(t) == l for t, l in zip(B, b)) / len(B)
short = sum(g.predict(t[:15]) == l for t, l in zip(B, b)) / len(B)
assert full > 0.95, f"whole sentences: {full:.1%}"
assert short > 0.7, f"15 characters: {short:.1%}"
g.predict("")
print(f"All tests passed. Whole sentences {full:.1%}, 15 characters {short:.1%}")
```

## Hints

::: hint How do I cut a text into n-grams?
`[t[i:i + n] for i in range(len(t) - n + 1)]`, where `t` is the text with a space at each end.
:::
::: hint Which score should I use?
Add up the logarithm of the smoothed probability of every n-gram, as in the spam filter, but for twelve classes instead of two.
:::
::: hint Hindi and Marathi are mixed up
Look at the shortest common words: “है” ends many Hindi sentences and “आहे” many Marathi ones. N-grams of one to three characters together catch both.
:::
::: solution One solution, once you have tried
```python One solution
from collections import Counter
from math import log

import pandas as pd

def ngrams(text, n=3):
    t = f" {text.lower()} "
    return [t[i:i + n] for i in range(len(t) - n + 1)]

def pieces(text):
    return ngrams(text, 1) + ngrams(text, 2) + ngrams(text, 3)

class LanguageGuesser:
    def fit(self, texts, languages):
        self.counts = {}
        for text, language in zip(texts, languages):
            self.counts.setdefault(language, Counter()).update(pieces(text))
        size = len(set().union(*self.counts.values()))
        self.total = {l: sum(c.values()) + size for l, c in self.counts.items()}
        return self

    def score(self, text, language):
        return sum(log((self.counts[language][g] + 1) / self.total[language]) for g in pieces(text))

    def predict(self, text):
        return max(self.counts, key=lambda l: self.score(text, l))

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/languages.csv")
g = LanguageGuesser().fit(df["text"], df["language"])
for text in ["Where is the station?", "¿Dónde está la estación?", "Onde fica a estação?", "स्टेशन कहाँ है?", "स्टेशन कुठे आहे?"]:
    print(g.predict(text))
```

```output
English
Spanish
Portuguese
Hindi
Marathi
```
:::

## Common mistakes

- Removing accents. In Portuguese, “ã” is one of the best clues you have.
- Testing on text of the same kind only. This declaration is formal. Try song lyrics and chat messages.
- Expecting an answer for Finnish. The model knows twelve names and will always choose one of them.

## Take it further

- Let it answer “I do not know”. When the best and second-best score are close, or the text is all unknown n-grams, say so.
- Hindi written in Latin letters: does it land anywhere sensible? Why not?
