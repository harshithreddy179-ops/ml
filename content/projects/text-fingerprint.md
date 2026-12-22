## The problem

People have habits. One writer says “upon” where another says “on”. Given sample passages by two writers and one unsigned passage, decide who probably wrote it, using nothing but word counts.

This is a real field called stylometry. It has been used to study who wrote the disputed *Federalist Papers*.

## What you need

Dictionaries, `Counter`, and the lesson on [vectors](#/learn/vectors) for the comparison.

## The data

Two short invented samples and two mystery texts, all in the starter code. They are toys, so that you can check everything by hand. For real books, visit [Project Gutenberg](https://www.gutenberg.org/).

## What you will have at the end

A function that turns any text into a vector, and one that names the closest writer.

## Step by step

1. `words(text)`: lower case, no punctuation, split.
2. `profile(text)`: for each word in a fixed list of small common words, its share of the text.
3. `cosine(p, q)` for two profiles.
4. `closest(mystery, samples)`: the name with the highest similarity.
5. Look at *which* words made the difference.

## The mathematics

A text becomes a vector with one component for each common word:

$$
p_w = \frac{\text{count of } w}{\text{number of words}}
$$

Why shares and not counts? Because otherwise a long text would differ from a short one by the same author. Why *common* words? “The”, “of” and “which” are used without thinking and do not depend on the subject.

## Starter code

```starter
COMMON = ["the", "of", "and", "to", "in", "it", "that", "which", "upon", "on", "but", "so", "very", "is"]

SAMPLES = {
    "Asha": """It is upon the edge of the river that the house stands, and it is upon the house that
    the light of evening falls, in a manner which is proper to the season and to the place.""",
    "Ravi": """The house is on the river. It is small, but it is warm, so we like it. We sat on the
    step, and it was very quiet, but very good. So we stayed on.""",
}

def words(text):
    ...

def profile(text):
    """A list of shares, one for each word in COMMON."""
    ...

def cosine(p, q):
    ...

def closest(mystery, samples):
    ...
```

```tests
assert words("It is, very; GOOD.") == ["it", "is", "very", "good"]
p = profile("the cat and the dog")
assert len(p) == len(COMMON) and abs(p[0] - 0.4) < 1e-9
assert abs(cosine([1, 2], [2, 4]) - 1) < 1e-9
assert cosine([0, 0], [1, 1]) == 0, "a text with none of these words is similar to nothing"
assert closest("It is late, but it is fine, so we sat on the wall, very happy.", SAMPLES) == "Ravi"
assert closest("The weight of the matter rests upon the manner in which it is told to the court.", SAMPLES) == "Asha"
print("All tests passed")
```

## Hints

::: hint How do I remove punctuation?
`text.translate(str.maketrans("", "", string.punctuation))`, or keep only the parts that match `re.findall(r"[a-z']+", text.lower())`.
:::
::: hint What if a profile is all zeros?
Its length is 0, and dividing by it fails. Decide what the similarity should be, and return that first.
:::
::: hint How do I pick the best name?
`max(samples, key=lambda name: ...)` with the similarity as the key.
:::
::: solution One solution, once you have tried
```python One solution
import math
import re
from collections import Counter

COMMON = ["the", "of", "and", "to", "in", "it", "that", "which", "upon", "on", "but", "so", "very", "is"]

SAMPLES = {
    "Asha": """It is upon the edge of the river that the house stands, and it is upon the house that
    the light of evening falls, in a manner which is proper to the season and to the place.""",
    "Ravi": """The house is on the river. It is small, but it is warm, so we like it. We sat on the
    step, and it was very quiet, but very good. So we stayed on.""",
}

def words(text):
    return re.findall(r"[a-z']+", text.lower())

def profile(text):
    all_words = words(text)
    counts = Counter(all_words)
    return [counts[w] / max(1, len(all_words)) for w in COMMON]

def cosine(p, q):
    size = math.hypot(*p) * math.hypot(*q)
    return sum(a * b for a, b in zip(p, q)) / size if size else 0

def closest(mystery, samples):
    return max(samples, key=lambda name: cosine(profile(mystery), profile(samples[name])))

mystery = "It is late, but it is fine, so we sat on the wall, very happy."
for name, text in SAMPLES.items():
    print(name, round(cosine(profile(mystery), profile(text)), 3))
print("closest:", closest(mystery, SAMPLES))
```

```output
Asha 0.514
Ravi 0.964
closest: Ravi
```
:::

## Common mistakes

- Comparing raw counts of texts with different lengths.
- Choosing rare or topical words. Then you detect the subject, not the writer.
- Believing the answer because there is one. The method always names somebody, even if the true author is not on the list.

## Take it further

- Take four novels by two authors. Build profiles from two and test on the other two. How much text do you need?
- Return “unknown” when the best similarity is low, or when the top two are close.
- Try letter pairs instead of words. This is one way to detect the language of a text.
