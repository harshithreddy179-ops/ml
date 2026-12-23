## The problem

You remember that some lesson on this site explained how to throw away useless columns. Its title is “Which columns earn their place?”. No search for equal words will ever find it, because not one important word is the same.

You build a search engine for this site: its first 102 lessons, cut into 2,084 pieces. It should find the right lesson when you use other words, and even when you type “desicion tree”.

## What you need

[Search by words and by meaning](#/learn/semantic-search) for BM25 and arrows. [The top of the list](#/learn/ranking) helps with judging a ranking. About four hours. The model that turns texts into arrows is a download of about 220 MB at the first run. No graphics card is needed.

## The data

[lessons.json](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/lessons.json) has two parts.

- **The first 102 lessons of this site** as plain text, copied in December 2026: title, summary, and the paragraphs that explain the idea, why it matters, and the common mistakes.
- **104 questions** in the words of a beginner, each with the lessons that answer it. Eight of them contain typing errors on purpose. Half of the questions are sealed.

## What you will have at the end

An engine that answers in less than a tenth of a second, and a table that shows what each idea was worth:

```text Four versions of the same engine
                         to try out            sealed
52 questions each     MRR first top 3    MRR first top 3
by words             0.70    30    42   0.71    30    43
by meaning           0.78    35    43   0.76    34    44
both                 0.77    34    46   0.82    38    47
both, with repair    0.79    35    47   0.84    39    48
```

“First” counts the questions whose answer stands in first place, “top 3” those with an answer among the first three.

## Step by step

1. **Write `grade` first.** Without it you would try three questions, like the result, and stop. MRR is explained below.
2. **Search by words.** BM25 over whole lessons. This is your number to beat.
3. **Search by meaning.** Every piece has an arrow. Take the best three pieces of each lesson and use their mean. With only the best one, a single lucky sentence is enough to win.
4. **Join both lists.** Give points for places, not for scores. The two kinds of scores cannot be compared.
5. **Repair typing errors.** For each word that no lesson contains, find the known word with the smallest number of errors. Show the person what you searched for instead.
6. **Show why.** A title alone does not convince. Show the piece that fits best.
7. **Read the failures.** Which questions are not among the first three? Can you explain each one?

::: check The file `library.npz` is made at the first start, which takes a minute or two. Later starts take a tenth of a second. What happens if a lesson changes in the meantime?
Without care, the engine would use old arrows for new texts, and nobody would notice. So a fingerprint of all texts is saved together with the arrows. If a single letter changes, the fingerprint changes, and the arrows are made again. Old copies that nobody notices are one of the most common faults in real systems.
:::

## The mathematics

**How good is a ranking?** For each question, look at the place of the first right answer. First place counts 1, second place 1/2, tenth place 1/10. The mean is called *mean reciprocal rank*:

$$
\text{MRR} = \frac{1}{Q} \sum_{q=1}^{Q} \frac{1}{\text{place}_q}
$$

::: symbols
$Q$ | Q | the number of questions, here 52
$\text{place}_q$ | place of q | where the first right lesson stands in the list for question $q$
$\text{MRR}$ | M R R | between 0 and 1. A value of 0.5 is what you get if the answer always stands in second place
:::

**How many typing errors lie between two words?** Compare them letter by letter, and always keep the cheapest way:

$$
d_{i,j} = \min\big(\, d_{i-1,\,j} + 1,\;\; d_{i,\,j-1} + 1,\;\; d_{i-1,\,j-1} + [a_i \ne b_j] \,\big)
$$

::: symbols
$d_{i,j}$ | d i j | the errors between the first $i$ letters of one word and the first $j$ letters of the other
$[a_i \ne b_j]$ | one if different | 1 if the two letters are different, otherwise 0
$+1$ | plus one | a letter is missing, or there is one too many
:::

The answer stands in the last corner of the table. One more rule makes it practical: two neighbouring letters in the wrong order, as in “form” and “from”, count as one error.

## Starter code

Reading the lessons, making the arrows and saving them are finished.

```starter
import hashlib
import json
import re
import textwrap
import time
from collections import Counter
from math import log
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sentence_transformers import SentenceTransformer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/lessons.json"
BOX = json.load(urlopen(URL))
LESSONS = BOX["lessons"]
MODEL = SentenceTransformer("sentence-transformers/gtr-t5-base")

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def distance(a, b):
    """The smallest number of typing errors between two words: a letter is missing, too many
    or wrong, or two neighbours have changed places."""
    # your code
    return 0 if a == b else 9

class Library:
    def __init__(self, lessons, file="library.npz"):
        self.lessons = lessons
        self.pieces = [(i, text) for i, l in enumerate(lessons)
                       for text in [f"{l['title']}. {l['summary']}"] + l["text"]]
        self.owner = np.array([i for i, _ in self.pieces])
        texts = [text for _, text in self.pieces]
        self.arrows = self.load_or_make(texts, Path(file))
        # for each word: in which lessons does it stand, and how often?
        self.places = {}
        self.length = np.zeros(len(lessons))
        for i, text in self.pieces:
            for word in words(text):
                self.length[i] += 1
                self.places.setdefault(word, Counter())[i] += 1

    def load_or_make(self, texts, file):
        """The arrows are saved. If a text has changed, its fingerprint changes, too."""
        mark = hashlib.sha256("\n".join(texts).encode()).hexdigest()
        if file.exists():
            box = np.load(file)
            if str(box["mark"]) == mark:
                return box["arrows"]
        arrows = MODEL.encode(texts, batch_size=64, normalize_embeddings=True)
        np.savez(file, arrows=arrows, mark=mark)
        return arrows

    def repair(self, question):
        """Replaces each word that no lesson contains by the known word that looks most like it."""
        # your code: self.places knows all words
        return question

    def by_words(self, question):
        """BM25 with whole lessons: a score for each lesson."""
        # your code
        return np.zeros(len(self.lessons))

    def by_meaning(self, question):
        """For each lesson, how near are its best pieces to the question?"""
        # your code: self.arrows has one arrow for each piece, and self.owner names its lesson
        return np.zeros(len(self.lessons))

    def order(self, question, use=("words", "meaning"), repair=True):
        """The numbers of all lessons, the best one first."""
        # your code: put both lists together by their places
        return np.arange(len(self.lessons))

    def search(self, question, n=3):
        """The n best lessons as pairs (lesson, the piece of it that fits best)."""
        # your code
        return []

def grade(library, part, **ways):
    """Mean reciprocal rank, number of first places, number of answers among the first three."""
    # your code
    return 0.0, 0, 0

library = Library(LESSONS)
```

```tests
again = Library(LESSONS)
assert np.array_equal(library.arrows, again.arrows), "the second time, the file must be used"

for a, b, errors in [("cat", "cat", 0), ("cat", "cart", 1), ("cat", "bat", 1), ("form", "from", 1),
                     ("", "abc", 3), ("desicion", "decision", 2)]:
    assert distance(a, b) == distance(b, a) == errors, f"{a}, {b}: {distance(a, b)}, not {errors}"
assert library.repair("gradeint desent") == "gradient descent", library.repair("gradeint desent")
assert library.repair("what is a tensor") == "what is a tensor", "known words stay as they are"
assert library.repair("polite French") == "polite french", "two errors in a short word are too many"

score = library.by_words("tokens")
assert score.argmax() == [l["id"] for l in LESSONS].index("tokenization"), "check your BM25"
assert library.by_words("the").max() < library.by_words("tokens").max() / 5, "“the” says nothing"
assert library.by_words("zzz").max() == 0, "an unknown word gives no points"

class Fake:  # a small library in which we know every place
    lessons = [{"id": x} for x in "abcd"]
    def order(self, question, **ways):
        return [2, 0, 1, 3]
real, BOX["questions"] = BOX["questions"], [{"text": "?", "part": "try", "right": [r]} for r in "cad"]
result = grade(Fake(), "try")
BOX["questions"] = real
assert abs(result[0] - (1 + 1 / 2 + 1 / 4) / 3) < 1e-9 and tuple(result[1:]) == (1, 2), result

mrr, first, three = grade(library, "try")
print(f"try: MRR {mrr:.2f}, {first} first places, {three} of 52 among the first three")
assert mrr >= 0.74 and three >= 43, "look at the questions that fail"
assert mrr > grade(library, "try", use=["words"], repair=False)[0], "both lists must beat one"

assert library.search("") == [] == library.search("?!"), "an empty question has no answer"
hits = library.search("which wrong step made the loss go up", n=5)
assert len(hits) == 5 == len({lesson["id"] for lesson, _ in hits}), "five different lessons"
assert all(piece in lesson["text"] for lesson, piece in hits), "copy the piece from the lesson"
print("All tests passed")
```

## Hints

::: hint How do I get from pieces to lessons?
`self.owner` has the number of the lesson for each piece. With `near[self.owner == i]` you get the similarities of all pieces of lesson `i`. Sort them and take the mean of the last three.
:::
::: hint How do I join two rankings?
Turn each score into places: 1 for the best lesson, 2 for the next one. Then every lesson gets $1/(60 + \text{place})$ from each list. The sum decides.
:::
::: hint A question without any known word gets a strange list.
Then all BM25 scores are 0, and the order is only the order of the lessons. A list without a single hit must not vote at all.
:::
::: hint How do I calculate the errors without a large table?
You only need the row before (and the one before that, for swapped letters). Begin with `list(range(len(b) + 1))`: from an empty word to the first $j$ letters it takes $j$ errors.
:::
::: hint When should a word be left alone?
Allow one error in short words and two in words with eight letters or more. With two errors in short words, “polite” becomes “polish”, and “French” becomes “fresh”.
:::
::: solution One solution, once you have tried
```python One solution
import hashlib
import json
import re
import textwrap
import time
from collections import Counter
from math import log
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sentence_transformers import SentenceTransformer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/lessons.json"
BOX = json.load(urlopen(URL))
LESSONS = BOX["lessons"]
MODEL = SentenceTransformer("sentence-transformers/gtr-t5-base")

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def distance(a, b):
    """The smallest number of typing errors between two words: a letter is missing, too many
    or wrong, or two neighbours have changed places."""
    older, old = None, list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(old[j] + 1, new[j - 1] + 1, old[j - 1] + (x != y)))
            if i > 1 and j > 1 and x == b[j - 2] and y == a[i - 2]:
                new[j] = min(new[j], older[j - 2] + 1)
        older, old = old, new
    return old[-1]

class Library:
    def __init__(self, lessons, file="library.npz"):
        self.lessons = lessons
        self.pieces = [(i, text) for i, l in enumerate(lessons)
                       for text in [f"{l['title']}. {l['summary']}"] + l["text"]]
        self.owner = np.array([i for i, _ in self.pieces])
        texts = [text for _, text in self.pieces]
        self.arrows = self.load_or_make(texts, Path(file))
        # for each word: in which lessons does it stand, and how often?
        self.places = {}
        self.length = np.zeros(len(lessons))
        for i, text in self.pieces:
            for word in words(text):
                self.length[i] += 1
                self.places.setdefault(word, Counter())[i] += 1

    def load_or_make(self, texts, file):
        """The arrows are saved. If a text has changed, its fingerprint changes, too."""
        mark = hashlib.sha256("\n".join(texts).encode()).hexdigest()
        if file.exists():
            box = np.load(file)
            if str(box["mark"]) == mark:
                return box["arrows"]
        arrows = MODEL.encode(texts, batch_size=64, normalize_embeddings=True)
        np.savez(file, arrows=arrows, mark=mark)
        return arrows

    def repair(self, question):
        """Replaces each word that no lesson contains by the known word with the fewest errors."""
        result = []
        for word in words(question):
            if word not in self.places and len(word) > 3:
                near = [(distance(word, other), -sum(self.places[other].values()), other)
                        for other in self.places if abs(len(word) - len(other)) <= 2]
                errors, _, other = min(near, default=(99, 0, word))  # equally near: the more common word
                if errors <= (1 if len(word) < 8 else 2):
                    word = other
            result.append(word)
        return " ".join(result)

    def by_words(self, question, k=1.5, b=0.75):
        """BM25 with whole lessons: a score for each lesson."""
        score, n = np.zeros(len(self.lessons)), len(self.lessons)
        for word in set(words(question)):
            found = self.places.get(word, {})
            rare = log(1 + (n - len(found) + 0.5) / (len(found) + 0.5))
            for i, often in found.items():
                score[i] += rare * often * (k + 1) / (
                    often + k * (1 - b + b * self.length[i] / self.length.mean()))
        return score

    def by_meaning(self, question, m=3):
        """The mean of the best three pieces of each lesson."""
        near = self.arrows @ MODEL.encode(question, normalize_embeddings=True)
        return np.array([np.sort(near[self.owner == i])[-m:].mean()
                         for i in range(len(self.lessons))])

    def order(self, question, use=("words", "meaning"), repair=True):
        """The numbers of all lessons, the best one first."""
        question = self.repair(question) if repair else question
        points = np.zeros(len(self.lessons))
        for way in use:
            score = self.by_words(question) if way == "words" else self.by_meaning(question)
            if score.max() > 0:  # a list without a single hit has nothing to say
                place = np.empty(len(score))
                place[np.argsort(-score, kind="stable")] = np.arange(1, len(score) + 1)
                points += 1 / (60 + place)
        return np.argsort(-points, kind="stable")

    def search(self, question, n=3):
        """The best lessons, each with the piece that fits best."""
        if not words(question):
            return []
        fixed = self.repair(question)
        near = self.arrows @ MODEL.encode(fixed, normalize_embeddings=True)
        found = []
        for i in self.order(fixed, repair=False)[:n]:
            own = np.flatnonzero(self.owner == i)
            own = own[1:]  # the first piece is the title, which is shown anyway
            found.append((self.lessons[i], self.pieces[own[near[own].argmax()]][1]))
        return found

def grade(library, part, **ways):
    """Mean reciprocal rank, first places, and answers among the first three."""
    ranks = []
    for q in BOX["questions"]:
        if q["part"] == part:
            ids = [library.lessons[i]["id"] for i in library.order(q["text"], **ways)]
            ranks.append(min(ids.index(right) for right in q["right"]) + 1)
    ranks = np.array(ranks)
    return (1 / ranks).mean(), (ranks == 1).sum(), (ranks <= 3).sum()

start = time.time()
library = Library(LESSONS)
print(f"{len(library.pieces)} pieces turned into arrows in {time.time() - start:.0f} seconds")
start = time.time()
library = Library(LESSONS)
print(f"loaded from the file in {time.time() - start:.1f} seconds\n")

print("                         to try out            sealed")
print("52 questions each     MRR first top 3    MRR first top 3")
for name, ways in {"by words": {"use": ["words"], "repair": False},
                   "by meaning": {"use": ["meaning"], "repair": False},
                   "both": {"repair": False}, "both, with repair": {}}.items():
    cells = [f"{m:.2f}{a:6}{b:6}" for m, a, b in
             (grade(library, part, **ways) for part in ("try", "sealed"))]
    print(f"{name:21}{cells[0]}   {cells[1]}")

for question in ["sort out spam", "desicion tree", "my model just learns the answers by heart"]:
    fixed = library.repair(question)
    print(f"\n{question}" + (f"   (searched for: {fixed})" if fixed != question else ""))
    for lesson, piece in library.search(question, n=2):
        print(f"   {lesson['title']}")
        print(textwrap.fill(textwrap.shorten(piece, 120, placeholder=" …"), 60,
                            initial_indent=" " * 6, subsequent_indent=" " * 6))
```

```output
2084 pieces turned into arrows in 65 seconds
loaded from the file in 0.1 seconds

                         to try out            sealed
52 questions each     MRR first top 3    MRR first top 3
by words             0.70    30    42   0.71    30    43
by meaning           0.78    35    43   0.76    34    44
both                 0.77    34    46   0.82    38    47
both, with repair    0.79    35    47   0.84    39    48

sort out spam
   Lists and tuples
      sort a list without losing the original.
   Naive Bayes: adding up evidence
      build a spam filter by counting words,

desicion tree   (searched for: decision tree)
   Decision trees
      How a program can invent its own flowchart: a decision
      tree. It asks one yes-or-no question after another
      until the …
   Gradient boosting and XGBoost
      Choosing the number of trees by the training error. It
      falls for ever. Use early stopping on a validation
      part. If you …

my model just learns the answers by heart
   From a text predictor to an assistant
      Marking the model on the question too. Without a mask
      it also learns to write questions.
   Prompts and answers in a fixed form
      As soon as a program works with the answer of a model,
      “mostly right” is not enough. A program that expects a
      date …
```
:::

**Look at the last question.** “My model just learns the answers by heart” is a perfect question about overfitting, and the engine misses it completely. The lesson speaks of curves, noise and flexible models. The network that makes the arrows sees “model”, “learns” and “answers”, and thinks of chatbots. No setting will repair this. But you can give each lesson a few typical questions as additional pieces. We added three to this lesson, such as “How do I notice that a model memorises instead of learning?”, and it went from place 34 to place 1. Write such questions *before* you look at the test questions, otherwise your measurement is worthless.

**Do both lists together always help?** Not on every question. On the questions for trying out, the arrows alone were a little better than both. On the sealed ones, both together were clearly better. With 52 questions, a difference of 0.02 is luck. Look for the version that is good everywhere.

**Can the engine say “I found nothing”?** Not with a simple limit. The nonsense “asdfgh qwertz” reaches a similarity of 0.60. The weakest of our 104 real questions reaches 0.59.

## Common mistakes

- **Making all arrows again for each question.** The pieces do not change. Only the question needs a new arrow, and that takes a few hundredths of a second.
- **Repairing silently.** If somebody searches for a name, your repair may turn it into another word. Always show what you searched for.
- **Testing with your own words.** You know the lessons, so you choose the words that stand in them. Ask somebody who has never seen this site.
- **Changing the questions when the result is bad.** Remove a question only if it has no answer in the texts, and never because it fails.

## Take it further

- Add typical questions to ten lessons, and measure again. Which of the sealed questions improve?
- Point it at your own notes. You only need a list of dictionaries with `title`, `summary` and `text`.
- Give words in the title more weight. How much helps, and from when on does it hurt?
- With millions of pieces, comparing all arrows takes too long. Read about the [graph of near points](#/algorithms/nearest-neighbour-graph), and try `faiss`.
- Read [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (Cormack and others, 2009). It has two pages, and it is the reason why this small formula is used nearly everywhere.
