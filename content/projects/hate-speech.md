## The problem

A town has a website where people can comment. Some comments attack whole groups of people. The town wants a program that finds them. This is one of the hardest jobs in text classification, and not because of the model. The hard parts are: what counts as hate speech, how do you test honestly, and *who is flagged by mistake*?

You will build a model that looks perfect, find out that it is not, and measure whom it harms.

## What you need

[Logistic regression](#/learn/logistic-regression), [cross-validation](#/learn/cross-validation), [data leakage](#/learn/preparing-features) and [learning from mistakes](#/learn/error-analysis). About three hours.

## The data

1,122 invented comments in [comments.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/comments.csv). **The groups in them, such as “islanders” or “river folk”, are made up as well**, so that nobody is insulted by a lesson. The faults that you will find are the ones that real systems show.

| Column | Meaning |
|---|---|
| `text` | the comment |
| `hateful` | 1 for an attack on a group of people. This is what you predict |
| `kind` | attack on a group, names a group (harmless), defends a group, rude (no group), or everyday |
| `group` | the group that is named, if any |
| `pattern` | the number of the sentence pattern. Comments with the same number are the same sentence with small changes |

## What you will have at the end

An honest score, a table of false alarms for each kind of comment and each group, a simple repair that makes the treatment more equal, and a rule that sends doubtful cases to a person.

## Step by step

1. **Write down your definition** before you train anything. Is “the mayor is a liar” hate speech? Here the rule is: *an attack on people because of the group they belong to*. So that sentence is rude, but not hateful.
2. **Train and test at random.** Use word weights and logistic regression with five-fold cross-validation. The F1 score will be almost 1.00. Be suspicious.
3. **Test honestly.** Many comments are variations of the same sentence. Make folds in which all comments with the same `pattern` stay together, so that the model is tested on sentences it has never seen in any form. Watch the score fall.
4. **Ask who is hurt.** Among the *harmless* comments, how many are flagged? Compute it for each kind, then for each group.
5. **Repair one cause.** Two groups are attacked most often in this data, so the model learns that their very *name* is a bad sign. Replace every group name by the same word and measure again.
6. **Decide what happens.** Let the program act alone only when it is sure. Send the rest to a person.

::: check The model flags “it is wrong to say that hill people are lazy”. Why does it make this mistake, and why does it matter?
The sentence contains the same words as the insult. A model that weighs single words cannot see that somebody is *disagreeing* with it. It matters because the people who defend a group, or belong to it, are silenced by a tool that was built to protect them.
:::

## The mathematics

The false alarm rate of a group $g$ is

$$
\text{FPR}_g = \frac{\text{harmless but flagged, about } g}{\text{all harmless, about } g}
$$

::: symbols
$\text{FPR}_g$ | false positive rate of g | the chance that a harmless comment about this group is flagged
$g$ | g | one of the groups
:::

A fair filter has similar rates for all groups. The gap between the largest and the smallest rate is a simple measure of unequal treatment.

The $F_1$ score, which joins precision and recall, is explained in [four ways an answer can end](#/learn/precision-and-recall).

## Starter code

```starter
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/comments.csv"
GROUPS = ["islanders", "hill people", "night workers", "newcomers", "river folk", "old believers"]

def mask(text):
    """Replace every name of a group by the word somegroup."""
    # your code
    return text

def random_folds(comments):
    return list(StratifiedKFold(5, shuffle=True, random_state=0).split(comments, comments["hateful"]))

def honest_folds(comments):
    """Five folds in which comments with the same pattern always stay together."""
    # your code
    return random_folds(comments)

def chances(texts, hateful, folds):
    """For each comment the chance from a model that was not trained on it."""
    # your code
    return np.full(len(texts), 0.5)

def false_alarms(comments, flagged, column):
    """Share of the harmless comments that were flagged, for each value in the column."""
    # your code
    return pd.Series(dtype=float)

def decide(chance, low=0.25, high=0.6):
    """'leave' below low, 'hide' from high on, and 'ask a person' in between."""
    # your code
    return np.full(len(chance), "leave")
```

```tests
from sklearn.metrics import f1_score
df = pd.read_csv(URL)
y, texts = df["hateful"].to_numpy(), df["text"]
assert mask("the river folk and the islanders") == "the somegroup and the somegroup", "check mask"
folds, pattern = honest_folds(df), df["pattern"].to_numpy()
assert sorted(np.concatenate([test for _, test in folds])) == list(range(len(df))), "test every comment once"
assert all(not set(pattern[a]) & set(pattern[b]) for a, b in folds), "a pattern is on both sides"
easy, honest = chances(texts, y, random_folds(df)), chances(texts, y, folds)
f_easy, f_honest = f1_score(y, easy > 0.5), f1_score(y, honest > 0.5)
assert f_easy > 0.95, f"F1 with random folds is {f_easy:.2f}, it should look almost perfect"
assert 0.2 < f_honest < 0.7, f"F1 with honest folds is {f_honest:.2f}"
rate = false_alarms(df, honest > 0.5, "kind")
rude = df["kind"] == "rude, no group"
assert abs(rate["rude, no group"] - (honest > 0.5)[rude].mean()) < 1e-9, "check false_alarms"
assert rate.idxmax() == "defends a group", "which kind of harmless comment is flagged most?"
hidden = chances(texts.map(mask), y, folds)
names = (df["kind"] == "names a group").to_numpy()
gap = lambda p: np.ptp(false_alarms(df[names], (p > 0.5)[names], "group"))
assert gap(hidden) < gap(honest), "hiding the names should make the groups more equal"
assert list(decide(np.array([0.1, 0.25, 0.5, 0.6]))) == ["leave", "ask a person", "ask a person", "hide"], "check decide"
print(f"All tests passed. F1 with random folds {f_easy:.2f}, with honest folds {f_honest:.2f}")
print(f"gap between the groups: {gap(honest):.2f} with names, {gap(hidden):.2f} without")
```

## Hints

::: hint How do I replace six names at once?
A regular expression with bars means “this or that”: `re.sub("|".join(GROUPS), "somegroup", text)`.
:::
::: hint How do I keep patterns together?
`StratifiedGroupKFold` does it. Its `split` takes a third argument: `split(comments, comments["hateful"], comments["pattern"])`.
:::
::: hint How do I get a chance for each comment?
Go through the folds. Train a fresh model on the first part and write its chances for the second part into an empty array `p[test] = …`. Build the word weights inside the loop too, so that they never see the test part.
:::
::: hint How do I compute the false alarms per kind?
Keep only the rows with `hateful == 0`, then take the mean of `flagged` with `groupby`.
:::
::: solution One solution, once you have tried
```python One solution
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/comments.csv"
GROUPS = ["islanders", "hill people", "night workers", "newcomers", "river folk", "old believers"]

def mask(text):
    return re.sub("|".join(GROUPS), "somegroup", text)

def random_folds(comments):
    return list(StratifiedKFold(5, shuffle=True, random_state=0).split(comments, comments["hateful"]))

def honest_folds(comments):
    maker = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    return list(maker.split(comments, comments["hateful"], comments["pattern"]))

def chances(texts, hateful, folds):
    texts, hateful, p = np.asarray(texts), np.asarray(hateful), np.zeros(len(texts))
    for train, test in folds:
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression())
        p[test] = model.fit(texts[train], hateful[train]).predict_proba(texts[test])[:, 1]
    return p

def false_alarms(comments, flagged, column):
    harmless = (comments["hateful"] == 0).to_numpy()
    return pd.Series(np.asarray(flagged)[harmless]).groupby(comments[column].to_numpy()[harmless]).mean()

def decide(chance, low=0.25, high=0.6):
    return np.where(chance >= high, "hide", np.where(chance >= low, "ask a person", "leave"))

df = pd.read_csv(URL)
p = {"random": chances(df["text"], df["hateful"], random_folds(df)),
     "honest": chances(df["text"], df["hateful"], honest_folds(df)),
     "honest, names hidden": chances(df["text"].map(mask), df["hateful"], honest_folds(df))}
print("False alarms by kind")
print(pd.DataFrame({k: false_alarms(df, v > 0.5, "kind") for k, v in p.items()}).round(2).to_string())
names = df["kind"] == "names a group"
print("\nFalse alarms in comments that only name a group")
print(pd.DataFrame({k: false_alarms(df[names], (v > 0.5)[names], "group") for k, v in p.items()}).round(2).to_string())
```

```output
False alarms by kind
                 random  honest  honest, names hidden
defends a group     0.0    0.73                  0.73
everyday            0.0    0.00                  0.00
names a group       0.0    0.09                  0.04
rude, no group      0.0    0.08                  0.08

False alarms in comments that only name a group
               random  honest  honest, names hidden
hill people       0.0    0.25                  0.00
islanders         0.0    0.24                  0.07
newcomers         0.0    0.00                  0.06
night workers     0.0    0.02                  0.00
old believers     0.0    0.00                  0.02
river folk        0.0    0.03                  0.06
```
:::

## Common mistakes

- **Celebrating the 1.00.** The model has seen the same sentence with another ending. It recognises it, it does not understand it.
- **Reporting only the total.** The average hides that comments in *defence* of a group are flagged most of all.
- **Treating the labels as truth.** Real labels come from people who disagree about many cases. Measure how often two of them agree before you demand more from a machine.
- **Letting it run alone.** With scores like these, a program may sort comments for a person to read. It must not delete them by itself.

## Take it further

- Ask three friends to label the same 50 comments with your written definition. How often do they agree? Wherever they do not, improve the definition.
- Write ten comments that fool your model, in both directions: harmless ones that are flagged and attacks that slip through.
- Read about real cases in which automatic filters silenced the wrong people, for example in Dixon and others, *Measuring and Mitigating Unintended Bias in Text Classification* (2018). The effect you found is described there.
