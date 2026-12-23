## What are we learning?

How to find out which part of a system really does the work, by removing the parts one after another.

After this lesson you can:

- plan and read an ablation study,
- explain why a part can matter although nothing happens when you remove it,
- find parts that only do harm,
- count how many runs a complete study needs.

## Why does it matter?

You have improved your model for three weeks. It now has eleven tricks, and it is much better than at the beginning. Which of the tricks did it? Perhaps two of them. The other nine cost time, break at the next change, and have to be explained to every new colleague. In a paper, the same question decides what the world learns from you: “it works” helps nobody. “It works **because of this part**” is knowledge.

## The idea in plain words

The word comes from medicine: ablation means removing tissue. An [[ablation-study|ablation study]] switches off one part of the finished system, trains again, and measures. Much worse without it? Then the part was important. No difference? Then it is dead weight. Better without it? Throw it out, today.

But there is a trap. Two parts can stand in for each other. If you remove one, the other takes over its work, and you see nearly nothing. Remove **both**, and everything collapses. So one round of removing is only the beginning.

::: analogy Who carries the piano?
Five people carry a piano. You ask one after another to let go. Each time, the piano only sinks a little. Are all five unimportant? Of course not. Two of them stand at the same corner. If both let go together, you will hear it.
:::

## See it happen

@lab ablate

1. Switch off the warmth alone. Would you say that the temperature matters for renting a bike?
2. Now switch off the curve of the warmth as well. What happens?
3. Which part would you throw out first if the model had to become simpler?

## The mathematics

The value of a part can be measured in two ways: what is missing **without** it, and what it achieves **alone**.

$$
\text{loss of } j = E(\text{all} \setminus j) - E(\text{all})
\qquad
\text{gain of } j = E(\varnothing) - E(\{j\})
$$

::: symbols
$E(\dots)$ | the error with … | the error of the model that has only these parts
$\text{all} \setminus j$ | all without j | everything except part j
$\varnothing$ | the empty set | nothing switched on, only the simplest model
$\{j\}$ | only j | part j and nothing else
:::

If both numbers are large, the part does something that no other can. If the gain is large and the loss is small, another part can stand in for it. With $k$ parts, there are $2^k$ combinations. For five parts, 32 runs show everything. For ten, it would be 1,024.

::: check Without part A, the error rises by 2. Without part B, by 3. How much does it rise without both?
You cannot know. If they stand in for each other, it can be 50. If they do independent work, it is about 5. Only a run without both tells you.
:::

## A worked example

A model for the price of houses knows the living area and the number of rooms. The error in thousands:

| Parts | Error |
|---|---|
| Both | 40 |
| Without the area | 46 |
| Without the rooms | 41 |
| Without both | 95 |

Seen one at a time, it looks as if the area were worth 6 and the rooms 1. Together they are worth 55. Large houses have more rooms, so each one tells you nearly the same as the other. The right sentence is: “We need the size of the house. The area alone is enough.”

## Build it from scratch

Our bike model has five parts: the warmth, its curve, the rain, the workday, and “recent”, which means that only the last 60 days are used for training.

```python Five parts, removed one after another
from itertools import combinations

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL)
t, y = days.temp.to_numpy() / 10, days.rides.to_numpy(float)
START = int((days.date < "2012").sum())
one = np.ones(len(days))
PARTS = {"warmth": [t], "curve": [t**2, t**3],
         "rain": [days.sky == "cloudy", days.sky == "wet", days.humidity / 100],
         "workday": [days.workday], "recent": []}

def error(parts):
    """Goes through 2012 with only these parts switched on. New training every Monday."""
    X = np.column_stack([one] + [c for name in parts for c in PARTS[name]]).astype(float)
    window, missed = 60 if "recent" in parts else 9999, []
    for week in range(START, len(y), 7):
        past = slice(max(0, week - window), week)
        A = X[past]
        w = np.linalg.solve(A.T @ A + 0.1 * np.eye(X.shape[1]), A.T @ y[past])
        missed.extend(abs(X[week:week + 7] @ w - y[week:week + 7]))
    return np.mean(missed)

full = error(PARTS)
print(f"everything on: {full:.0f}")
print("part       without it   alone")
for name in PARTS:
    rest = [p for p in PARTS if p != name]
    print(f"{name:9} {error(rest):8.0f} ({error(rest) - full:+5.0f}) {error([name]):6.0f}")
print("nothing on:", round(error([])))
```

```output
everything on: 742
part       without it   alone
warmth         754 (  +13)   1709
curve          783 (  +42)   1696
rain           847 ( +105)   1974
workday        770 (  +28)   2057
recent        1558 ( +816)   1093
nothing on: 2065
```

::: lines
PARTS = {"warmth": [t], "curve": [t**2, t**3], | Each part has a name and the columns that belong to it
window, missed = 60 if "recent" in parts else 9999, [] | This part is not a column, but a decision about the data. It can be removed as well
full = error(PARTS) | The finished model is the point of comparison
rest = [p for p in PARTS if p != name] | Everything except one part
error([name]) | And the other way round: this part alone
:::

Look at “warmth”. Without it, the error rises by only 13. Is the temperature unimportant for cyclists? No: alone, it brings the error from 2,065 down to 1,709. The curve contains the same information and stands in for it. The real star of this model is something that hardly anybody would mention: learning only from the last 60 days. Without it, the error more than doubles.

## The same thing with a library

In a scikit-learn pipeline, you can replace a step with the word `"passthrough"`. Then the data simply runs past it.

```python A pipeline with four steps, and which ones it needs
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X, y = X[:600], y[:600]
model = Pipeline([("scale", StandardScaler()), ("shrink", PCA(20, random_state=0)),
                  ("length", Normalizer()), ("machine", SVC(C=5))])

def score(**without):
    scores = cross_val_score(model.set_params(**settings | without), X, y, cv=5)
    return scores.mean()

settings = {name: part for name, part in model.steps[:-1]}
full = score()
print(f"everything on:  {full:.1%}")
for name in settings:
    now = score(**{name: "passthrough"})
    print(f"without {name:7} {now:.1%}  ({now - full:+.1%})")
print(f"machine alone:  {score(**dict.fromkeys(settings, 'passthrough')):.1%}")
```

```output
everything on:  92.8%
without scale   96.0%  (+3.2%)
without shrink  94.5%  (+1.7%)
without length  93.7%  (+0.8%)
machine alone:  96.7%
```

::: lines
model = Pipeline([("scale", StandardScaler()), ("shrink", PCA(20, random_state=0)), | It looks professional: scale, shrink, bring to the same length, then decide
cross_val_score(model.set_params(**settings \| without), X, y, cv=5) | Five times trained, five times tested, with this set of parts
now = score(**{name: "passthrough"}) | This step does nothing now
:::

This is uncomfortable, and it happens every day: **each** of the three steps does harm. The machine alone reaches 96.7%, the beautiful pipeline 92.8%. The pictures of digits all have the same scale already, and scaling only blows up the quiet pixels at the edge. Whoever does not test their parts will never find out.

## Common mistakes

::: mistake “Without it nothing changes, so it is useless”
First remove it together with the parts that are similar to it. Only when nothing happens then is it really useless.
:::

- **Not adjusting again.** If you remove a part, other settings can become better. At least the most important one, often the learning rate, should be searched again.
- **One run for each row.** A difference of 0.1 with one seed is luck. The rules of the [last lesson](#/learn/designing-experiments) apply here as well.
- **Showing only the parts that help.** An honest table contains those that did not work, too. They save others weeks.

## Try it yourself

```exercise
{"id":"count","level":1,"q":"Your system has 6 parts. How many runs do you need for the simple study: once complete, and once without each part, with 5 seeds each?","answer":35,"tolerance":0.1,"slips":[{"value":30,"say":"Do not forget the complete system as the point of comparison."},{"value":320,"say":"That would be all 64 combinations."}],"hints":["$1 + 6$ versions"],"solution":["$7 \\times 5 = 35$ runs."]}
```

```exercise
{"id":"standin","level":2,"q":"The error with all parts is 20. Without A it is 22, without B it is 23, without both it is 41. How much of the damage without both cannot be explained by adding the two single losses?","answer":16,"tolerance":0.1,"slips":[{"value":21,"say":"That is the whole damage. Now subtract the single losses 2 and 3."},{"value":18,"say":"41 − 23 is the loss of A when B is already missing."}],"hints":["The whole damage: $41 - 20 = 21$.","The single losses: $2 + 3$."],"solution":["$21 - 5 = 16$. So much was hidden, because A and B stand in for each other."]}
```

```exercise
{"id":"all","level":3,"q":"You want to test all combinations of 8 parts, with 3 seeds each. A run takes 4 minutes, and you have 4 computers. How many hours does it take?","answer":12.8,"tolerance":0.1,"slips":[{"value":51.2,"say":"Four computers share the work."},{"value":4.27,"say":"Three seeds for each combination."}],"hints":["$2^8 = 256$ combinations","$256 \\times 3 \\times 4$ minutes, divided by 4 computers"],"solution":["$256 \\times 3 = 768$ runs of 4 minutes are 3,072 minutes. Divided by 4: 768 minutes, that is $12.8$ hours."]}
```

**A larger challenge.** Take your best model from an earlier project, and remove one step after another. Was each of them worth it? Write a table with all of them, including those that did harm.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Without a part, the error stays the same. What may you conclude?","options":[
  {"t":"The part is useless","why":"Perhaps another part has taken over its work."},
  {"t":"The part is not needed as long as the others are there","ok":true,"why":"That is exactly what was measured, and no more."},
  {"t":"The experiment was wrong","why":"No difference is a result as well."}]},
 {"id":"q2","q":"A paper adds three ideas at once and is 4 points better. Which table would you like to see?","options":[
  {"t":"The result with four ideas","why":"That would make the question even harder."},
  {"t":"The same result on more decimal places","why":"It does not say where the 4 points come from."},
  {"t":"The result without each of the ideas, and with each one alone","ok":true,"why":"Then you see who does the work, and who stands in for whom."}]},
 {"id":"q3","q":"In the pipeline for the digits, every step was harmful. Why had nobody noticed?","options":[
  {"t":"92.8% looks good if you do not know that 96.7% is possible","ok":true,"why":"A good number does not tell you what was thrown away. Only the comparison does."},
  {"t":"Because the steps contain a bug","why":"They do exactly what they should. They just do not fit this data."},
  {"t":"Because the machine corrects everything","why":"Then the result would have stayed the same."}]}
]
```

## Summary

- Remove one part, train again, compare. That is an ablation study.
- A small loss can mean “useless” or “somebody stands in for it”. Also look at the part alone, or remove similar parts together.
- Some parts do harm. You only notice when you remove them.
- Report all rows, not only the ones that you like.

## Further reading

- Meyes and others, [Ablation studies in artificial neural networks](https://arxiv.org/abs/1901.08644) (2019): where the word comes from, and what happens when you remove parts of a network
- Rainbow, [Combining improvements in deep reinforcement learning](https://arxiv.org/abs/1710.02298) (2017): a famous example with a clear figure of each part
- scikit-learn, [Pipeline](https://scikit-learn.org/stable/modules/compose.html): how to replace steps
