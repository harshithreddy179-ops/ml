## What are we learning?

What to do when the score is not good enough. Instead of trying things at random, you look at the mistakes, sort them into groups, read real examples, and repair what pays off most. This is [[error-analysis|error analysis]].

After this lesson you can:

- find the groups in which a model fails most,
- estimate how much a repair can win *before* you spend a week on it,
- choose the right tool to look inside a model, and draw a [[partial-dependence|partial dependence]] curve yourself.

## Why does it matter?

“The model is 70% right” says how good it is, and nothing about how to make it better. Behind the same 70% there may be one weak spot or a hundred tiny ones.

It also protects people. A speech recogniser that is 95% right on average can fail for half of all speakers with a certain accent. The average hides them completely. Only a look at the groups shows it.

## The idea in plain words

A good teacher does not say “60 points, study more”. They look at the wrong answers and find that nearly all of them involve fractions. Then everybody knows what to do.

Do the same in four steps.

1. **Cut.** Split the cases into groups that mean something to you: long and short texts, day and night, new and old customers. Compute the error rate of each group.
2. **Estimate.** If this group became as good as the rest, how much would the total improve? Small groups with terrible scores often matter less than you think.
3. **Read.** Look at 20 to 50 real mistakes from the most promising group. Write down in a few words what went wrong in each. This is dull, and nothing teaches you more.
4. **Repair and measure again.** Better data for this group, a new column, corrected labels, or another model.

::: analogy Finding a leak in a water pipe
You do not replace all the pipes in the house. You listen, tap, and find the place where the water comes out. Then you fix that place.
:::

::: check One group has an error rate of 60%, but only 1 in 200 cases belongs to it. Is it the best place to start?
Usually not. Even a perfect repair would win only $0.6 / 200 = 0.3$ points. There is one important exception: when these few cases are people who are treated unfairly, or when a mistake there is dangerous. Then the average is the wrong measure.
:::

## See it happen

A small model has judged 500 sentences from real film reviews and got about 150 wrong. Guess where it fails before you press.

@lab mistakes {}

1. Many people suspect the word “not”. Check it. Is that group really worse?
2. Find the weakest kind of sentence. Read five of its mistakes with **Next mistake**. What do they have in common?
3. Compare the sentences in which the model was unsure with those in which it was sure.

## The mathematics

A group with $n_g$ of the $n$ cases has the error rate $e_g$, and all others have $e_{\text{rest}}$. If a repair made the group as good as the rest, the total error would fall by

$$
\Delta = \frac{n_g}{n}\left(e_g - e_{\text{rest}}\right)
$$

::: symbols
$\Delta$ | delta | the gain: how much the total error rate would fall
$n_g / n$ | n g over n | the share of cases that belong to the group
$e_g$ | e g | the error rate inside the group
$e_{\text{rest}}$ | e rest | the error rate of everybody else
:::

Even a miracle cannot win more than $\frac{n_g}{n}\,e_g$, which is all the errors in the group. This is your upper limit.

**Looking inside.** To see how the prediction moves with one column, use partial dependence. Set the column $j$ to the value $v$ in *every* row, leave all other columns alone, and average the predictions:

$$
\hat f_j(v) = \frac1n\sum_{i=1}^{n}\hat f\big(x_{i1}, \dots, v, \dots, x_{id}\big)
$$

::: symbols
$\hat f_j(v)$ | f hat j of v | the average prediction if column $j$ had the value $v$ everywhere
$\hat f$ | f hat | the trained model
$x_{i1}, \dots, x_{id}$ | the columns of row i | everything else about this row stays as it is
$v$ | v | the value that is put into column $j$. Repeat with several values to get a curve
:::

## A worked example

A mail filter makes 100 mistakes in 1,000 mails. Two groups look bad:

| Group | Mails | Mistakes | Error rate | Rate of the rest |
|---|---|---|---|---|
| with an attachment | 200 | 40 | 20% | $60 / 800 = 7.5\%$ |
| written in Hindi | 30 | 15 | 50% | $85 / 970 = 8.8\%$ |

- Attachments: $\frac{200}{1000}\,(20 - 7.5) = 2.5$ points to win.
- Hindi: $\frac{30}{1000}\,(50 - 8.8) = 1.2$ points to win.

For the average, start with the attachments. But if people who write in Hindi are your customers, half of their mail going wrong is a reason to start there. The table does not decide for you. It shows you what you are deciding.

## Build it from scratch

The same reviews as in the laboratory. Train a simple model, then cut its mistakes into groups.

```python Where does it fail, and what would a repair win?
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/reviews.csv")
train, test = train_test_split(df, test_size=500, stratify=df["positive"], random_state=1)
model = make_pipeline(TfidfVectorizer(token_pattern=r"[a-z']+", min_df=2, sublinear_tf=True),
                      LogisticRegression(max_iter=2000)).fit(train["text"], train["positive"])
p = model.predict_proba(test["text"])[:, 1]
wrong = (p > 0.5) != (test["positive"] == 1)

words = test["text"].str.count(r"[a-z']+")
groups = {
    "has not, no, never": test["text"].str.contains(r"\b(?:not|no|never)\b|n't"),
    "has but, though ...": test["text"].str.contains(r"\b(?:but|though|although|yet|however|despite|while)\b"),
    "under 12 words": words < 12,
    "model unsure": (p > 0.4) & (p < 0.6),
}
print(f"all {len(test)} sentences: {wrong.mean():.1%} wrong\n")
for name, inside in groups.items():
    gain = inside.mean() * (wrong[inside].mean() - wrong[~inside].mean())
    print(f"{name:20} {inside.sum():3} sentences  {wrong[inside].mean():.0%} wrong  to win {100 * gain:+.1f}")
```

```output
all 500 sentences: 30.6% wrong

has not, no, never   105 sentences  33% wrong  to win +0.7
has but, though ...  115 sentences  45% wrong  to win +4.4
under 12 words        71 sentences  25% wrong  to win -0.9
model unsure         216 sentences  43% wrong  to win +9.5
```

::: lines
train, test = … model = | Learn from 3,500 sentences, keep 500 for the analysis. The model weighs single words and nothing else
p = … wrong = | For every sentence: was the answer wrong?
words = … groups = | Each group is a list of True and False, one for every sentence
"has not | Text patterns: `\b` marks the border of a word, and the bar means “or”
gain = | The formula from above
print(f"{name:20} | Size, error rate and possible gain, side by side
:::

The suspicion about “not” is wrong. That group is hardly worse, because the model has learned that “not” often appears in bad reviews. The real weakness is “but”. Such sentences praise and complain at the same time, and a model that only counts words cannot tell which half is the verdict.

That finding decides what to do next. More of the same data will not help much. A model that reads the *order* of the words might, and in a later module you will build one.

## The same thing with a library

Now a look inside the loan model from the last module. How does the chance of default move with the payment’s share of the income? First by hand, then with scikit-learn.

```python Turn one dial for everybody
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import partial_dependence
from sklearn.model_selection import train_test_split

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/loans.csv")
X = df[["income", "amount", "months", "missed_payments", "other_debt"]]
X = X.assign(share=df["amount"] / df["months"] / df["income"])
X_train, X_new, y_train, y_new = train_test_split(X, df["defaulted"], stratify=df["defaulted"], random_state=0)
model = GradientBoostingClassifier(n_estimators=80, random_state=0).fit(X_train, y_train)

values = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8])
library = partial_dependence(model, X_new, ["share"], custom_values={"share": values},
                             response_method="predict_proba", method="brute")["average"][0]
for v, from_library in zip(values, library):
    by_hand = model.predict_proba(X_new.assign(share=v))[:, 1].mean()
    near = (X_new["share"] - v).abs().lt(0.05).sum()
    print(f"share {v:.2f}  by hand {by_hand:.3f}  library {from_library:.3f}  loans nearby {near:3}")
```

```output
share 0.05  by hand 0.097  library 0.097  loans nearby 270
share 0.10  by hand 0.083  library 0.083  loans nearby 291
share 0.20  by hand 0.086  library 0.086  loans nearby 175
share 0.30  by hand 0.137  library 0.137  loans nearby  74
share 0.40  by hand 0.158  library 0.158  loans nearby  42
share 0.60  by hand 0.281  library 0.281  loans nearby  10
share 0.80  by hand 0.196  library 0.196  loans nearby   7
```

::: lines
X = X.assign … model = | The loan table and the boosted model from the lesson on Shapley values
values = | Seven positions of the dial
library = | scikit-learn does the same. `method="brute"` means: really predict every row again
by_hand = | Give all 750 new loans the same share, keep everything else, average the predictions
near = | How many real loans have a share close to this value? The curve can only be trusted where there are some
:::

Up to a share of 0.2 almost nothing happens. Beyond that the risk climbs. At 0.8 the curve suddenly falls. Is a heavier payment safer? Of course not. Look at the last column: there are hardly any loans there, and the model is guessing.

**Which tool for which question?** You now have a small collection:

| Question | Tool |
|---|---|
| Which columns does it rely on? | [permutation importance](#/learn/feature-importance) |
| Why this answer for this person? | [Shapley values](#/learn/shap) |
| How does the answer move with one column? | partial dependence |
| Where does it fail? | error rates by group |
| Could a person check the whole model? | use a simple one: a small tree, or a few weights |

Do not skip the last row. If a simple model is nearly as good, prefer it when much is at stake. An explanation of a complicated model is always a simplification. A simple model *is* its own explanation.

## Common mistakes

::: mistake Studying the mistakes of the test set, then testing on it again
Once you have read the examples and repaired the model for them, that set has taught you something. Do error analysis on a validation set and keep the test set closed until the end.
:::

- **Cutting until something looks bad.** With a hundred small groups, a few will be terrible by luck. A group of 12 cases proves nothing.
- **Assuming that the label is right.** Often a surprising share of the “mistakes” turn out to be wrong labels. You only notice when you read them.
- **Reading a partial dependence curve where there is no data.** The model answers any question, also senseless ones.

## Try it yourself

```exercise
{"id":"rate","level":1,"q":"A model is wrong on 45 of 150 night photos and on 55 of 850 day photos. By how many percentage points is the error rate at night higher than by day? One decimal.","answer":23.5,"tolerance":0.1,"slips":[{"value":30,"say":"That is the rate at night. Subtract the rate by day."},{"value":20,"say":"That compares night with the average of all photos."}],"hints":["Night: $45 / 150 = 30\\%$.","Day: $55 / 850 = 6.5\\%$."],"solution":["$30 - 6.47 = 23.5$ points."]}
```

```exercise
{"id":"win","level":2,"q":"Same model: 1,000 photos, 150 at night. If night photos became as good as day photos (6.47% wrong), by how many percentage points would the total error rate fall? One decimal.","answer":3.5,"tolerance":0.06,"slips":[{"value":23.5,"say":"That is the gap. Only 15% of the photos are taken at night, so multiply by 0.15."},{"value":4.5,"say":"That would need night photos without any mistakes."}],"hints":["Share of the group times the gap.","$0.15 \\times 23.53$."],"solution":["$0.15 \\times 23.53 = 3.5$ points. The total error would fall from 10% to 6.5%."]}
```

```exercise
{"id":"pd","level":3,"q":"A model computes $\\hat y = 2a + a\\cdot b$. The data have three rows with $b = 0$, $b = 1$ and $b = 5$. What is the partial dependence at $a = 3$?","answer":12,"tolerance":0.01,"slips":[{"value":6,"say":"You left out the part with $b$. Average it over the three rows."},{"value":9,"say":"Use the average of $b$, which is 2, not the middle value."}],"hints":["Set $a = 3$ in all three rows.","The predictions are $6 + 0$, $6 + 3$ and $6 + 15$."],"solution":["$(6 + 9 + 21)/3 = 12$.","One average hides that the rows react very differently. If that matters, draw one line per row instead of the average."]}
```

**A larger challenge.** In the reviews, invent a group of your own, for example sentences with a question mark, with a comparison (“than”), or with quotation marks. Is any of them worse than “but”?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What should you do first when a model disappoints?","options":[
  {"t":"Try a larger model","why":"It may help, but you would be guessing. You do not know yet what is wrong."},
  {"t":"Collect twice as much data","why":"Expensive, and useless if the new data have the same gaps."},
  {"t":"Read a sample of its mistakes and count what kinds there are","ok":true,"why":"An hour of reading often saves weeks of guessing."}]},
 {"id":"q2","q":"Group A: 40% of the cases, 12% wrong. Group B: 2% of the cases, 50% wrong. The rest: 8% wrong. Where is more to win on average?","options":[
  {"t":"Group A","ok":true,"why":"$0.4 \\times 4 = 1.6$ points, against $0.02 \\times 42 = 0.84$ for group B."},
  {"t":"Group B, because half of it is wrong","why":"The rate is dramatic, but the group is tiny. For fairness or safety you may still choose it, and that is a different argument."},
  {"t":"Both the same","why":"Multiply the share of each group by its gap to the rest."}]},
 {"id":"q3","q":"The partial dependence of “age” is a flat line. Which statement is safe?","options":[
  {"t":"Age has no influence for anybody","why":"It may push up for some people and down for others, and cancel out in the average."},
  {"t":"On average over these rows, changing the age does not move the prediction","ok":true,"why":"Exactly that was computed. Lines for single rows would show whether opposite effects are hidden."},
  {"t":"Age should be removed from the table","why":"First check whether effects cancel out, and whether the score changes without it."}]}
]
```

## Summary

- An average hides where a model fails. Cut the errors into groups that mean something.
- What you can win is the size of the group times its gap to the rest. Compute it before you start.
- Read real mistakes. Some of them will be wrong labels.
- Partial dependence shows how the average prediction moves with one column. Trust it only where there are data.
- For important decisions, a simple model that everyone can check is worth a little accuracy.

You have finished the module. Its tools come together in the project [Catch card fraud](#/projects/card-fraud).

## Further reading

- [Interpretable Machine Learning: Partial dependence](https://christophm.github.io/interpretable-ml-book/pdp.html), Christoph Molnar.
- [Stop Explaining Black Box Machine Learning Models for High Stakes Decisions](https://arxiv.org/abs/1811.10154), Cynthia Rudin, 2019. A strong argument for simple models.
- [Machine Learning Yearning](https://home-wordpress.deeplearning.ai/wp-content/uploads/2022/03/andrew-ng-machine-learning-yearning.pdf), Andrew Ng, a free book with several short chapters on error analysis.
