## What are we learning?

How to describe the mistakes of a classifier, not just count them. The tools are the **[[confusion-matrix|confusion matrix]]**, **[[precision]]**, **[[recall]]** and the **[[f1-score|F1 score]]**.

After this lesson you can:

- fill in a confusion matrix,
- choose between precision and recall for a given problem,
- see through a high accuracy when one class is rare.

## Why does it matter?

A test that misses a disease and a test that frightens healthy people both make mistakes, but nobody would call them the same. Accuracy does. As soon as one class is rare or one error is expensive, accuracy hides exactly what you need to know.

## The idea in plain words

A yes-or-no prediction can end in four ways:

| | Model says yes | Model says no |
|---|---|---|
| **Really yes** | True positive: found | False negative: missed |
| **Really no** | False positive: false alarm | True negative: left alone |

Two questions follow.

- **Precision:** of all alarms, how many were real? *Can I trust its yes?*
- **Recall:** of all real cases, how many were found? *Can I trust its silence?*

::: check A filter for a children’s website, and a spam filter for your mail. Which one needs recall, which one precision?
The website filter needs recall: every bad page has to be found, and a few harmless pages blocked by mistake are bearable. The spam filter needs precision: when it says “spam” it has to be right, because a lost letter is worse than one more advertisement in the inbox.
:::

::: analogy Fishing with a net
Recall is the share of the lake’s fish that you caught. Precision is the share of your catch that is fish and not old boots. A bigger net catches more of both.
:::

## See it happen

@lab cutoff {"view":"pr"}

1. Slide the threshold to the right. Precision tends to rise and recall falls.
2. Set **Share of positive cases** to 3%. Accuracy looks wonderful. Look at precision.
3. Find a threshold with recall above 90%. What does it cost?

## The mathematics

$$
\text{precision}=\frac{TP}{TP+FP}\qquad \text{recall}=\frac{TP}{TP+FN}
$$

::: symbols
$TP$ | true positives | real cases that the model found
$FP$ | false positives | false alarms
$FN$ | false negatives | real cases that the model missed
$TP+FP$ | all alarms | everything that the model said yes to
$TP+FN$ | all real cases | everything that really was a yes
:::

In the language of [probability](#/learn/probability-and-bayes), precision is $P(\text{really yes}\mid\text{says yes})$ and recall is $P(\text{says yes}\mid\text{really yes})$. They are each other’s reverse, and Bayes’ theorem connects them through how common the positives are.

The **F1 score** is their harmonic mean:

$$
F_1=\frac{2\,P\,R}{P+R}=\frac{2\,TP}{2\,TP+FP+FN}
$$

::: symbols
$P,\; R$ | P and R | precision and recall
$F_1$ | F one | a single number that is high only when both of them are
:::

Why not the ordinary average? A model that always says yes has recall 1 and, for a rare class, precision near 0. The ordinary average is a flattering 0.5. The harmonic mean stays near 0, because it is dominated by the smaller number.

If recall matters $\beta$ times as much as precision, use $F_\beta$:

$$
F_\beta=\frac{(1+\beta^2)\,P\,R}{\beta^2P+R}
$$

::: symbols
$\beta$ | beta | how many times as important recall is. With $\beta = 2$ a miss hurts more, with $\beta = 0.5$ a false alarm does
:::

## A worked example

1,000 parcels, 50 contain something forbidden. The scanner raises 80 alarms, 40 of them correct.

- $TP=40$, $FP=40$, $FN=10$, $TN=910$
- Precision $=40/80=50\%$. Recall $=40/50=80\%$.
- $F_1 = 80/(80+40+10)=0.615$
- Accuracy $=950/1000=95\%$. A scanner that is switched off also gets 95%.

## Build it from scratch

```python Four counts, three numbers
truth = [1, 0, 0, 1, 1, 0, 0, 0, 1, 0]
says  = [1, 0, 1, 1, 0, 0, 0, 1, 1, 0]

tp = sum(t == 1 and s == 1 for t, s in zip(truth, says))
fp = sum(t == 0 and s == 1 for t, s in zip(truth, says))
fn = sum(t == 1 and s == 0 for t, s in zip(truth, says))
tn = sum(t == 0 and s == 0 for t, s in zip(truth, says))
print("found", tp, " false alarms", fp, " missed", fn, " left alone", tn)

precision = tp / (tp + fp)
recall = tp / (tp + fn)
print("precision", precision, " recall", recall, " F1", round(2 * precision * recall / (precision + recall), 3))
```

```output
found 3  false alarms 2  missed 1  left alone 4
precision 0.6  recall 0.75  F1 0.667
```

::: lines
truth = … says  = | Ten cases: what was true, and what the model said
tp = … tn = | Go through both lists side by side, and count each of the four combinations. True counts as 1
precision = … recall = | The two formulas
print("precision" | F1 lies between the two, closer to the smaller one
:::

## The same thing with a library

```python A rare class
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=6000, n_features=12, n_informative=5, weights=[0.96], flip_y=0.01, class_sep=1.2, random_state=3)
A, B, a, b = train_test_split(X, y, stratify=y, random_state=0)

lazy = DummyClassifier().fit(A, a)
model = LogisticRegression(max_iter=1000).fit(A, a)
print("lazy accuracy ", round(accuracy_score(b, lazy.predict(B)), 3))
print("model accuracy", round(accuracy_score(b, model.predict(B)), 3))
print(confusion_matrix(b, model.predict(B)))         # rows are the truth, columns the prediction
print(classification_report(b, model.predict(B), digits=2))
```

```output
lazy accuracy  0.953
model accuracy 0.957
[[1429    1]
 [  63    7]]
              precision    recall  f1-score   support

           0       0.96      1.00      0.98      1430
           1       0.88      0.10      0.18        70

    accuracy                           0.96      1500
   macro avg       0.92      0.55      0.58      1500
weighted avg       0.95      0.96      0.94      1500
```

::: lines
X, y = make_classification | 6,000 invented rows. Only about 4% belong to class 1
lazy = | A “model” that always answers with the most frequent class
print("lazy accuracy … print("model accuracy" | Hardly any difference
print(confusion_matrix | First row: 1,429 left alone and 1 false alarm. Second row: 63 missed and only 7 found
print(classification_report | One line for each class. `support` is the number of real cases in it
:::

The two accuracies are close together. The report shows how different the models really are: read the row for class 1.

With several classes, **macro** averages treat every class alike, and **weighted** averages count big classes more. If a rare class matters, look at macro.

## Common mistakes

::: mistake Reporting accuracy on rare events
With 4% positives, “96% accurate” can mean “never finds anything”. Always give the score of the lazy baseline next to it.
:::

- **Forgetting which way round the table is.** scikit-learn puts the truth in rows. Others do the reverse.
- **Maximising recall alone.** Say yes to everything and it is 100%.
- **Comparing precision across places.** The same test has a lower precision where the condition is rarer.

## Try it yourself

```exercise
{"id":"prec","level":1,"q":"A filter puts 60 mails in the spam folder. 45 are spam. 15 more spam mails reach the inbox. What is the precision, in percent?","answer":75,"tolerance":0.01,"slips":[{"value":25,"say":"That is the share of false alarms."}],"hints":["45 of 60 alarms were right."],"solution":["45/60 = 75%"]}
```

```exercise
{"id":"f1","level":2,"q":"Precision is 0.5 and recall is 1.0. What is F1? Give three decimals.","answer":0.667,"tolerance":0.001,"slips":[{"value":0.75,"say":"That is the ordinary mean. F1 uses the harmonic mean."}],"hints":["2 × 0.5 × 1 / 1.5"],"solution":["1/1.5 = 0.667"]}
```

```exercise
{"id":"rare","level":3,"q":"An illness affects 2% of 10,000 people. A test finds 90% of the ill, and wrongly alarms 5% of the healthy. What is its precision, in percent?","answer":26.9,"tolerance":0.3,"slips":[{"value":90,"say":"That is the recall."},{"value":95,"say":"That is the share of healthy people who are left alone."}],"hints":["200 people are ill. How many of them are found?","5% of the 9,800 healthy ones are false alarms: 490."],"solution":["Found: $0.9 \\times 200 = 180$. False alarms: $0.05 \\times 9800 = 490$.","$180 / (180 + 490) = 26.9\\%$. Nearly three of four alarms are false, although the test sounds excellent."]}
```

**A larger challenge.** In the notebook, train the model for the rare class again with `class_weight="balanced"`. What happens to precision, recall and accuracy? For which of the two filters in “Pause and think” would you choose this version?

## Check your understanding

```quiz
[
 {"id":"q1","q":"A first, cheap screening is followed by a careful second test. What should the first one aim for?","options":[
  {"t":"High precision","why":"False alarms are sorted out by the second test."},
  {"t":"High accuracy","why":"With a rare condition, accuracy rewards saying no."},
  {"t":"High recall","ok":true,"why":"Whoever is missed in the first step is never seen again."}]},
 {"id":"q2","q":"A model has 99% accuracy in detecting a condition that 1% of people have. What do you know?","options":[
  {"t":"Very little yet","ok":true,"why":"Always saying no scores the same. Ask for precision and recall."},
  {"t":"It finds 99% of cases","why":"That would be recall."},
  {"t":"99% of its alarms are real","why":"That would be precision."}]},
 {"id":"q3","q":"You lower the threshold, so the model says yes more often. What can recall do?","options":[
  {"t":"Fall","why":"Everything found before is still found."},
  {"t":"Rise or stay the same","ok":true,"why":"New alarms can only add to the cases found."},
  {"t":"Go either way","why":"That is true of precision."}]}
]
```

## Summary

- Four outcomes: found, missed, false alarm, left alone.
- Precision: can I trust its yes? Recall: does it find them all?
- F1 is high only if both are.
- Always compare with a baseline that says no to everything.

## Further reading

- [scikit-learn: Classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
- [Google: Classification metrics, an interactive course page](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall)
