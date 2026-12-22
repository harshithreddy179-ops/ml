## What are we learning?

What people mean when they say a machine *learns*. By the end you will have written a rule by hand, watched a program find a better one, and built that program yourself in about ten lines.

You need no mathematics beyond counting.

After this lesson you can:

- explain to a friend what “the machine learns” means, without magic words,
- use the words feature, label, model and loss correctly,
- find the best cut-off for a handful of examples by hand and with ten lines of Python.

## Why does it matter?

Every topic on this site, up to the systems behind modern chatbots, is a larger version of what you do in this lesson: make a guess, count how wrong it is, adjust, repeat. If this one idea is solid, the rest has something to stand on.

## The idea in plain words

In ordinary programming, you write the rules. You think about the problem, decide what should happen, and type it in. The computer follows.

That works well when you can explain the rule. It fails when you cannot. Try writing the exact rule that separates a photo of a cat from a photo of a dog. You can tell them apart instantly, but you cannot say *how* in terms of pixels.

[[machine-learning|Machine learning]] turns the job around. You collect examples together with the right answers, and the computer searches for a rule that fits them.

| | You provide | The computer produces |
|---|---|---|
| Ordinary programming | Rules and data | Answers |
| Machine learning | Data and answers | A rule |

::: check A calculator adds two numbers. Has it learned to add?
No. Somebody wrote the rule for adding and built it in. The calculator never saw examples, and it will not get better with use. Learning would mean: it gets pairs such as “2 and 3 give 5” and finds the rule itself.
:::

Three words you will meet everywhere:

- A [[feature]] is something you measure about each example. It is the input.
- A [[label]] is the right answer for that example.
- A [[model]] is a rule with adjustable settings. Learning means choosing the settings. Each setting is called a [[parameter]].

::: note Where do AI and deep learning fit?
**[[artificial-intelligence|Artificial intelligence]]** is the broad goal of making machines do things that seem to need intelligence. **Machine learning** is one way to pursue it: learn from examples. **[[deep-learning|Deep learning]]** is one kind of machine learning, using many-layered networks. Each sits inside the one before.
:::

## An analogy from the market

::: analogy Buying mangoes
The first time you buy mangoes, someone tells you: “Squeeze it. If it is soft, it is ripe.” That is a hand-written rule.

But how soft is soft? You buy some, cut them open, and find out. After a dozen mangoes your fingers know where the line is. Nobody told you the number. It came from examples and mistakes.
:::

The analogy stops there. You also understand what a mango *is*. The program in this lesson only knows a list of numbers.

## See it happen

Each mark below is a mango, placed by softness. Drag the cut-off yourself first and get the mistakes as low as you can. Then let the machine search.

@lab threshold

Two things to notice. The machine did nothing clever: it tried cut-offs and counted. And the lowest number of mistakes is often not zero, because softness alone does not settle whether a mango is ripe. No amount of searching fixes missing information.

## The mathematics

There is less here than the symbols suggest. The model is a function that takes softness $x$ and has one setting, the cut-off $c$:

$$
\hat{y} = \begin{cases} 1 \ (\text{ripe}) & \text{if } x \ge c \\ 0 \ (\text{not ripe}) & \text{if } x < c \end{cases}
$$

::: symbols
$x$ | x | the softness of a mango, the input
$c$ | c | the cut-off, the one setting that can be learned
$\hat{y}$ | y hat | what the rule says: 1 for ripe, 0 for not ripe
$x \ge c$ | x is at least c | the condition: read the line as “1 if this is true”
$\begin{cases} \ldots \end{cases}$ | either, or | look for the line whose condition is true and take the number in front of it
:::

The hat on $\hat{y}$, read “y hat”, means *predicted*. Plain $y$ is the true answer. Keeping them apart matters, because learning is all about the gap between them.

Next, one number for how wrong a cut-off is. Go through all $n$ examples and count the disagreements:

$$
\text{mistakes}(c) = \sum_{i=1}^{n} \begin{cases} 1 & \text{if } \hat{y}_i \ne y_i \\ 0 & \text{otherwise} \end{cases}
$$

::: symbols
$\text{mistakes}(c)$ | mistakes of c | how many examples the rule gets wrong with this cut-off
$\sum_{i=1}^{n}$ | sum over i from 1 to n | go through all $n$ examples, number 1, number 2 and so on, and add up
$y_i$ | y i | the true answer of example number $i$
$\ne$ | is not equal to | here: the rule and the truth disagree
:::

The symbol $\sum$ is a `for` loop that adds things up. A number like this, which measures how wrong a model is, is called a [[loss]].

Learning is then one line:

$$
c^* = \arg\min_{c}\ \text{mistakes}(c)
$$

::: symbols
$c^*$ | c star | the best cut-off, the result of learning
$\arg\min_c$ | arg min over c | the $c$ for which the following number is smallest
:::

“Arg min” means *the value of $c$ that makes this smallest*, as opposed to the smallest value itself.

## A worked example

Five mangoes, with softness and what we found when we cut them:

| Softness | 2 | 4 | 5 | 7 | 9 |
|---|---|---|---|---|---|
| Ripe? | no | no | yes | no | yes |

Try three cut-offs by hand.

- $c = 3$: predicts ripe for 4, 5, 7 and 9. Wrong about 4 and 7. **2 mistakes.**
- $c = 4.5$: predicts ripe for 5, 7 and 9. Wrong about 7. **1 mistake.**
- $c = 8$: predicts ripe for 9 only. Wrong about 5. **1 mistake.**

The mango at 7 was soft but not ripe, so no cut-off gets all five right. The best possible here is 1, and two different cut-offs reach it. The data cannot tell us which is better. More data might.

## Build it from scratch

If you know C++, read this as a loop over candidates that keeps the best so far.

```python Learning a cut-off, no libraries
softness = [2, 4, 5, 7, 9]
ripe     = [0, 0, 1, 0, 1]          # 1 means ripe

def predict(x, cut):
    return 1 if x >= cut else 0

def mistakes(cut):
    wrong = 0
    for x, y in zip(softness, ripe):   # walk both lists together
        if predict(x, cut) != y:
            wrong += 1
    return wrong

best_cut, fewest = None, float("inf")
for step in range(0, 21):              # try 0.0, 0.5, 1.0 ... 10.0
    cut = step / 2
    if mistakes(cut) < fewest:
        best_cut, fewest = cut, mistakes(cut)

print("learned cut-off:", best_cut)
print("mistakes on the examples:", fewest)
print("a new mango with softness 6 is", "ripe" if predict(6, best_cut) else "not ripe")
```

```output
learned cut-off: 4.5
mistakes on the examples: 1
a new mango with softness 6 is ripe
```

::: lines
softness = … ripe     = | The examples: softness of five mangoes, and what we found when we cut them open. The first number of one list belongs to the first number of the other
def predict … return 1 if | The model. It answers 1 for every mango that is at least as soft as the cut-off
def mistakes … return wrong | The loss. `zip` takes one softness and one answer at a time. Each time the model disagrees with the truth, `wrong` goes up by 1
best_cut, fewest = | Before the search there is no best cut-off yet. `float("inf")` means infinity, so the first try is certain to be better
for step in … best_cut, fewest = cut | Learning: try 21 cut-offs, and remember one whenever it makes fewer mistakes than the best so far
print("learned … print("a new | Show the result, then use it on a mango that was not among the examples
:::

Look at what is *not* in this code: the number 4.5. The program found it.

::: check The rule uses 4.5. Would 4.2 have been just as good for these five mangoes?
Yes. Between 4 and 5 there is no mango, so every cut-off in this gap gives the same answers. The program reports 4.5 because it tries steps of a half. The examples cannot tell us more.
:::

## The same thing with a library

Professionals use scikit-learn, a free Python library. A decision tree limited to one question does exactly what you just wrote, although it scores splits by a measure called Gini impurity instead of by counting mistakes.

```python A one-question decision tree
from sklearn.tree import DecisionTreeClassifier

X = [[2], [4], [5], [7], [9]]   # one row per mango, one column per feature
y = [0, 0, 1, 0, 1]

model = DecisionTreeClassifier(max_depth=1, random_state=0)
model.fit(X, y)                 # learning happens here

print("learned cut-off:", model.tree_.threshold[0])
print("prediction for softness 6:", model.predict([[6]])[0])
```

```output
learned cut-off: 4.5
prediction for softness 6: 1
```

::: lines
X = … y = | The same five mangoes. `X` needs double brackets, because a real table may have many columns per row
model = | A decision tree that may ask only one question
model.fit | The search for the best cut-off happens in here
print("learned … print("prediction | Look inside the model, then ask it about softness 6. The answer 1 means ripe
:::

`fit` learns and `predict` uses what was learned. Almost every scikit-learn model follows this pattern.

## Three ways to learn

What you did is [[supervised-learning|supervised learning]]: every example came with its answer. There are two other main kinds.

- [[unsupervised-learning|Unsupervised learning]] has examples but no answers. It looks for structure, such as groups of similar customers.
- [[reinforcement-learning|Reinforcement learning]] has an agent that acts and receives rewards. It fits games and control problems, where feedback comes after a chain of decisions.

Supervised problems split again. If the answer is a number, it is [[regression]]. If it is a category, it is [[classification]].

## Common mistakes

::: mistake Judging a model on the examples it learned from
A program that memorises every example scores perfectly on them and may be useless on the next one. Memorising accidents instead of the pattern is called [[overfitting]]. The honest check uses examples kept hidden during training, called a [[test-set|test set]].
:::

- **Believing the model understands.** It found a number that fits. Give it an orange and it will still answer “ripe” or “not ripe”.
- **Using ML when a rule will do.** Whether a number is even, or how much tax is due, has an exact rule. Write the rule.
- **Trusting the labels.** If the person who labelled the mangoes was careless, the model learns the carelessness.

::: note What machine learning cannot do
It cannot recover information that is not in the data. It does not tell you *why* something happens, only what tends to go together. And it assumes the future resembles the examples, which stops being true, sometimes suddenly.
:::

## Try it yourself

```exercise
{"id":"cut","level":1,"q":"Softness is 1, 3, 6, 8 and the labels are not ripe, ripe, not ripe, ripe. The cut-off is 5. How many mistakes does the rule make?","answer":2,"tolerance":0.001,"slips":[{"value":1,"say":"Close. Check both sides of the cut-off: the ones it calls ripe, and the ones it calls not ripe."}],"hints":["The rule says ripe for every softness of 5 or more. Write down its four answers first.","Its answers are: no, no, yes, yes. Compare them with the labels one by one."],"solution":["Predictions: no, no, yes, yes.","Labels: no, yes, no, yes.","They differ for softness 3 and softness 6, so there are **2** mistakes."]}
```

```exercise
{"id":"best","level":2,"q":"Softness is 2, 3, 5, 6, 8, 9 and the labels are not ripe, not ripe, ripe, not ripe, ripe, ripe. What is the smallest number of mistakes that any cut-off can reach?","answer":1,"tolerance":0.001,"slips":[{"value":0,"say":"Look at the mangoes at 5 and 6. The softer one is the one that is *not* ripe. Can a single cut-off get both right?"},{"value":2,"say":"Try a cut-off of 4, and one of 7. Count again."}],"hints":["Try a cut-off in each gap: 4, then 5.5, then 7.","With 4, only the mango at 6 is wrong."],"solution":["Cut-off 4: ripe for 5, 6, 8, 9. Only 6 is wrong, so 1 mistake.","Cut-off 7: ripe for 8 and 9. Only 5 is wrong, also 1 mistake.","Zero is impossible: 5 is ripe and 6 is not, and a cut-off can only call the *softer* one ripe. The best is **1**."]}
```

```exercise
{"id":"tries","level":3,"q":"Your rule now has two settings: a cut-off for softness and one for smell. You try 21 values for each setting, in every combination. How many combinations must the program check?","answer":441,"tolerance":0.001,"slips":[{"value":42,"say":"That would be right if you tried them one after the other. But each softness cut-off can be combined with each smell cut-off."}],"hints":["For one fixed softness cut-off there are 21 smell cut-offs.","And there are 21 softness cut-offs."],"solution":["$21 \\times 21 = 441$. With ten settings it would be $21^{10}$, more than sixteen trillion. This is why trying everything does not scale, and why the next lessons look for a direction instead."]}
```

**A larger challenge.** Change the from-scratch program so the cut-offs it tries are the midpoints between neighbouring softness values. Why is it safe to skip everything in between?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does a machine learning program produce that an ordinary program is given?","options":[
  {"t":"The data","why":"Both kinds of program are given data."},
  {"t":"The rule","ok":true,"why":"You supply examples and answers. The settings of the rule come out."},
  {"t":"The computer’s operating instructions","why":"The learning program itself is still ordinary code that a person wrote."}]},
 {"id":"q2","q":"A shop has ten years of sales records and wants to predict how many umbrellas it will sell tomorrow. What kind of problem is this?","options":[
  {"t":"Classification","why":"Classification predicts a category. The number of umbrellas is a quantity."},
  {"t":"Unsupervised learning","why":"The past records include the true sales, so the examples do have answers."},
  {"t":"Reinforcement learning","why":"Nothing is acting and collecting rewards here. It is a prediction from past examples."},
  {"t":"Regression","ok":true,"why":"The answer is a number, and past examples come with that number attached."}]},
 {"id":"q3","q":"A model makes 0 mistakes on its training examples. What can you conclude?","options":[
  {"t":"Very little until you test it on examples it has not seen","ok":true,"why":"Memorising would also score zero mistakes. Only unseen examples can tell the two apart."},
  {"t":"It has learned the true rule","why":"It may have, or it may have memorised accidents of these examples."},
  {"t":"The labels must be wrong","why":"Zero training mistakes says nothing by itself about label quality."}]},
 {"id":"q4","q":"In the mango lab, why could the machine not always reach zero mistakes?","options":[
  {"t":"It did not search long enough","why":"It tried every cut-off that could make a difference."},
  {"t":"Softness alone does not fully decide ripeness","ok":true,"why":"Some soft mangoes are not ripe. The missing information is not in the feature, so no cut-off can recover it."},
  {"t":"Computers cannot reach zero error","why":"They can, when the feature separates the classes completely."}]}
]
```

## Summary

- Ordinary programs turn rules and data into answers. Machine learning turns data and answers into a rule.
- A model is a rule with adjustable settings. A loss is one number for how wrong it is. Learning is a search for settings with a low loss.
- What counts is [[generalization]]: doing well on examples it has never seen.

You searched by trying everything. That works for one setting. With a thousand settings there are too many combinations to try, and you need a sense of direction. That is the next lesson: [Gradient descent](#/learn/gradient-descent).

## Further reading

- [scikit-learn: decision trees](https://scikit-learn.org/stable/modules/tree.html), the official guide to the model used above.
- [Google’s Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course), a free second explanation of the same ground.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), a free textbook. Chapter 2 covers this lesson in more depth.
