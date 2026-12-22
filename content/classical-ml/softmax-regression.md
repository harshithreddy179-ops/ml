## What are we learning?

How to choose between more than two classes, and get a probability for each. The tool is **[[softmax]]**. You will use it to read handwriting.

After this lesson you can:

- turn several scores into probabilities,
- say what cross-entropy charges for,
- train a model that tells three kinds of penguin apart.

## Why does it matter?

Softmax is the last step of nearly every classifier in use, and of every language model. When a chatbot picks its next word, it is running softmax over tens of thousands of classes.

## The idea in plain words

Give each class its own set of weights. Each set produces a score for the input. The scores can be any numbers, so turn them into shares that add up to 1. Bigger score, bigger share.

::: analogy Slices of a pie
Every candidate gets a slice whose size depends on their score compared with all the others. If one slice grows, the others must shrink. There is always exactly one pie.
:::

Because the slices always fill the pie, softmax cannot say “none of these”. Show it a drawing of a cat and it will still name a digit.

## See it happen

Draw a digit. The model has ten sets of 64 weights and nothing else.

@lab digits {}

1. The small picture shows which ink spoke for the winner, and which spoke against it.
2. Draw something that is not a digit. Read the probabilities. They still add up to 100%.

## The mathematics

With weights $w_k$ and $b_k$ for class $k$, the score is $z_k = w_k^\top x+b_k$, and

$$
\hat p_k=\frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

::: symbols
$z_k$ | z k | the score of class $k$, any number
$e^{z_k}$ | e to the z k | makes every score positive and stretches the differences between them
$\sum_{j=1}^{K} e^{z_j}$ | sum over all K classes | the whole pie
$\hat p_k$ | p hat k | the slice that class $k$ gets
:::

Only differences between scores matter. Add 5 to every score and the factor $e^5$ cancels.

With two classes, softmax *is* the sigmoid of the difference:

$$
\frac{e^{z_1}}{e^{z_1}+e^{z_2}}=\frac{1}{1+e^{-(z_1-z_2)}}
$$

To see it, divide the top and the bottom of the left side by $e^{z_1}$.

The loss is minus the logarithm of the probability given to the correct class. It is called **[[cross-entropy|cross-entropy]]**:

$$
L=-\ln\hat p_{\text{true}}
$$

::: symbols
$\hat p_{\text{true}}$ | p hat true | the probability that the model gave to the correct class. The others do not appear, but they decide how much is left for it
$-\ln$ | minus the logarithm of | 0 for a probability of 1, and larger and larger as the probability falls towards 0
:::

and its gradient is, once more, error times input:

$$
\frac{\partial L}{\partial w_k} = \big(\hat p_k-\mathbf 1[k=\text{true}]\big)\,x
$$

::: symbols
$w_k$ | w k | the weights that belong to class $k$
$\mathbf 1[k=\text{true}]$ | one if k is the true class | 1 for the correct class and 0 for every other
:::

The weights of the correct class are pulled towards the input. All others are pushed away, in proportion to how much they were believed.

::: note Two other ways to handle many classes
**One against the rest** trains one yes-or-no model per class and takes the most confident. **One against one** trains a model for every pair and lets them vote. Support vector machines are usually used this way.
:::

## A worked example

Scores 2, 1 and 0.

$$
e^2 = 7.39,\quad e^1=2.72,\quad e^0=1,\quad\text{sum}=11.11
$$

Shares: 0.67, 0.24 and 0.09. If the true class is the second, the loss is $-\ln 0.24 = 1.41$. Had the model known nothing and said one third each, it would have paid $\ln 3=1.10$. Being wrong and fairly sure is worse than knowing nothing.

::: check Add 100 to each of the three scores. What are the probabilities now?
Exactly the same. The factor $e^{100}$ appears above and below the line and cancels. Softmax sees only how far the scores lie apart. The program below uses this: it takes the largest score away first, so that no number becomes too big.
:::

## Build it from scratch

```python Softmax regression on three kinds of penguin
import numpy as np
import pandas as pd

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv").dropna()
X = df[["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]].to_numpy()
X = (X - X.mean(0)) / X.std(0)
names, y = np.unique(df["species"], return_inverse=True)
one_hot = np.eye(3)[y]

def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)        # same answer, and no overflow
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

W, b = np.zeros((3, 3)), np.zeros(3)
for step in range(1001):
    P = softmax(X @ W.T + b)
    if step in (0, 10, 100, 1000):
        print(f"step {step:4}  loss {-np.log(P[np.arange(len(y)), y]).mean():.4f}  accuracy {(P.argmax(1) == y).mean():.3f}")
    W -= 0.5 * (P - one_hot).T @ X / len(y)
    b -= 0.5 * (P - one_hot).mean(0)

print(names)
print(softmax(np.array([[2.0, 1.0, 0.0]])).round(2))
```

```output
step    0  loss 1.0986  accuracy 0.438
step   10  loss 0.2622  accuracy 0.943
step  100  loss 0.0830  accuracy 0.982
step 1000  loss 0.0358  accuracy 0.991
['Adelie' 'Chinstrap' 'Gentoo']
[[0.67 0.24 0.09]]
```

::: lines
X = df[[ … X = (X | Three measurements for each bird, brought to the same scale
names, y = … one_hot = | The species become the numbers 0, 1 and 2, and then rows such as 0, 1, 0
def softmax … return E | The formula, for many birds at once
W, b = | One row of weights and one bias for each species
P = softmax(X @ | A score for every bird and every species, turned into probabilities
if step in … print(f"step | The average cross-entropy. `P[np.arange(len(y)), y]` picks, for each bird, the probability of its true species
W -= … b -= | Error times input, as in the formula
print(names) … print(softmax( | The three scores of the worked example
:::

At step 0 the loss is $\ln 3 = 1.0986$. Subtracting the largest score first is not cosmetic: $e^{1000}$ is too large for a computer, while $e^0$ is not.

## The same thing with a library

```python Ten classes, 64 pixels
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
A, B, a, b = train_test_split(X / 16, y, test_size=0.25, stratify=y, random_state=0)
model = LogisticRegression(max_iter=1000).fit(A, a)      # several classes: softmax, automatically
print("weights", model.coef_.shape, " test accuracy", round(model.score(B, b), 3))

P = model.predict_proba(B)
unsure = P.max(1).argmin()
print("least sure about a picture of a", b[unsure])
print(P[unsure].round(2))
```

```output
weights (10, 64)  test accuracy 0.969
least sure about a picture of a 9
[0.   0.13 0.   0.07 0.01 0.22 0.   0.04 0.19 0.32]
```

::: lines
X, y = load_digits | 1,797 pictures of 8 by 8 pixels, each with a grey value from 0 to 16
A, B, a, b = | Divide by 16, so that all values lie between 0 and 1, then split
model = | The same model as above, with ten classes and a better optimizer
print("weights" | Ten rows of 64 weights: one small picture for each digit
P = … unsure = | `P.max(1)` says how sure the model is of each picture. `argmin` finds the one where that is lowest
print("least sure … print(P[unsure] | It is a 9. The model gives 0.32 to the 9 and 0.22 to the 5
:::

## Common mistakes

::: mistake Applying softmax twice
Many library losses expect raw scores and apply softmax themselves. Give them probabilities and training still runs, only badly. In PyTorch, `CrossEntropyLoss` wants raw scores, called [[logits]].
:::

- **Using softmax when several labels can be true.** A film can be a comedy *and* a romance. Use one sigmoid per label.
- **Believing a high probability means “I know this”.** It means “more than the others I was shown”.
- **Reading single weights.** You can add the same vector to every class’s weights without changing any prediction. Only comparisons between classes mean something.

## Try it yourself

```exercise
{"id":"equal","level":1,"q":"Four classes have the scores 7, 7, 7 and 7. What probability does softmax give the first?","answer":0.25,"tolerance":0.001,"slips":[{"value":7,"say":"Probabilities cannot exceed 1."},{"value":1,"say":"All four are equal, and they share 1."}],"hints":["Only differences matter, and there are none."],"solution":["All four get the same share: $1/4 = 0.25$."]}
```

```exercise
{"id":"params","level":2,"q":"A softmax model has 20 features and 5 classes, with one constant per class. How many numbers does it learn?","answer":105,"tolerance":0.01,"slips":[{"value":100,"say":"Add one constant for each class."},{"value":25,"say":"Every class has its own weight for every feature."}],"hints":["20 × 5 weights, and 5 constants"],"solution":["100 + 5 = 105"]}
```

```exercise
{"id":"logs","level":3,"q":"Three classes have the scores $\\ln 1$, $\\ln 2$ and $\\ln 5$. What probability does softmax give the third?","answer":0.625,"tolerance":0.001,"slips":[{"value":5,"say":"That is $e$ to its score. Divide by the sum over all three."},{"value":0.699,"say":"Do not divide the scores themselves. First raise $e$ to each of them."}],"hints":["$e^{\\ln 5}$ is simply 5.","The pie has the size 1 + 2 + 5."],"solution":["The powers are 1, 2 and 5, so the pie has the size 8.","$5/8 = 0.625$. If the third class is the true one, the loss is $-\\ln 0.625 = 0.47$."]}
```

**A larger challenge.** In the notebook, draw the ten rows of weights as pictures: `plt.imshow(model.coef_[k].reshape(8, 8))`. Which digits do you recognise? Which pixels speak *against* a zero, and why just those?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You add 100 to every score before softmax. What happens?","options":[
  {"t":"Nothing","ok":true,"why":"The factor e¹⁰⁰ appears above and below the line and cancels."},
  {"t":"The largest class gets nearly all the probability","why":"That happens when you multiply the scores."},
  {"t":"All become equal","why":"The differences have not changed."}]},
 {"id":"q2","q":"A photo app should tag beach, sunset and people, possibly all at once. What should the last layer be?","options":[
  {"t":"Softmax over the tags","why":"It forces the tags to compete for one total of 1."},
  {"t":"Three separate sigmoids","ok":true,"why":"Each tag is its own yes-or-no question."},
  {"t":"The largest score only","why":"That allows a single tag."}]},
 {"id":"q3","q":"The model gives the true class a probability of 0.8. What is the cross-entropy loss?","options":[
  {"t":"0.2","why":"It is a logarithm, not a difference."},
  {"t":"$-\\ln 0.2\\approx1.61$","why":"This uses the probability of being wrong."},
  {"t":"$-\\ln 0.8\\approx0.22$","ok":true,"why":"Only the probability of the true class counts."}]}
]
```

## Summary

- One score per class. Softmax turns scores into shares of one whole.
- Cross-entropy is minus the logarithm of the share given to the truth.
- The gradient is again error times input.
- Softmax cannot answer “none of these”.

## Further reading

- [Dive into Deep Learning: Softmax regression](https://d2l.ai/chapter_linear-classification/softmax-regression.html)
- [scikit-learn: Multiclass classification](https://scikit-learn.org/stable/modules/multiclass.html)
