## What are we learning?

Why a model that is perfect on its training data can be useless, and why a model that is too simple is useless in a different way. These are **[[overfitting]]** and **[[underfitting]]**, and behind them stand **[[model-bias|bias]]** and **[[model-variance|variance]]**.

## Why does it matter?

Every setting that makes a model more flexible, such as degree, depth, or number of neurons, moves it along the same road from too simple to too eager. Knowing where you stand tells you what to do next. Guessing wrong wastes weeks.

## The idea in plain words

Data is a pattern plus noise. The model cannot tell which is which.

- Too stiff, and it misses the pattern. That is underfitting.
- Too flexible, and it learns the noise as well. That is overfitting.

::: analogy Two bad students
One learned a single rule and applies it to every question. The other memorised last year’s answers, including the misprints. Both fail the new exam, and they need opposite advice.
:::

## See it happen

Move **Degree** from 0 to 13 and watch the two numbers.

@lab overfit {"degree":3}

1. At degree 1 both errors are high. The model is too stiff.
2. At degree 13 the training error is almost zero, and the error on new points has exploded.
3. Keep degree 13 and add training points. The curve calms down. **More data cures overfitting. It does nothing for underfitting.**
4. Switch to **Thirty samples**, and compare degree 1 with degree 12.

## The mathematics

Suppose $y = f(x) + \varepsilon$, where the noise $\varepsilon$ has variance $\sigma^2$. Train on many different samples and average the squared error at one point $x$. It splits into exactly three parts:

$$
\mathbb{E}\big[(y-\hat f(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f(x)]-f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big(\hat f(x)\big)}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}
$$

- **Bias**: how far off the model is *on average*. In the laboratory, the distance from the orange average to the dashed truth.
- **Variance**: how much single fits disagree. The thickness of the bundle of blue curves.
- **Noise**: the part nobody can remove.

Flexibility lowers bias and raises variance. The best model has the lowest *sum*.

::: note A modern surprise
For very large neural networks the picture has a second chapter. Past the point where a model can fit every training point exactly, test error can fall again. This is called double descent. The three-part formula stays true. What changes is that variance does not have to keep growing with size.
:::

## A worked example

At some point $x$ the truth is 10. Three training samples lead to these predictions:

| Model | Predictions | Average | Bias² | Variance |
|---|---|---|---|---|
| Stiff | 6, 7, 5 | 6 | 16 | 0.67 |
| Flexible | 14, 5, 11 | 10 | 0 | 14 |

The stiff model is steadily wrong. The flexible one is right on average and wrong every single time. Their totals, 16.7 and 14, are close. Something in between would beat both.

## Build it from scratch

```python Training error always falls, validation error does not
import numpy as np

rng = np.random.default_rng(1)
truth = lambda x: np.sin(3 * x)
x = rng.uniform(-1, 1, 20);   y = truth(x) + rng.normal(0, 0.25, 20)
xv = rng.uniform(-1, 1, 500); yv = truth(xv) + rng.normal(0, 0.25, 500)

for degree in [1, 3, 5, 9, 14]:
    P = np.vander(x, degree + 1)                   # columns x^degree ... x, 1
    w, *_ = np.linalg.lstsq(P, y, rcond=None)
    train = np.mean((P @ w - y) ** 2)
    valid = np.mean((np.vander(xv, degree + 1) @ w - yv) ** 2)
    print(f"degree {degree:2}  train {train:.3f}  validation {valid:.3f}")
```

```output
degree  1  train 0.297  validation 0.231
degree  3  train 0.073  validation 0.098
degree  5  train 0.052  validation 0.113
degree  9  train 0.043  validation 0.255
degree 14  train 0.029  validation 576.027
```

The noise alone has variance $0.25^2 = 0.0625$. A training error far below that is not skill. It is memory.

## The same thing with a library

A **learning curve** answers the practical question: would more data help?

```python Would more data help?
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import learning_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

X, y = load_digits(return_X_y=True)
for name, model in [("naive Bayes, stiff", GaussianNB()), ("1 neighbour, flexible", KNeighborsClassifier(1))]:
    sizes, train, valid = learning_curve(model, X, y, train_sizes=[100, 400, 1400], cv=5, shuffle=True, random_state=0)
    print(name)
    for n, a, b in zip(sizes, train.mean(1), valid.mean(1)):
        print(f"  {n:5} rows  train {a:.3f}  validation {b:.3f}")
```

```output
naive Bayes, stiff
    100 rows  train 0.954  validation 0.630
    400 rows  train 0.903  validation 0.792
   1400 rows  train 0.873  validation 0.809
1 neighbour, flexible
    100 rows  train 1.000  validation 0.865
    400 rows  train 1.000  validation 0.933
   1400 rows  train 1.000  validation 0.964
```

For the stiff model the two columns close in on each other well below the other model. More rows will not lift them much; a better model would. For the flexible one there is a gap, and it closes as rows are added.

## Common mistakes

::: mistake Celebrating a low training error
It can always be made low. A model with enough freedom fits random labels perfectly. Only the error on rows it has not seen says anything.
:::

- **Collecting more data for a model that underfits.** Look at the learning curve first.
- **Calling any gap overfitting.** A small gap is normal. What matters is whether validation error is getting worse.
- **Mixing up two meanings of bias.** Here it is a systematic error of a model, not unfairness towards people, though one can cause the other.

| What you see | It is probably | Try |
|---|---|---|
| Both errors high | Underfitting | A more flexible model, better features, less penalty |
| Training low, validation high | Overfitting | More data, a simpler model, more penalty |
| Both low | A good fit | Check for leakage, then stop |

## Try it yourself

```exercise
{"id":"mse","q":"At one point a model has bias −3, variance 4, and the noise has variance 2. What is its expected squared error?","answer":15,"tolerance":0.001,"slips":[{"value":3,"say":"Bias enters squared."},{"value":13,"say":"Do not forget the noise."},{"value":-3,"say":"Square the bias first: it becomes 9."}],"hints":["bias² + variance + noise"],"solution":["$(-3)^2 + 4 + 2 = 15$"]}
```

```exercise
{"id":"advice","q":"Training error 2%, validation error 14%. Answer 1 for “use a more flexible model” or 2 for “add data or a penalty”.","answer":2,"tolerance":0.01,"slips":[{"value":1,"say":"It already fits the training data almost perfectly. More freedom would make the gap wider."}],"hints":["Which of the two errors is the problem?"],"solution":["2. The gap is large, so the model overfits."]}
```

## Check your understanding

```quiz
[
 {"id":"q1","q":"What happens to variance when you train the same flexible model on ten times as much data?","options":[
  {"t":"It falls","ok":true,"why":"Each fit depends less on individual points, so fits from different samples agree more."},
  {"t":"It rises","why":"More data ties the model down."},
  {"t":"It stays the same, only bias falls","why":"It is the other way round: bias is mostly fixed by the kind of model."}]},
 {"id":"q2","q":"A straight line is fitted to data that follows a curve. You triple the data. What do you get?","options":[
  {"t":"A good fit","why":"No line can follow a curve, however many points there are."},
  {"t":"Overfitting","why":"A line has only two numbers to adjust."},
  {"t":"Almost the same error","ok":true,"why":"The error is bias, and data does not remove bias."}]},
 {"id":"q3","q":"The noise has variance 4. Your validation error (mean squared error) is 1.5. What should you suspect?","options":[
  {"t":"An excellent model","why":"Nobody can predict the noise, so nobody can stay below 4 on fresh data for long."},
  {"t":"Leakage, or a very small validation set","ok":true,"why":"A score better than the noise allows is a reason to look for a mistake."},
  {"t":"Underfitting","why":"Underfitting would raise the error."}]}
]
```

## Summary

- Underfitting misses the pattern. Overfitting learns the noise.
- Expected error = bias² + variance + noise.
- Compare training and validation error to see which problem you have.
- More data helps against variance only.

## Further reading

- [Belkin and others, Reconciling modern machine-learning practice and the bias-variance trade-off](https://arxiv.org/abs/1812.11118), on double descent.
- [scikit-learn: Validation curves and learning curves](https://scikit-learn.org/stable/modules/learning_curve.html)
