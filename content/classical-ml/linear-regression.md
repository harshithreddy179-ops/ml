## What are we learning?

How to predict a number by fitting a straight line. You will do it three ways: by hand, by [[gradient-descent|gradient descent]], and with a formula that gives the exact answer.

It helps to have finished [Gradient descent](#/learn/gradient-descent) first.

After this lesson you can:

- explain what “the best line” means, without a formula,
- fit a line to three points by hand,
- train it with gradient descent, and judge it on data that it has not seen.

## Why does it matter?

[[linear-regression|Linear regression]] is the smallest model that has every part of a modern one: inputs, weights, a loss, gradients, training, evaluation. A neural network is many of these units stacked with a bend between the layers. Nothing you learn here is thrown away.

It is also useful as it is. Economists, doctors and engineers rely on it every day, partly because you can read what it learned.

## The idea in plain words

You have some dots on a chart. You want a line that passes as close to all of them as it can, so that when a new input arrives, you can read a prediction off the line.

A line has two settings. The [[weight]] $w$ is how steep it is. The [[bias]] $b$ is how high it starts. Learning means finding good values for those two numbers.

“As close as it can” needs a definition. For each dot, measure the vertical gap between the dot and the line. That gap is the [[residual]]. Square the gaps, average them, and make that average as small as possible.

::: analogy A stiff rod on springs
Imagine a rigid rod with a spring running straight up or down from it to each dot. Every spring pulls. The rod tilts and slides until all the pulls balance.

The energy stored in a spring grows with the *square* of its stretch, so the resting rod is the least-squares line. A dot far away stretches its spring a lot, which is why one distant point can tilt the whole rod.
:::

## See it happen

Every dot is an invented student: hours studied against exam score.

@lab regression {"dataset":"trend"}

Work through these:

1. **Fit it by hand** with the two sliders. Watch the dot travel across the loss surface.
2. Press **Reset**, then **Train**. See how it drops into the valley quickly, then crawls along the floor.
3. Raise the learning rate above the limit shown and train again.
4. Choose **One outlier** and drag the low point up. Watch how much the best line moves.
5. Turn on **Standardise x**. The long valley becomes round, and training takes far fewer steps.

## The mathematics

**The model.** For an input $x$, the prediction is

$$
\hat{y} = wx + b
$$

::: symbols
$x$ | x | the input, such as hours studied
$\hat{y}$ | y hat | the prediction
$w$ | w | the weight: how much the prediction rises when $x$ rises by 1
$b$ | b | the bias: what the line predicts for $x = 0$
:::

**The loss.** The [[mean-squared-error|mean squared error]] over $n$ examples is

$$
L(w, b) = \frac{1}{n}\sum_{i=1}^{n} \left(w x_i + b - y_i\right)^2
$$

::: symbols
$L(w,b)$ | L of w and b | the loss: one number for how badly this line fits
$x_i,\; y_i$ | x i, y i | the input and the true answer of example number $i$
$w x_i + b - y_i$ | prediction minus truth | the error for this example
$\frac{1}{n}\sum_{i=1}^{n}$ | one over n, times the sum | add up over all $n$ examples and divide by $n$: the average
:::

Why square? It makes every error positive, it punishes one large miss more than several small ones, and it is smooth, so it has a slope everywhere. There is a deeper reason too: if the noise around the line follows a bell curve, minimising squared error is the same as finding the line that makes the data most probable.

**The gradients.** The chain rule says: to differentiate something squared, bring down the 2, keep the inside, then multiply by the slope of the inside. The inside is $wx_i + b - y_i$. Its slope is $x_i$ with respect to $w$, and 1 with respect to $b$. So:

$$
\frac{\partial L}{\partial w} = \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)\,x_i
\qquad
\frac{\partial L}{\partial b} = \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)
$$

::: symbols
$\frac{\partial L}{\partial w}$ | the partial derivative of L by w | how fast the loss changes when only $w$ moves
$\hat{y}_i - y_i$ | y hat i minus y i | the error of example $i$
$(\hat{y}_i - y_i)\,x_i$ | the error times the input | the same error, counted more for points far to the right
:::

In words: the slope for $b$ is twice the average error. The slope for $w$ is the same, with each error weighted by its input, because points far to the right have more leverage on the tilt.

::: check Suppose every prediction is too low by 3. Which way does the bias go?
Up. Each error, prediction minus truth, is −3, so the slope for $b$ is $2 \times (-3) = -6$. Gradient descent *subtracts* the slope, and subtracting −6 makes $b$ larger. The line moves up, just as you would have moved it.
:::

**The exact answer.** At the bottom of the bowl both slopes are zero. Solving those two equations gives

$$
w^* = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}
\qquad
b^* = \bar{y} - w^*\bar{x}
$$

::: symbols
$w^*,\; b^*$ | w star, b star | the best values, the bottom of the bowl
$\bar{x},\; \bar{y}$ | x bar, y bar | the averages of the inputs and of the answers
$(x_i - \bar{x})(y_i - \bar{y})$ | the product of two distances | positive when a point lies above average in both, or below average in both
:::

where $\bar{x}$ and $\bar{y}$ are the averages. The second equation says that the best line always passes through the average point.

With many features, collect the inputs in a matrix $X$, with a column of ones for the bias. The same idea becomes the normal equations:

$$
X^\top X\,\theta = X^\top y
$$

::: symbols
$X$ | capital X | the table of inputs: one row for each example, one column for each feature, and a column of ones
$X^\top$ | X transpose | the same table with rows and columns swapped
$\theta$ | theta | all the weights and the bias, in one list
$y$ | y | the list of true answers
:::

::: note If an exact answer exists, why use gradient descent?
For linear regression you often would not. The formula becomes expensive with a very large number of features, but the main reason is that almost no other model has a formula. Gradient descent keeps working when the line becomes a network.
:::

## A worked example

Three points: $(1, 2)$, $(2, 3)$, $(3, 7)$. The averages are $\bar{x} = 2$ and $\bar{y} = 4$.

| x − 2 | y − 4 | Product | (x − 2)² |
|---|---|---|---|
| −1 | −2 | 2 | 1 |
| 0 | −1 | 0 | 0 |
| 1 | 3 | 3 | 1 |
| **Total** | | **5** | **2** |

So $w = 5/2 = 2.5$ and $b = 4 - 2.5 \times 2 = -1$. The line is $\hat{y} = 2.5x - 1$.

It predicts 1.5, 4 and 6.5. As true minus predicted, the residuals are 0.5, −1 and 0.5. They add up to zero, which always happens for a least-squares line with a bias. The loss is $(0.25 + 1 + 0.25)/3 = 0.5$.

## Build it from scratch

Only NumPy, and only for arithmetic on whole arrays at once.

```python Linear regression by gradient descent
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 3.0, 7.0])

w, b = 0.0, 0.0
learning_rate = 0.1

for step in range(1, 1001):
    error = (w * x + b) - y              # one error per example
    dw = 2 * np.mean(error * x)
    db = 2 * np.mean(error)
    w -= learning_rate * dw
    b -= learning_rate * db
    if step in (1, 10, 100, 1000):
        loss = np.mean((w * x + b - y) ** 2)
        print(f"step {step:4}: w = {w:.4f}, b = {b:.4f}, loss = {loss:.4f}")
```

```output
step    1: w = 1.9333, b = 0.8000, loss = 1.1585
step   10: w = 1.8932, b = 0.3793, loss = 0.7729
step  100: w = 2.4321, b = -0.8456, loss = 0.5034
step 1000: w = 2.5000, b = -1.0000, loss = 0.5000
```

::: lines
x = … y = | The three points of the worked example
w, b = … learning_rate = | Start with a flat line at height zero
error = | Prediction minus truth, for all three points at once
dw = … db = | The two slopes, exactly as in the formulas
w -= … b -= | One step downhill. Both slopes were worked out before either setting moved
if step in … print(f"step | Show four of the thousand steps
:::

It arrives at the answer we found by hand. Now the exact version, written so it works for any number of features:

```python The exact solution
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 3.0, 7.0])

X = np.column_stack([x, np.ones_like(x)])   # a column for w, a column of ones for b
theta, *_ = np.linalg.lstsq(X, y, rcond=None)
print("w, b =", theta.round(4))
```

```output
w, b = [ 2.5 -1. ]
```

::: lines
X = np.column_stack | Two columns side by side: the inputs, and ones
theta, *_ = np.linalg.lstsq | Finds the best weight and bias in one go. `*_` collects results that we do not need
print("w, b =" | The same line as by hand
:::

`lstsq` solves the least-squares problem without computing a matrix inverse, which is more accurate when features nearly repeat each other.

## The same thing with a library

A realistic workflow: make data, hide some of it, fit, and judge the model on the hidden part.

```python scikit-learn, with a held-out test set
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
hours = rng.uniform(0, 10, size=(200, 1))                    # 200 rows, 1 column
score = 20 + 7 * hours[:, 0] + rng.normal(0, 8, size=200)    # the truth, plus noise

X_train, X_test, y_train, y_test = train_test_split(hours, score, test_size=0.25, random_state=0)
model = LinearRegression().fit(X_train, y_train)
guess = model.predict(X_test)

print(f"learned: score = {model.coef_[0]:.2f} * hours + {model.intercept_:.2f}")
print(f"average error on unseen students: {mean_absolute_error(y_test, guess):.2f} marks")
print(f"R-squared on unseen students: {r2_score(y_test, guess):.3f}")
```

```output
learned: score = 6.62 * hours + 21.20
average error on unseen students: 7.10 marks
R-squared on unseen students: 0.868
```

::: lines
rng = … score = | 200 invented students. The truth is a start of 20 and 7 marks for each hour, plus a good deal of luck
X_train, X_test | Put a quarter of the students aside
model = … guess = | Learn from the others, then predict for those set aside
print(f"learned … print(f"R-squared | The line that was found, and how good it is for students it never saw
:::

We built the data with a slope of 7 and a start of 20, so we can see that the model recovered something close. With real data nobody hands you the truth, and that is why the hidden test set matters.

[Open this lesson’s notebook in Google Colab](https://colab.research.google.com/github/harshithreddy179-ops/ml/blob/main/notebooks/linear-regression.ipynb) to run all of the code without installing anything. It is optional and needs a Google account.

## Reading the numbers

- **[[mean-absolute-error|Mean absolute error]]** is the average miss in the original units. “Off by about 7 marks” is something anyone can judge.
- **[[mean-squared-error|Mean squared error]]** is what training minimises. Its units are squared, so compare it with other models and do not read it alone.
- **[[r-squared|R-squared]]** compares you with always guessing the average. Zero means no better. On new data it can be negative, which means worse.

## Common mistakes

::: mistake Reading a slope as a cause
$w = 7$ says that students who studied one hour more scored about 7 more *in this data*. It does not prove that making someone study an extra hour adds 7 marks. Perhaps keen students both study more and score more. Establishing causes needs experiments or careful extra assumptions.
:::

- **Predicting far outside the data.** If nobody studied more than 10 hours, the line’s answer for 40 hours is a fantasy. Here it is also above 100.
- **Not plotting.** A curve, a cluster and an [[outlier]] can all produce the same best line. Look at the residuals: if they show a pattern, the line is missing something.
- **Using raw features with very different ranges.** The loss surface becomes a narrow ravine and gradient descent crawls. [[feature-scaling|Scale the features]] first, and compute the mean and deviation from the training data only.

## Try it yourself

```exercise
{"id":"read","level":1,"q":"A line has the weight 4 and the bias 30. What does it predict for $x = 6$?","answer":54,"tolerance":0.001,"slips":[{"value":204,"say":"The bias is added at the end. It is not multiplied by the input."},{"value":24,"say":"Add the bias."}],"hints":["Weight times input, plus bias."],"solution":["$4 \\times 6 + 30 = 54$."]}
```

```exercise
{"id":"mse","level":2,"q":"A line predicts 3, 5 and 10. The true values are 4, 5 and 7. What is the mean squared error? Round to two decimals.","answer":3.33,"tolerance":0.006,"slips":[{"value":10,"say":"That is the total of the squares. Divide by the number of examples."},{"value":1.33,"say":"That is the mean absolute error. Square the errors first."}],"hints":["The errors are $3-4$, $5-5$ and $10-7$.","Square them: 1, 0 and 9. Then take the average."],"solution":["Errors: $-1, 0, 3$. Squares: $1, 0, 9$.","Average: $10/3 \\approx 3.33$. The single miss of 3 supplies 90% of it."]}
```

```exercise
{"id":"grad","level":3,"q":"Two points, $(1, 3)$ and $(2, 5)$. The model starts at $w = 0$, $b = 0$. What is $\\partial L / \\partial w$?","answer":-13,"tolerance":0.001,"slips":[{"value":13,"say":"Check the sign. The error is prediction minus truth, and the prediction is 0."},{"value":-8,"say":"That is the slope for b. For w, multiply each error by its x."},{"value":-26,"say":"Remember to divide by n, which is 2."}],"hints":["Both predictions are 0, so the errors are $-3$ and $-5$.","Multiply each error by its $x$, add them, then multiply by $2/n$."],"solution":["Errors: $-3$ and $-5$.","Weighted by $x$: $-3 \\times 1 + -5 \\times 2 = -13$.","Times $2/n = 1$: the slope is $-13$. It is negative, so gradient descent will raise $w$, which is right for these points."]}
```

**A larger challenge.** Change the from-scratch code to minimise *absolute* error. The slope of $|e|$ is $+1$ or $-1$ depending on the sign of $e$. Compare the two lines on data with one outlier.

## Check your understanding

```quiz
[
 {"id":"q1","q":"A fitted model is price = 50 × area + 200. What does the 50 mean?","options":[
  {"t":"Every house costs at least 50","why":"The starting value is 200, and even that is only the line’s value at zero area."},
  {"t":"The predicted price rises by 50 for each extra unit of area","ok":true,"why":"The weight is the change in the prediction per unit of the feature."},
  {"t":"Half of the variation in price is explained by area","why":"That describes R-squared, not the weight."}]},
 {"id":"q2","q":"Why does one far-away point affect a least-squares line so strongly?","options":[
  {"t":"Its error is squared, so reducing it is worth making many small errors slightly worse","ok":true,"why":"An error of 10 costs 100, as much as a hundred errors of 1."},
  {"t":"Gradient descent visits distant points first","why":"The exact formula gives the same line, and it has no visiting order."},
  {"t":"Outliers are always data entry mistakes","why":"Some are mistakes and some are the most interesting rows. Either way, that is not why the line moves."}]},
 {"id":"q3","q":"On unseen data your model has an R-squared of −0.4. What does that mean?","options":[
  {"t":"There is a bug, since R-squared cannot be negative","why":"It can, on data the model was not fitted to, because nothing guarantees it beats the average there."},
  {"t":"The feature and the target move in opposite directions","why":"That would show up as a negative weight. R-squared does not carry direction."},
  {"t":"Always predicting that data’s average would have had less squared error","ok":true,"why":"R-squared is 1 minus the ratio of your squared error to the average’s. Below zero, yours is larger."}]},
 {"id":"q4","q":"In the lab, why did standardising x let training finish in far fewer steps?","options":[
  {"t":"It removed noise from the data","why":"Standardising only shifts and rescales x. Every point keeps its error."},
  {"t":"It made the loss surface round, so one learning rate suits every direction","ok":true,"why":"In a long ravine, a rate safe for the steep direction is far too small for the shallow one."},
  {"t":"It gave the model extra parameters","why":"There are still only two parameters, w and b."}]}
]
```

## Summary

- The model is $\hat{y} = wx + b$. Learning means choosing $w$ and $b$ to minimise the mean squared error.
- The gradient for each parameter is an average of the errors, weighted by how much that parameter matters at each point.
- The loss is a bowl, so gradient descent cannot get stuck, and an exact formula also exists.
- Judge the model on data it has not seen, and look at the residuals before you trust it.

What comes next is classification: turning a line like this into a decision with a confidence attached. You can already try it in the [decision boundary field](#/playground/boundary).

## Further reading

- [scikit-learn: linear models](https://scikit-learn.org/stable/modules/linear_model.html), the official guide, including Ridge and Lasso.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chapter 3, for the statistics behind the line.
- [CS229 lecture notes, Stanford](https://cs229.stanford.edu/main_notes.pdf), for the probabilistic view of squared error.
