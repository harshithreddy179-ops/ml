## What are we learning?

What happens to slopes when a function has many inputs: partial derivatives, the [[gradient]], and the two tables called Jacobian and Hessian.

After this lesson you can:

- find a partial derivative by treating every other input as a constant,
- say what the direction and the length of a gradient mean,
- calculate the two slopes from which a line learns.

## Why does it matter?

A model has many settings, so its loss is a landscape with many directions. The gradient collects one slope per setting into a single arrow, and that arrow is the only thing training ever follows.

## The idea in plain words

On a hillside, “how steep is it?” has no single answer. It depends on which way you face. But two measurements are enough: the slope walking due east, and the slope walking due north. From those you can work out the slope in *every* direction, and which direction is steepest.

::: analogy A mixing desk
A sound engineer turns one knob a little and listens, puts it back, and turns the next one. Each knob’s effect, with all others held still, is a partial derivative. The list of all of them is the gradient.
:::

## See it happen

This is a map seen from above. Lines join points of equal height. Drag the point. Orange points uphill, green downhill, and the dotted legs are the two partial derivatives.

@lab hills {"hill":"bowl","compare":false}

1. The arrow always crosses the lines at a right angle.
2. Where the lines are close together, the arrow is long.
3. On **Long valley**, the downhill arrow does not point at the bottom. This is why training can be slow.
4. On **Saddle**, find the point in the middle where the gradient is zero and yet it is no minimum.

## The mathematics

**[[partial-derivative|Partial derivative]].** Differentiate for one variable and treat the others as constants. For $f(x,y) = x^2y + 3y$:

$$
\frac{\partial f}{\partial x} = 2xy,\qquad \frac{\partial f}{\partial y} = x^2 + 3
$$

::: symbols
$f(x,y)$ | f of x and y | the height of a landscape at the place $(x, y)$
$\frac{\partial f}{\partial x}$ | the partial derivative of f by x | the slope when only $x$ moves and $y$ stands still
$\partial$ | a round d | a reminder that there are other inputs as well
:::

Why $2xy$? Hold $y$ still, say at 5. Then the function is $5x^2 + 15$. Its slope is $10x$, and that is $2 \cdot x \cdot 5$.

**Gradient.** All of them in one vector:

$$
\nabla f = \left[\frac{\partial f}{\partial x},\ \frac{\partial f}{\partial y}\right]
$$

::: symbols
$\nabla f$ | nabla f, or “grad f” | the gradient: the list of all partial derivatives. Drawn as an arrow, it points straight uphill
:::

**Why is it the steepest way up?** The slope in a direction $u$ of length 1 is $\nabla f\cdot u$. From the lesson on [vectors](#/learn/vectors), a dot product with a fixed-length arrow is largest when both point the same way.

::: check At some place the gradient is $[2, 0]$. How steep is it when you walk in the direction $[0, 1]$?
Not at all: $[2, 0]\cdot[0, 1] = 0$. You are walking along a contour line, where the height stays the same. That is why the gradient always crosses the contour lines at a right angle.
:::

**Chain rule, many paths.** If $L$ depends on $u$ and $v$, and both depend on $w$, add the effects of both paths:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial u}\frac{\partial u}{\partial w} + \frac{\partial L}{\partial v}\frac{\partial v}{\partial w}
$$

::: symbols
$w$ | w | the setting where both paths begin
$u,\; v$ | u and v | two values in the middle. Both depend on $w$, and the loss $L$ depends on both
$\frac{\partial L}{\partial u}\frac{\partial u}{\partial w}$ | the first path | the effect of $w$ on $u$, times the effect of $u$ on the loss
:::

Along a path, multiply. Across paths, add. That is all of backpropagation.

**[[jacobian|Jacobian]].** When a function has several *outputs* as well, there is one row of slopes for each output. It is the matrix that best imitates the function near a point.

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}
$$

::: symbols
$J_{ij}$ | J, row i, column j | how fast output number $i$ changes when only input number $j$ moves
$f_i$ | f i | output number $i$
$x_j$ | x j | input number $j$
:::

**[[hessian|Hessian]].** The table of second derivatives of a function with one output, $H_{ij} = \dfrac{\partial^2 f}{\partial x_i\,\partial x_j}$. It describes curvature. Its eigenvalues tell you the shape where the gradient is zero:

- all positive: a bowl, so a local minimum
- all negative: a hilltop
- mixed signs: a saddle

A function whose Hessian never has a negative eigenvalue anywhere is [[convex]].

## A worked example

A line $\hat y = wx + b$ and two points, $(1, 3)$ and $(2, 5)$. Start at $w = 0, b = 0$, with mean squared error.

Errors $\hat y - y$ are $-3$ and $-5$.

$$
\frac{\partial L}{\partial w} = \tfrac22\big[(-3)(1) + (-5)(2)\big] = -13,\qquad \frac{\partial L}{\partial b} = \tfrac22\big[-3-5\big] = -8
$$

::: symbols
$\tfrac22$ | two over two | the 2 that comes from differentiating a square, divided by the 2 examples
$(-3)(1)$ | error times input | the first example: its error is −3 and its $x$ is 1
$(-5)(2)$ | error times input | the second example: its error is −5 and its $x$ is 2
:::

$\nabla L = [-13, -8]$, so both should rise, and $w$ matters more. One step with $\eta = 0.1$ gives $w = 1.3$, $b = 0.8$. The loss falls from 17 to $\tfrac12\big[(-0.9)^2 + (-1.6)^2\big] = 1.685$.

## Build it from scratch

```python A gradient by measurement, checked against calculus
def loss(params):
    w, b = params
    data = [(1, 3), (2, 5)]
    return sum((w * x + b - y) ** 2 for x, y in data) / len(data)

def numeric_gradient(f, point, h=1e-5):
    out = []
    for i in range(len(point)):
        up, down = list(point), list(point)
        up[i] += h
        down[i] -= h
        out.append((f(up) - f(down)) / (2 * h))
    return out

print(loss([0, 0]), [round(g, 4) for g in numeric_gradient(loss, [0, 0])])

p = [0.0, 0.0]
for step in range(2000):
    g = numeric_gradient(loss, p)
    p = [v - 0.1 * s for v, s in zip(p, g)]
print([round(v, 3) for v in p], round(loss(p), 6))
```

```output
17.0 [-13.0, -8.0]
[2.0, 1.0] 0.0
```

::: lines
def loss(params): … return sum( | The mean squared error of the line, for any `w` and `b`
def numeric_gradient … out.append | For one parameter after the other: nudge it up, nudge it down, measure the loss both times, and divide the difference by the distance. All the others stay where they are
print(loss([0, 0]) | The same −13 and −8 as by hand
p = [0.0, 0.0] … p = [v - 0.1 | 2,000 steps downhill. First all slopes are measured, then all parameters move together
print([round(v, 3) | It arrives at a weight of 2 and a bias of 1
:::

It finds $w=2, b=1$, the line through both points. Measuring needs two evaluations of the loss *per parameter*. For a million parameters that is hopeless, which is why backpropagation, which gets them all in one backward pass, made deep learning possible.

## The same thing with a library

```python Curvature decides the learning rate
import numpy as np

X = np.array([[1.0, 1.0], [2.0, 1.0]])        # x and a column of ones
y = np.array([3.0, 5.0])
n = len(y)

w = np.zeros(2)
print("gradient", 2 / n * X.T @ (X @ w - y))

H = 2 / n * X.T @ X
values = np.linalg.eigvalsh(H)
print("Hessian\n", H)
print("eigenvalues", values.round(4))
print("largest safe learning rate", round(2 / values[-1], 4))
print("condition number", round(values[-1] / values[0], 1))
```

```output
gradient [-13.  -8.]
Hessian
 [[5. 3.]
 [3. 2.]]
eigenvalues [0.1459 6.8541]
largest safe learning rate 0.2918
condition number 47.0
```

::: lines
X = … y = | The same two points as a table. The column of ones belongs to `b`
print("gradient" | `X @ w - y` holds the errors. `X.T @` multiplies them by the inputs and adds them up
H = … values = | The Hessian of this loss, and its eigenvalues
print("largest safe | 2 divided by the strongest curvature
print("condition number" | The strongest curvature divided by the weakest
:::

All eigenvalues are positive, so this is a bowl. The steepest direction limits the learning rate, the flattest decides how long you wait, and their ratio is the [[condition-number|condition number]]. Scaling features brings it down.

## Common mistakes

::: mistake Updating one parameter, then computing the next slope from the new value
The gradient belongs to one point. Compute all partial derivatives first, then move all parameters together.
:::

- **Adding along a path or multiplying across paths.** Multiply along, add across.
- **Believing a zero gradient means finished.** In high dimensions, saddles are far more common than poor minima.
- **Getting shapes wrong.** The gradient of a loss always has exactly the shape of the parameter it belongs to. If it does not, there is a bug.

## Try it yourself

```exercise
{"id":"hold","level":1,"q":"$f(x, y) = x^2 + 5y$. What is $\\partial f/\\partial x$ at $x = 3$, $y = 2$?","answer":6,"tolerance":0.001,"slips":[{"value":11,"say":"The 5y does not change while y stands still, so its slope is 0."},{"value":19,"say":"That is the height at this place."}],"hints":["Treat y as a fixed number. What is the slope of a constant?","$\\partial f/\\partial x = 2x$"],"solution":["While $y$ stands still, $5y$ is a constant and drops out.","$\\partial f/\\partial x = 2x = 6$."]}
```

```exercise
{"id":"partial","level":2,"q":"$f(x,y) = 3x^2y - y^2$. What is $\\partial f/\\partial y$ at $x=2, y=1$?","answer":10,"tolerance":0.001,"slips":[{"value":12,"say":"That is ∂f/∂x at this point, or 3x² without the second term. Remember −2y."},{"value":11,"say":"That is the value of f. "}],"hints":["Treat x as a constant.","$\\partial f/\\partial y = 3x^2 - 2y$"],"solution":["$3\\cdot4 - 2\\cdot1 = 10$."]}
```

```exercise
{"id":"steep","level":3,"q":"At some point $\\nabla f = [3, 4]$. What is the slope in the steepest direction?","answer":5,"tolerance":0.001,"slips":[{"value":7,"say":"Combine the two like the sides of a right triangle."},{"value":4,"say":"That is the slope along y only. A mixture of both directions is steeper."}],"hints":["The steepest slope is the length of the gradient.","$\\sqrt{9+16}$"],"solution":["$\\lVert\\nabla f\\rVert = \\sqrt{3^2+4^2} = 5$, in the direction $[0.6, 0.8]$."]}
```

**A larger challenge.** In the notebook, draw the contour lines of $f(x,y) = x^2y + 3y$ with `plt.contour`, and the gradient as small arrows on a grid with `plt.quiver`. Do the arrows cross the lines at right angles? If they seem not to, try `ax.set_aspect("equal")`, and explain why that helps.

## Check your understanding

```quiz
[
 {"id":"q1","q":"At a point the gradient is zero and the Hessian has eigenvalues 4 and −1. You are at","options":[
  {"t":"a minimum","why":"Along one direction the ground falls away."},
  {"t":"a saddle","ok":true,"why":"Up in one direction, down in another."},
  {"t":"a maximum","why":"Both eigenvalues would have to be negative."}]},
 {"id":"q2","q":"Which way does $-\\nabla L$ point?","options":[
  {"t":"Straight at the lowest point of the landscape","why":"Only in a perfectly round bowl. It is a local instruction."},
  {"t":"Along the contour line","why":"Along a contour the height does not change."},
  {"t":"In the direction in which the loss falls fastest right here","ok":true,"why":"And only right here. A step later the answer may differ."}]},
 {"id":"q3","q":"A layer has 100 inputs and 20 outputs. What is the shape of its Jacobian?","options":[
  {"t":"$20 \\times 100$","ok":true,"why":"One row per output, one column per input."},
  {"t":"$100 \\times 100$","why":"That would be a Hessian for 100 inputs and one output."},
  {"t":"$120$ numbers","why":"There is a slope for every pair of input and output."}]}
]
```

## Summary

- A partial derivative wiggles one input and holds the others still.
- The gradient points uphill, at right angles to the contours. Its length is the steepness.
- Multiply along paths, add across them.
- The Hessian’s eigenvalues describe curvature, and through it the safe learning rate.

## Further reading

- [The matrix calculus you need for deep learning](https://explained.ai/matrix-calculus/), by Terence Parr and Jeremy Howard.
- [Dauphin and others: Identifying and attacking the saddle point problem](https://arxiv.org/abs/1406.2572).
