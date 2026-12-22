## What are we learning?

How a program improves a setting when it cannot try every value. The method is called [[gradient-descent|gradient descent]], and it trains nearly every neural network in use today.

You need to be comfortable with a graph and with basic algebra. Everything about slopes is explained here.

After this lesson you can:

- explain gradient descent to a friend with nothing but a hill in fog,
- calculate a few steps by hand,
- tell from the way the loss moves whether the steps are too small or too large.

## Why does it matter?

In the [first lesson](#/learn/what-is-machine-learning) you found the best cut-off by trying all of them. Suppose instead a model has 1,000 settings, and you try just 10 values for each. That is $10^{1000}$ combinations. There are roughly $10^{80}$ atoms in the observable universe.

Trying everything is over. You need a way to ask, from where you stand, *which way is better?*

## The idea in plain words

::: analogy A hill in fog
You are standing on a hill in thick fog and want to reach the lowest point. You cannot see the valley. But you can feel, under your feet, which way the ground slopes.

So you take a small step downhill. Then you feel the slope again, and take another. When the ground is level, you stop.
:::

Translate each part:

- Your **position** is the current value of the model’s [[parameter]].
- Your **height** is the [[loss]], how wrong the model is there.
- The **slope** under your feet is the [[derivative]].
- The **size of your step** is set by the [[learning-rate|learning rate]].

The analogy is weaker in one place. A person on a hill moves in two directions. A model may have millions of parameters, so it moves in millions of directions at once. The rule does not change.

## See it happen

Drag the ball anywhere, then take one step at a time. The arrow shows where the next step will land.

@lab descent {"curve":"bowl"}

Try these in order:

1. On the bowl, set the learning rate to 0.05. It crawls.
2. Set it to 1.9. It overshoots to the other side every time, yet still settles.
3. Set it to 2.1. Each step lands higher than the last. This is [[divergence]].
4. Switch to **Two valleys** and start from different sides.

## The mathematics

**Slope.** Take two nearby points on a curve. The slope is the rise divided by the run:

$$
\text{slope} \approx \frac{f(x+h) - f(x)}{h}
$$

::: symbols
$f(x)$ | f of x | the height of the curve at the place $x$
$h$ | h | a small distance to the right
$\approx$ | is about | not exact yet, because the two points are still a little apart
:::

Shrink the gap $h$ towards zero and this settles on the exact slope at one point. That is the derivative, written $f'(x)$. For $f(x) = x^2$ it can be worked out completely:

$$
\frac{(x+h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h \ \longrightarrow\ 2x
$$

::: symbols
$(x+h)^2$ | x plus h, squared | multiplied out, this is $x^2 + 2xh + h^2$, and the two $x^2$ cancel
$\longrightarrow$ | goes to | when $h$ shrinks to nothing, only $2x$ is left
:::

So at $x = 3$ the slope is 6: moving a tiny amount right raises the height six times as much. At $x = 0$ the slope is 0, and that is the bottom.

**The update.** A positive slope means the ground rises to the right, so go left. A negative slope means go right. Both cases are covered by *subtracting* the slope:

$$
x \leftarrow x - \eta \, f'(x)
$$

::: symbols
$\leftarrow$ | becomes | work out the right side first, then give the result the name on the left. In Python this is a plain `=`
$\eta$ | eta | the learning rate
$f'(x)$ | f prime of x | the slope at the place where you stand
:::

The Greek letter $\eta$, “eta”, is the learning rate. Notice that steps shrink by themselves as the ground levels out, because the slope is part of the step.

::: check The slope under your feet is −3 and the learning rate is 0.1. Which way do you go, and how far?
To the right, by 0.3. The rule says $x - 0.1 \times (-3) = x + 0.3$. A negative slope means that the ground falls towards the right, and subtracting a negative number sends you there.
:::

**Many parameters.** With parameters $\theta_1, \theta_2, \dots$ there is one slope for each, found by wiggling that parameter while holding the others still. These are called partial derivatives. The full list of them is the [[gradient]], $\nabla L$. The rule keeps the same shape:

$$
\theta \leftarrow \theta - \eta \, \nabla L(\theta)
$$

::: symbols
$\theta$ | theta | all the parameters of the model, in one list
$\nabla L(\theta)$ | the gradient of L at theta | one slope for each parameter
:::

**Why exactly 2?** In the lab, the bowl is $f(x) = \tfrac12x^2 + 0.4$, with slope $x$. One step gives

$$
x_{\text{new}} = x - \eta x = (1-\eta)\,x
$$

Every step multiplies the position by $(1-\eta)$. The ball closes in on 0 when that factor is between $-1$ and $1$, meaning $0 < \eta < 2$. Beyond 2, each step makes the distance larger. For any bowl the limit is 2 divided by how sharply it curves. That is why a learning rate that suits one problem can explode on another.

## A worked example

Minimise $f(x) = x^2$ from $x = 4$ with $\eta = 0.25$. The slope is $2x$.

| Step | x | Slope 2x | Move −0.25 × slope | New x | Height |
|---|---|---|---|---|---|
| 1 | 4 | 8 | −2 | 2 | 4 |
| 2 | 2 | 4 | −1 | 1 | 1 |
| 3 | 1 | 2 | −0.5 | 0.5 | 0.25 |

The position halves each time. It gets as close to 0 as you like without ever landing exactly on it, so in practice you stop when the slope is small enough.

## Build it from scratch

```python Gradient descent on one variable
def f(x):
    return x**2

def slope(x):
    return 2 * x

x = 4.0
learning_rate = 0.25

for step in range(1, 7):
    x = x - learning_rate * slope(x)
    print(f"step {step}: x = {x:.4f}, height = {f(x):.6f}")
```

```output
step 1: x = 2.0000, height = 4.000000
step 2: x = 1.0000, height = 1.000000
step 3: x = 0.5000, height = 0.250000
step 4: x = 0.2500, height = 0.062500
step 5: x = 0.1250, height = 0.015625
step 6: x = 0.0625, height = 0.003906
```

::: lines
def f(x): … return 2 * x | The curve and its slope
x = 4.0 … learning_rate = | Where we start, and how large the steps are
for step in range(1, 7): … print(f"step | Six times: work out the slope here, step the other way, and show the place and its height
:::

When you derive a slope by hand, check it. Measure the height slightly to each side and compare:

```python Checking a slope numerically
def numeric_slope(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

def g(x):
    return 0.09*x**4 - 0.9*x**2 + 0.35*x + 3.6

def g_slope(x):
    return 0.36*x**3 - 1.8*x + 0.35

for x in [-2.0, 0.5, 3.0]:
    print(f"x = {x:4}: by hand {g_slope(x):8.5f}, measured {numeric_slope(g, x):8.5f}")
```

```output
x = -2.0: by hand  1.07000, measured  1.07000
x =  0.5: by hand -0.50500, measured -0.50500
x =  3.0: by hand  4.67000, measured  4.67000
```

::: lines
def numeric_slope … return (f(x + h) | Measure the height slightly to the right and slightly to the left, and divide the difference by the distance between them
def g(x): … return 0.36*x**3 | A curve with two valleys, and its slope, worked out by hand
for x in … print(f"x = | Compare both at three places. `:8.5f` means eight characters wide with five decimals
:::

This is called gradient checking. It catches most mistakes in hand-written derivatives, and it will save you hours when you build a neural network.

## The same thing with a library

SciPy has well-tested optimisers. They choose their own step sizes, using an estimate of the curvature as well as the slope.

```python Letting SciPy do it, from two starting points
import numpy as np
from scipy.optimize import minimize

def g(x):
    return 0.09*x[0]**4 - 0.9*x[0]**2 + 0.35*x[0] + 3.6

def g_slope(x):
    return np.array([0.36*x[0]**3 - 1.8*x[0] + 0.35])

for start in [3.5, -3.5]:
    result = minimize(g, x0=[start], jac=g_slope, method="BFGS")
    print(f"from {start:4}: x = {result.x[0]:.3f}, height = {result.fun:.3f}")
```

```output
from  3.5: x = 2.132, height = 2.115
from -3.5: x = -2.328, height = 0.551
```

::: lines
def g(x): … return np.array([0.36 | The same curve. SciPy always hands over a list of parameters, so `x[0]` is the first and only one
for start in … result = minimize | `x0` is the starting point and `jac` the slope. BFGS is a method that also learns the curvature on its way
print(f"from | `result.x` is the place it found, `result.fun` the height there
:::

Same function, same optimiser, two different answers. A better optimiser does not remove the problem of [[local-minimum|local minima]]. It still only knows the ground it has walked on.

## Do local minima ruin everything?

Less often than you might fear.

Some losses are [[convex]], which means bowl-shaped everywhere. Any low point is then the lowest point. Linear regression and logistic regression are both like this.

Neural networks are not convex. In practice, large ones usually reach a low loss anyway. Why this works as well as it does is still an active research question, so be wary of anyone who gives you a one-line answer.

## Common mistakes

::: mistake Adding the slope instead of subtracting it
The gradient points *uphill*. If your loss climbs from the very first step even with a tiny learning rate, check this sign first.
:::

- **Treating a high loss as a coding error.** Try a learning rate ten times smaller before you rewrite anything.
- **Assuming a level loss means success.** On the **Plateau** curve the ball can stop far from the bottom, because the ground is nearly flat there.
- **Changing the learning rate by small amounts.** Search in factors: 0.001, 0.01, 0.1. Useful values can differ by orders of magnitude.

## Try it yourself

```exercise
{"id":"by-hand","level":1,"q":"Let $f(x) = x^2$, so the slope is $2x$. Start at $x = 5$ with a learning rate of 0.1. Where are you after one step?","answer":4,"tolerance":0.001,"slips":[{"value":6,"say":"Subtract the move. The slope is positive, so downhill is to the left."},{"value":1,"say":"That is the size of the move. Take it away from 5."}],"hints":["The slope at 5 is 10.","5 − 0.1 × 10"],"solution":["The slope at 5 is $2 \\times 5 = 10$.","$5 - 0.1 \\times 10 = 4$."]}
```

```exercise
{"id":"one-step","level":2,"q":"Let $f(x) = x^2 - 6x$, so the slope is $2x - 6$. Start at $x = 1$ with a learning rate of 0.5. Where are you after one step?","answer":3,"tolerance":0.001,"slips":[{"value":-1,"say":"You went uphill. The rule subtracts the slope, and here the slope is negative."},{"value":-3,"say":"You are close. Subtract the move from where you started, x = 1."}],"hints":["Work out the slope at $x = 1$ first.","The slope is $2 \\times 1 - 6 = -4$. Now apply $x - \\eta \\times \\text{slope}$."],"solution":["Slope at 1: $2(1) - 6 = -4$.","New position: $1 - 0.5 \\times (-4) = 1 + 2 = 3$.","The slope at 3 is $2(3)-6 = 0$, so one step landed exactly on the minimum. That happens only when the learning rate matches the curvature perfectly."]}
```

```exercise
{"id":"limit","level":3,"q":"For $f(x) = 5x^2$ the slope is $10x$. Above what learning rate does gradient descent diverge?","answer":0.2,"tolerance":0.0005,"slips":[{"value":2,"say":"2 is the limit for the lab’s bowl, whose slope is x. This bowl curves ten times as sharply."},{"value":0.1,"say":"At 0.1 the factor is 0, so one step lands exactly at the bottom. How much further can you go?"}],"hints":["Write one step as a multiplication: $x_{new} = (1 - 10\\eta)x$.","It diverges when $1 - 10\\eta$ goes below $-1$."],"solution":["One step gives $x_{new} = x - \\eta \\cdot 10x = (1 - 10\\eta)x$.","The distance grows when $1 - 10\\eta < -1$, which means $\\eta > 0.2$."]}
```

**A larger challenge.** Run the lab’s two-valley function from 50 starting points between −4 and 4, and plot which valley each one reaches. Where is the boundary, and what is the slope there?

## Check your understanding

```quiz
[
 {"id":"q1","q":"At the current position the slope of the loss is $-3$. Which way does gradient descent move the parameter?","options":[
  {"t":"It increases the parameter","ok":true,"why":"Subtracting a negative number adds. The ground falls to the right, so it goes right."},
  {"t":"It decreases the parameter","why":"That would be uphill. A negative slope means the loss falls as the parameter grows."},
  {"t":"It does not move, because the slope is below zero","why":"It stops when the slope is near zero, not when it is negative."}]},
 {"id":"q2","q":"Your loss reads 12, 45, 210, 1,300. What should you try first?","options":[
  {"t":"Train for longer","why":"It is getting worse at a growing rate. More steps will make it larger."},
  {"t":"Collect more data","why":"More data does not fix steps that overshoot."},
  {"t":"Lower the learning rate","ok":true,"why":"A loss that grows faster and faster is the usual sign of steps that are too large."}]},
 {"id":"q3","q":"Why do the steps get smaller near the bottom of a bowl, even with a fixed learning rate?","options":[
  {"t":"The algorithm lowers the learning rate automatically","why":"Plain gradient descent never changes it. Some other optimisers adapt their steps."},
  {"t":"The step is the learning rate times the slope, and the slope shrinks","ok":true,"why":"The slope goes to zero at the bottom, so the product does too."},
  {"t":"Rounding errors slow it down","why":"Rounding matters only at scales far smaller than these."}]},
 {"id":"q4","q":"What does it mean for a loss to be convex?","options":[
  {"t":"It can never be zero","why":"A convex loss can be zero. Convexity is about shape, not height."},
  {"t":"It has many local minima","why":"That is the opposite. Several separate valleys make a function non-convex."},
  {"t":"Any local minimum is also a global minimum","ok":true,"why":"The shape is a bowl, so there is no wrong valley to be trapped in."}]}
]
```

## Summary

- The derivative tells you which way is uphill, and how steeply. Step the other way.
- The learning rate is the setting that most often decides whether training works. Too small crawls, too large explodes.
- For a bowl, the largest safe learning rate is 2 divided by the curvature.
- Gradient descent finds *a* low place, not necessarily the lowest.

Next you will put this to work on a real model with two parameters: [Linear regression](#/learn/linear-regression).

## Further reading

- [3Blue1Brown: Gradient descent, how neural networks learn](https://www.3blue1brown.com/lessons/gradient-descent), a beautifully animated second explanation.
- [Why Momentum Really Works](https://distill.pub/2017/momentum/), an interactive article that continues from the learning-rate limit above.
- [scipy.optimize.minimize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html), the official reference.
