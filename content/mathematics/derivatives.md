## What are we learning?

What a [[derivative]] is, how to find one with four rules, and why the chain rule is the engine of deep learning.

## Why does it matter?

Learning means changing a setting to make the loss smaller. The derivative answers the only question that matters at that moment: *if I nudge this setting up a little, does the loss rise or fall, and how fast?*

## The idea in plain words

You drive 60 km in one hour. Your average speed is 60 km/h. But what did the speedometer say at exactly 9:17? To find out, measure the distance over a minute, then a second, then a tenth of a second. The answers settle on one number. That number is the derivative of distance with respect to time.

::: idea Zoom in
Take any smooth curve and zoom in on one point. It looks straighter and straighter. The derivative is the slope of the straight line it turns into.
:::

## See it happen

Two points on a curve define a line. Shrink the gap between them.

@lab slope {"fn":"square"}

1. On $x^2$, visit $x = 0, 1, 2, 3$ and note the exact slope. What is the pattern?
2. On $e^x$, compare the slope with the height.
3. On $\max(0,x)$, stand on the corner. There the left and right slopes disagree, so no derivative exists.

## The mathematics

**The limit.** Slope between two points, as the gap shrinks to nothing:

$$
f'(x) = \lim_{h\to 0}\frac{f(x+h)-f(x)}{h}
$$

$\lim$ means *the value this settles on*. We never put $h=0$, which would be $0/0$. We ask where it is heading.

You also write $\dfrac{df}{dx}$ for $f'(x)$. Four rules cover almost everything:

| Rule | Function | Derivative |
|---|---|---|
| Power | $x^n$ | $n x^{n-1}$ |
| Sum | $f + g$ | $f' + g'$ |
| Product | $f\,g$ | $f'g + fg'$ |
| Chain | $f(g(x))$ | $f'(g(x))\,g'(x)$ |

And three functions worth knowing by heart: $(e^x)' = e^x$, $(\ln x)' = \tfrac1x$, and for the [[sigmoid]], $\sigma' = \sigma(1-\sigma)$.

**The [[chain-rule|chain rule]]** is the important one. If a small change passes through one machine that triples it and then another that doubles it, the total effect is six. **Rates multiply along a chain.**

$$
\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}
$$

A neural network is a long chain of simple functions. Backpropagation is this rule applied from the end to the beginning.

**The second derivative** $f''$ is the slope of the slope. Positive means the curve bends upwards like a bowl. At a minimum the first derivative is zero and the second is not negative.

## A worked example

Squared error for one example: $L(w) = (wx - y)^2$, with $x=3$, $y=10$, $w=2$.

Name the inside $u = wx - y = -4$. Then $L = u^2$.

$$
\frac{dL}{dw} = \frac{dL}{du}\cdot\frac{du}{dw} = 2u\cdot x = 2(-4)(3) = -24
$$

Negative, so raising $w$ lowers the loss. Check: at $w = 2$ the loss is 16. At $w = 2.01$ it is $(-3.97)^2 = 15.761$. That is a change of $-0.239$ for a step of $0.01$, close to $-24$ per unit.

## Build it from scratch

You can make numbers that carry their own derivative. Each operation follows its rule, and the chain rule happens by itself.

```python Automatic differentiation in 15 lines
import math

class Dual:
    """A value together with its derivative."""
    def __init__(self, value, slope=0.0):
        self.value, self.slope = value, slope
    def __add__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.value + other.value, self.slope + other.slope)
    def __mul__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.value * other.value, self.slope * other.value + self.value * other.slope)
    def exp(self):
        e = math.exp(self.value)
        return Dual(e, e * self.slope)

w = Dual(2.0, 1.0)          # slope 1: we differentiate with respect to w
u = w * 3 + (-10)
loss = u * u
print(loss.value, loss.slope)

y = (w * w).exp()           # derivative of e^(w^2) is 2w e^(w^2)
print(round(y.slope, 4), round(4 * math.exp(4), 4))
```

```output
16.0 -24.0
218.3926 218.3926
```

It agrees with the hand calculation. PyTorch uses the same idea, run backwards through the chain, because that is cheaper when there are millions of inputs and one loss.

## The same thing with a library

```python SymPy finds the formula
import sympy as sp

x, w, y = sp.symbols("x w y")
print(sp.diff(x**3 - 3*x, x))
print(sp.factor(sp.diff((w*x - y)**2, w)))
s = 1 / (1 + sp.exp(-x))
print(sp.simplify(sp.diff(s, x) - s * (1 - s)))
```

```output
3*x**2 - 3
2*x*(w*x - y)
0
```

The last line prints 0, which proves the sigmoid identity.

## Common mistakes

::: mistake Forgetting the inside
The derivative of $(3x+1)^2$ is not $2(3x+1)$. The inside changes three times as fast as $x$, so it is $2(3x+1)\cdot 3$.
:::

- **Choosing the smallest possible $h$.** In code, $h = 10^{-15}$ gives nonsense, because two nearly equal rounded numbers are subtracted. About $10^{-5}$ with the two-sided formula works well.
- **Thinking slope zero means minimum.** Maxima and flat passes have slope zero too.

## Try it yourself

```exercise
{"id":"poly","q":"What is the slope of $f(x) = 2x^3 - 5x + 1$ at $x = 2$?","answer":19,"tolerance":0.001,"slips":[{"value":7,"say":"That is the height, not the slope."},{"value":24,"say":"Do not forget the −5 from the middle term."}],"hints":["Use the power rule on each term.","$f'(x) = 6x^2 - 5$"],"solution":["$f'(x) = 6x^2 - 5$.","$6\\cdot4 - 5 = 19$."]}
```

```exercise
{"id":"sig","q":"The slope of the sigmoid is $\\sigma(1-\\sigma)$. What is the largest value it can have?","answer":0.25,"tolerance":0.001,"slips":[{"value":0.5,"say":"That is the value of σ where the slope is largest."},{"value":1,"say":"σ and 1 − σ cannot both be 1."}],"hints":["Where is the curve steepest?","At $x=0$, $\\sigma = 0.5$."],"solution":["At $\\sigma = 0.5$: $0.5 \\times 0.5 = 0.25$.","So each sigmoid layer shrinks a gradient to a quarter or less. Ten of them shrink it a million times. This is the vanishing gradient problem."]}
```

## Check your understanding

```quiz
[
 {"id":"q1","q":"$f'(3) = -2$. Moving from 3 to 3.1 changes $f$ by about","options":[
  {"t":"−2","why":"That would be for a step of 1, if the slope stayed the same."},
  {"t":"+0.2","why":"The slope is negative, so f falls."},
  {"t":"−0.2","ok":true,"why":"Slope times step: −2 × 0.1."}]},
 {"id":"q2","q":"What is the derivative of $e^{5x}$?","options":[
  {"t":"$5e^{5x}$","ok":true,"why":"The outside stays the same and the inside contributes 5."},
  {"t":"$e^{5x}$","why":"That misses the chain rule."},
  {"t":"$5x\\,e^{5x-1}$","why":"The power rule is for a variable base, not a variable exponent."}]},
 {"id":"q3","q":"Why do deep learning libraries care so much about the chain rule?","options":[
  {"t":"It makes the loss convex","why":"Nothing about the shape changes."},
  {"t":"A network is a chain of functions, and the rule gives the effect of early weights on the final loss","ok":true,"why":"Each link contributes one factor."},
  {"t":"It avoids having to compute the loss","why":"The loss is still computed first, in the forward pass."}]}
]
```

## Summary

- The derivative is the slope you see after zooming in all the way.
- Four rules and three functions cover most of machine learning.
- Along a chain, rates multiply.
- Check hand-made derivatives against a small measured step.

## Further reading

- [3Blue1Brown: Essence of calculus](https://www.3blue1brown.com/topics/calculus).
- [Baydin and others: Automatic differentiation in machine learning, a survey](https://arxiv.org/abs/1502.05767).
