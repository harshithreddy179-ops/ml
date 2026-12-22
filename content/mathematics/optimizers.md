## What are we learning?

Why nobody trains large models with plain [[gradient-descent|gradient descent]], and what they use instead: small batches, [[momentum]] and Adam.

After this lesson you can:

- explain why a rough gradient from a few examples is good enough,
- say what momentum and Adam add to a plain step,
- count the update steps of a training run.

## Why does it matter?

One honest gradient over a million examples costs a million predictions, for one small step. And in a long narrow valley, plain steps bounce from wall to wall. Both problems have simple cures, and every deep learning library ships them.

## The idea in plain words

**Small batches.** To guess an election you do not ask everyone. You ask a few hundred people. The gradient of 32 random examples is a rough estimate of the full one, and it costs a tiny fraction. Many rough steps beat one perfect step. This is [[sgd|stochastic gradient descent]], SGD.

**Momentum.** A heavy ball does not stop and think at every point. It keeps rolling. Bounces from side to side cancel out, and pushes along the valley add up.

**Adam.** Give every parameter its own step size: large where slopes have been small, small where they have been large.

::: analogy Reading a map in a shaking car
Each glance is blurred, but the blur differs every time. Average the last few glances and you see the road. Momentum is that average.
:::

## See it happen

Walk with **Plain** on the long valley, then change the method and walk again from the same place.

@lab hills {"hill":"valley","compare":true}

1. Plain steps with a learning rate of 0.2: zigzag. At 0.23 they fly off. The curvature is 9, so the limit is $2/9 \approx 0.22$.
2. At 0.05, compare plain steps with momentum. Same learning rate, about a third of the steps.
3. On **Saddle**, the start is slightly off the ridge. Who leaves first?
4. **Stochastic** never settles. Lower the learning rate and it wanders in a smaller circle.

## The mathematics

**SGD** on a batch $B$ of examples:

$$
\theta \leftarrow \theta - \eta\, g,\qquad g = \frac{1}{|B|}\sum_{i\in B}\nabla L_i(\theta)
$$

::: symbols
$B$ | the batch | a few examples, picked at random
$\|B\|$ | the size of B | how many there are
$\nabla L_i(\theta)$ | the gradient for example i | where this single example would like the parameters to go
$\sum_{i\in B}$ | sum over i in B | add this up for every example in the batch
$g$ | g | the average of those wishes
:::

On average $g$ is the true gradient. Its noise shrinks only like $1/\sqrt{|B|}$, so four times the work halves the noise. One pass over all the data is an **epoch**.

**Momentum** keeps a running sum $v$ of past gradients:

$$
v \leftarrow \beta v + g,\qquad \theta \leftarrow \theta - \eta\,v
$$

::: symbols
$v$ | v | the running sum, or the speed of the ball
$\beta$ | beta | how much of the old speed is kept, for example 0.9
:::

With $\beta = 0.9$ and a steady slope, $v$ grows to $1/(1-0.9) = 10$ times $g$. That is why momentum needs a smaller learning rate.

::: check Across a narrow valley the gradient flips between +5 and −5 with every step. What does momentum make of that?
The pushes cancel. In $v$, each −5 meets the +5 from the step before, so little is left of either, and the ball stops bouncing between the walls. Along the valley the pushes are small, but they always point the same way, so they add up.
:::

**Adam** averages the gradient ($m$) and its square ($s$), corrects both for having started at zero, and divides:

$$
m \leftarrow \beta_1 m + (1-\beta_1)g,\quad s \leftarrow \beta_2 s + (1-\beta_2)g^2,\quad \theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat s}+\epsilon}
$$

::: symbols
$m$ | m | a running average of the gradients: the direction
$s$ | s | a running average of their squares: the usual size
$\beta_1,\; \beta_2$ | beta one, beta two | how much of the old averages is kept, usually 0.9 and 0.999
$\hat m,\; \hat s$ | m hat, s hat | the same averages, corrected for having started at zero
$\epsilon$ | epsilon | a tiny number such as $10^{-8}$, so that nobody divides by zero
:::

where $\hat m = m/(1-\beta_1^t)$ and $\hat s = s/(1-\beta_2^t)$. Because of the division, the first step has a size of about $\eta$, however large the gradient is.

**Learning rate schedules** lower $\eta$ as training goes on, so the noise dies away. Large models usually also start with a short **warm-up** from near zero.

## A worked example

Momentum with $\beta = 0.9$, $\eta = 0.1$. The gradient is 2 at every step, and we start at $\theta = 0$.

| Step | v = 0.9 v + 2 | Move | θ |
|---|---|---|---|
| 1 | 2 | −0.2 | −0.2 |
| 2 | 3.8 | −0.38 | −0.58 |
| 3 | 5.42 | −0.542 | −1.122 |

Plain descent would be at $-0.6$. If the gradient had alternated between $+2$ and $-2$, $v$ would have been 2, −0.2, 1.82, and the zigzag would partly cancel.

## Build it from scratch

```python Three optimizers on the long valley
import numpy as np

def gradient(p):
    return np.array([0.6 * p[0], 9.0 * p[1]])

def run(kind, lr, steps=300):
    p, v, s = np.array([-3.6, 1.6]), np.zeros(2), np.zeros(2)
    for t in range(1, steps + 1):
        g = gradient(p)
        if kind == "plain":
            p = p - lr * g
        elif kind == "momentum":
            v = 0.85 * v + g
            p = p - lr * v
        elif kind == "adam":
            v = 0.9 * v + 0.1 * g
            s = 0.999 * s + 0.001 * g**2
            p = p - lr * (v / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
        if np.linalg.norm(p) < 0.05:
            return t
    return None

for kind, rates in [("plain", [0.05, 0.1, 0.2]), ("momentum", [0.02, 0.05]), ("adam", [0.1, 0.3])]:
    print(kind, {lr: run(kind, lr) for lr in rates})
```

```output
plain {0.05: 141, 0.1: 70, 0.2: 34}
momentum {0.02: 56, 0.05: 48}
adam {0.1: 85, 0.3: 55}
```

::: lines
def gradient(p): … return np.array | The slopes in a valley that is 15 times as steep across as along
def run( … p, v, s = | Everybody starts at the same place, with no speed yet
if kind == "plain": … p = p - lr * g | Straight down the slope
elif kind == "momentum": … p = p - lr * v | Keep 85% of the old speed, and add the new push
elif kind == "adam": … p = p - lr * (v | Two running averages, both corrected for their start at zero, and then the division
if np.linalg.norm(p) … return t | Close enough to the lowest point: report how many steps it took
for kind, rates in … print(kind | Every optimizer with several learning rates
:::

At a learning rate of 0.05 momentum is three times as fast. Yet plain descent, tuned to 0.2, beats them all on this small valley. Momentum and Adam earn their place when the valley is hundreds of times longer than it is wide, or when every gradient is noisy.

So compare the best of each, not one learning rate for all. An optimizer comparison that tunes only its favourite is worthless, and published papers have made that mistake.

## The same thing with a library

```python Mini-batches in scikit-learn
import numpy as np
from sklearn.linear_model import SGDRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(20_000, 3))
y = X @ [3.0, -2.0, 0.5] + 1.0 + rng.normal(0, 0.5, 20_000)

model = SGDRegressor(learning_rate="invscaling", eta0=0.01, random_state=0)
for epoch in range(1, 4):
    model.partial_fit(X, y)
    print(epoch, model.coef_.round(2), model.intercept_.round(2))
```

```output
1 [ 2.98 -1.99  0.5 ] [0.99]
2 [ 2.98 -1.99  0.5 ] [0.99]
3 [ 2.98 -2.    0.5 ] [0.99]
```

::: lines
rng = … y = | 20,000 invented examples. The true weights are 3, −2 and 0.5, and the true bias is 1. A little noise hides them
model = SGDRegressor | A linear model that learns from one example at a time. `eta0` is the first learning rate, and `invscaling` lowers it as training goes on
for epoch in … model.partial_fit | Each call is one pass through the data
print(epoch | The weights and the bias found so far
:::

One pass over the data is almost enough here, because each pass already contains 20,000 small steps.

## Common mistakes

::: mistake Not shuffling
If the file is sorted by class, each batch sees one class and the model swings from one to the other. Shuffle at the start of every epoch.
:::

- **Copying a learning rate from one optimizer to another.** 0.1 may suit SGD and wreck Adam, where 0.001 is the usual start.
- **Dropping weights with Adam and a plain L2 penalty.** The division distorts the penalty. AdamW subtracts the decay separately, and it is the usual choice for transformers.
- **Reading a noisy batch loss as failure.** Smooth it, and judge by the validation loss.

## Try it yourself

```exercise
{"id":"epoch","level":1,"q":"You have 1,000 training examples and a batch size of 50. How many update steps does one epoch have?","answer":20,"tolerance":0.001,"slips":[{"value":50,"say":"That is the number of examples in one batch."},{"value":1000,"say":"There is one update for each batch, not for each example."}],"hints":["One update for each batch. How many batches are there?"],"solution":["$1000 / 50 = 20$ batches, so 20 steps."]}
```

```exercise
{"id":"steps","level":2,"q":"You have 50,000 examples, a batch size of 128, and train for 3 epochs. The last batch of an epoch may be smaller. How many update steps is that?","answer":1173,"tolerance":0.5,"slips":[{"value":391,"say":"That is one epoch."},{"value":1171.875,"say":"Round up within each epoch: the last, smaller batch is still a step."},{"value":1172,"say":"Round up within each epoch, then multiply by 3."}],"hints":["50000 / 128 = 390.625.","391 steps per epoch."],"solution":["$\\lceil 50000/128\\rceil = 391$ steps per epoch.","$3\\times391 = 1173$."]}
```

```exercise
{"id":"terminal","level":3,"q":"With momentum $\\beta = 0.8$ and a constant gradient of 1, what value does $v$ approach?","answer":5,"tolerance":0.01,"slips":[{"value":0.8,"say":"Add up all the terms: 1 + 0.8 + 0.64 + ..."},{"value":10,"say":"That is for β = 0.9."}],"hints":["When it settles, $v = 0.8v + 1$.","Solve for v."],"solution":["$v = 0.8v + 1$ gives $0.2v = 1$, so $v = 5 = 1/(1-\\beta)$."]}
```

**A larger challenge.** In the notebook, make every gradient noisy by adding `rng.normal(0, 1, 2)`. Run each optimizer twenty times with its own best learning rate. Who ends up closest to the lowest point after 300 steps? Then halve the learning rate after every 100 steps, and compare again.

## Check your understanding

```quiz
[
 {"id":"q1","q":"You raise the batch size from 32 to 128. The noise in the gradient","options":[
  {"t":"falls to a quarter","why":"Noise shrinks with the square root of the batch size."},
  {"t":"halves","ok":true,"why":"Four times the examples, half the noise."},
  {"t":"stays the same","why":"Averaging more examples always steadies the estimate."}]},
 {"id":"q2","q":"What does momentum do in a narrow valley?","options":[
  {"t":"Sideways pushes cancel and forward pushes add up","ok":true,"why":"The running sum keeps what the gradients agree on."},
  {"t":"It makes the valley rounder","why":"The landscape does not change. Scaling the features does that."},
  {"t":"It finds the global minimum","why":"No optimizer promises that."}]},
 {"id":"q3","q":"Why does SGD with a fixed learning rate not settle exactly?","options":[
  {"t":"Rounding errors","why":"They are far smaller than the effect you see."},
  {"t":"The gradient is never zero for the whole dataset","why":"At the minimum the full gradient is zero."},
  {"t":"Each batch has a slightly different minimum, so the steps never agree","ok":true,"why":"A shrinking learning rate averages the disagreement away."}]}
]
```

## Summary

- Small batches trade precision for many more steps.
- Momentum averages recent gradients. Adam also scales each parameter separately.
- Compare optimizers only after tuning the learning rate for each.
- Shuffle, and lower the learning rate towards the end.

## Further reading

- [Why Momentum Really Works](https://distill.pub/2017/momentum/), interactive.
- [Kingma and Ba: Adam](https://arxiv.org/abs/1412.6980), and [Loshchilov and Hutter: AdamW](https://arxiv.org/abs/1711.05101).
- [Wilson and others: The marginal value of adaptive gradient methods](https://arxiv.org/abs/1705.08292), a careful dissent.
