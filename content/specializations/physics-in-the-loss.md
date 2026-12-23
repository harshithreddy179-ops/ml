## What are we learning?

How to teach a model a law of nature, so that it stays sensible even where there is no data.

After this lesson you can:

- explain what a differential equation says, without solving it,
- build a loss from two parts: fit the measurements, obey the law,
- tell when knowledge about the problem replaces data,
- say honestly when a classical method is the better choice.

## Why does it matter?

In science, data is often expensive. One measurement can cost a day in the laboratory, or a satellite. Nine points in place of nine million. But in return we know something that nobody knows about cat pictures: **laws**. Energy does not disappear. A pendulum follows an equation that is more than three hundred years old. It would be foolish to let a network guess what we already know. The field that combines both is called scientific machine learning. It is used for weather, materials, flows and medicines.

## The idea in plain words

An ordinary network learns: go through the points. Between and behind the points, it may do whatever it likes, and it does. Now we add a second wish: **at every moment, also where nobody has measured, you have to obey the law.** If the curve breaks the law somewhere, the loss goes up. No new measurement is necessary for this. We can check the law at any place, for free.

Such a network is called a [[pinn|physics-informed neural network]], PINN for short.

::: analogy The witness and the detective
A witness saw a car three times: at 9:00, 9:05 and 9:10. Where was it in between? Someone without any knowledge could imagine anything. The detective knows: cars drive on streets, and not faster than 200. So only one route remains. The three observations were few. The knowledge about cars did the rest.
:::

## See it happen

@lab spring

1. Fit the curve without the law, and look at the grey part, where nobody measured. Then switch the law on.
2. Lower the number of measurements to three. Is the law enough?
3. Give it a wrong stiffness. The curve is still smooth and beautiful. How would you notice the mistake?

## The mathematics

A weight on a spring, with a little friction. If it is far from the middle, the spring pulls it back. If it is fast, the friction slows it down. As an equation:

$$
x'' + c \, x' + k \, x = 0
$$

::: symbols
$x$ | x | how far the weight is from the middle, at a certain moment
$x'$ | x prime | how fast it moves: the slope of the curve
$x''$ | x two prime | how fast the speed changes: the bend of the curve
$c$ | c | the friction. The larger, the sooner it comes to rest
$k$ | k | the stiffness of the spring
:::

An equation like this, which connects a quantity with its own slope, is a [[differential-equation|differential equation]]. It does not say **where** the weight is. It says how it has to move on from any place. If we call the left side the **violation**, we can put it into the loss:

$$
L = \underbrace{\frac1n \sum_{i=1}^{n} \big( x(t_i) - x_i \big)^2}_{\text{fit the measurements}}
  + \lambda \underbrace{\frac1m \sum_{j=1}^{m} \big( x''(\tau_j) + c\,x'(\tau_j) + k\,x(\tau_j) \big)^2}_{\text{obey the law}}
$$

::: symbols
$x_i, t_i$ | x i and t i | what was measured, and when
$\tau_j$ | tau j | moments where nobody measured. We may choose as many as we like
$\lambda$ | lambda | how much the law counts compared with the measurements
:::

The slope and the bend come from the same [automatic calculation of derivatives](#/learn/backpropagation) that also trains the network. This time, though, we take the derivative by the **time**, and not by the weights.

::: check Why may we use a thousand moments for the law, if we have only nine measurements?
Because the law needs no measured value. We only ask: does your own curve obey the equation here? We can ask this anywhere.
:::

## A worked example

At some moment, the curve of a network has the value $x = 0.5$, the slope $x' = -1$ and the bend $x'' = -3.5$. The friction is $c = 0.4$ and the stiffness $k = 9$.

1. The spring demands: $k x = 9 \times 0.5 = 4.5$.
2. The friction adds: $c x' = 0.4 \times (-1) = -0.4$.
3. The violation: $-3.5 - 0.4 + 4.5 = 0.6$.
4. Squared, it adds 0.36 to the sum of the law.

To obey the law, the bend would have to be $-4.1$. So the training bends the curve a little more here, although there is no point anywhere near.

## Build it from scratch

A flexible curve of 40 small bells takes the place of the network. This makes everything a system of linear equations, and we get the best answer at once.

```python Nine points, with and without the law
import numpy as np

rng = np.random.default_rng(0)
FRICTION, STIFFNESS = 0.4, 9.0
def truth(t):
    w = np.sqrt(STIFFNESS - FRICTION**2 / 4)
    return np.exp(-FRICTION * t / 2) * (np.cos(w * t) + FRICTION / (2 * w) * np.sin(w * t))

t_seen = np.linspace(0, 2.5, 9)                       # nine measurements, only at the start
seen = truth(t_seen) + rng.normal(0, 0.03, 9)
t_all = np.linspace(0, 6, 241)

# The curve is a sum of 40 smooth bumps. We need their slope and curvature, too.
centres, width = np.linspace(-0.5, 6.5, 40), 0.35
def bumps(t):
    z = (t[:, None] - centres) / width
    b = np.exp(-z**2 / 2)
    return b, -z / width * b, (z**2 - 1) / width**2 * b

def solve(physics):
    b, _, _ = bumps(t_seen)
    rows, goals = [b, 0.01 * np.eye(40)], [seen, np.zeros(40)]
    if physics:
        p, dp, ddp = bumps(t_all)
        rows.append(physics * (ddp + FRICTION * dp + STIFFNESS * p))  # must be zero
        goals.append(np.zeros(len(t_all)))
    w = np.linalg.lstsq(np.vstack(rows), np.concatenate(goals), rcond=None)[0]
    return bumps(t_all)[0] @ w

inside = t_all <= 2.5
print("error             where we measured   in the future")
for name, physics in (("only the points", 0), ("points and physics", 0.05)):
    miss = abs(solve(physics) - truth(t_all))
    print(f"{name:19} {miss[inside].mean():10.3f} {miss[~inside].mean():15.3f}")
```

```output
error             where we measured   in the future
only the points          0.016           0.195
points and physics       0.008           0.010
```

::: lines
t_seen = np.linspace(0, 2.5, 9) | Nine measurements, all of them in the first 2.5 seconds. We ask about 6 seconds
return b, -z / width * b, (z**2 - 1) / width**2 * b | Each bell, its slope and its bend. For a bell, there is a formula for all three
rows, goals = [b, 0.01 * np.eye(40)], [seen, np.zeros(40)] | Wish 1: go through the points. And stay small where nothing is known
rows.append(physics * (ddp + FRICTION * dp + STIFFNESS * p)) | Wish 2: at 241 moments, the violation has to be zero
np.linalg.lstsq(np.vstack(rows), | All wishes together, as one least squares problem
:::

Where we measured, both are good. In the future, the curve without the law is off by 0.195, and the other one by 0.010. That is twenty times better, from the same nine points.

## The same thing with a library

Now with a real network, and a harder question: friction and stiffness are **unknown**. The network has to find them from the measurements.

```python A network that looks for the law
import numpy as np
import torch
from scipy.optimize import curve_fit
from torch import nn

torch.manual_seed(0)
friction, stiffness = 0.4, 9.0
w = (stiffness - friction**2 / 4) ** 0.5
def truth(t):
    return torch.exp(-friction * t / 2) * (
        torch.cos(w * t) + friction / (2 * w) * torch.sin(w * t))

t_seen = torch.linspace(0, 2.5, 25).unsqueeze(1)
seen = truth(t_seen) + 0.02 * torch.randn(25, 1)

net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
guess = nn.Parameter(torch.tensor([0.0, 5.0]))        # friction and stiffness are unknown
optimizer = torch.optim.Adam([{"params": net.parameters(), "lr": 0.003},
                              {"params": [guess], "lr": 0.02}])
for round_ in range(6001):
    t = (6 * torch.rand(64, 1)).requires_grad_()
    x = net(t)
    dx = torch.autograd.grad(x.sum(), t, create_graph=True)[0]
    ddx = torch.autograd.grad(dx.sum(), t, create_graph=True)[0]
    law = ddx + guess[0] * dx + guess[1] * x           # zero if the law holds
    loss = (net(t_seen) - seen).pow(2).mean() + 0.001 * law.pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if round_ % 2000 == 0:
        print(f"round {round_:5}: friction {guess[0].item():.2f}, stiffness {guess[1].item():.2f}")

def solution(t, friction, stiffness):
    w = (stiffness - friction**2 / 4) ** 0.5
    return np.exp(-friction * t / 2) * (np.cos(w * t) + friction / (2 * w) * np.sin(w * t))

best, _ = curve_fit(solution, t_seen[:, 0].numpy(), seen[:, 0].numpy(), p0=[0.1, 8.0])
print("classical fit of the known formula:", best.round(2))
```

```output
round     0: friction -0.02, stiffness 4.98
round  2000: friction 0.57, stiffness 8.80
round  4000: friction 0.57, stiffness 8.99
round  6000: friction 0.56, stiffness 9.06
classical fit of the known formula: [0.4  9.07]
```

::: lines
guess = nn.Parameter(torch.tensor([0.0, 5.0])) | The two unknown numbers. They are learned like weights
t = (6 * torch.rand(64, 1)).requires_grad_() | In each round, 64 new random moments for the law
dx = torch.autograd.grad(x.sum(), t, create_graph=True)[0] | The slope by the time. create_graph, because we want to take the derivative once more
law = ddx + guess[0] * dx + guess[1] * x | The violation
loss = (net(t_seen) - seen).pow(2).mean() + 0.001 * law.pow(2).mean() | Points plus law. The small number balances the two
best, _ = curve_fit(solution, | The classical way: we know the formula of the solution, and adjust only its two numbers
:::

Be honest with this result. The stiffness is right: 9.06 in place of 9. The friction is **not**: 0.56 in place of 0.4. More rounds do not repair it. The law is only a wish here, and the network makes a small compromise between both wishes. The classical method knows the formula and finds 0.40 and 9.07, in a fraction of a second.

So when is a PINN worth it?

| Situation | Better choice |
|---|---|
| A formula for the solution is known | Fit the formula |
| The equation is known, the start and all numbers as well | A classical solver. It is faster and more exact |
| Equation known, few and noisy measurements, some numbers missing, odd shapes | A PINN can be worth it. Compare it with a classical method |
| The same simulation a thousand times with small changes | A network that learns the results of the solver |
| No law known | An ordinary model |

## Common mistakes

::: mistake “It obeys the law, so it is right”
It obeys the law that **you** wrote down. If you forgot the wind, you get a smooth, convincing and wrong curve. Keep some measurements back, best of all late ones, and check with them.
:::

- **The two wishes are not balanced.** If the law counts too much, the network finds the easiest way to obey it: always zero, everywhere. This obeys the equation perfectly.
- **Fast wiggles.** Networks learn slow movements easily and fast ones badly. If your solution trembles a hundred times, this method will probably fail.
- **Not comparing with a classical solver.** Engineers have improved them for sixty years. They are a strong rival.

## Try it yourself

```exercise
{"id":"violation","level":1,"q":"The curve has x = 2, x′ = 1 and x″ = −9 at one moment. The friction is 0.5, the stiffness 4. How large is the violation?","answer":-0.5,"tolerance":0.01,"slips":[{"value":17.5,"say":"The bend is negative: −9."},{"value":-1,"say":"The friction adds 0.5 · 1."}],"hints":["$x'' + c\\,x' + k\\,x$"],"solution":["$-9 + 0.5 \\times 1 + 4 \\times 2 = -0.5$."]}
```

```exercise
{"id":"freefall","level":2,"q":"Another law: a ball falls with x″ = −10 (metres per second squared, no air). A network says x(t) = 20 − 4t². How large is the violation x″ + 10?","answer":2,"tolerance":0.01,"slips":[{"value":18,"say":"The second derivative of −4t² is −8, not +8."},{"value":6,"say":"The derivative of −4t² is −8t, and of this once more −8."}],"hints":["$x' = -8t$","$x'' = -8$"],"solution":["$-8 + 10 = 2$. The ball falls too slowly. With $-5t^2$, the violation would be zero."]}
```

```exercise
{"id":"period","level":3,"q":"A spring without friction swings with the angular speed √k (radians per second). For k = 9, how many full swings does the weight make in 6 seconds? Two decimal places.","answer":2.86,"tolerance":0.02,"slips":[{"value":18,"say":"That is the angle in radians. One full swing is 2π."},{"value":2.09,"say":"That is the time for one swing in seconds."}],"hints":["Angular speed: 3 radians per second.","In 6 seconds: 18 radians. Divide by $2\\pi$."],"solution":["$18 / 6.283 = 2.86$ swings. The nine measurements cover only the first 1.2 of them. The law had to know the rest."]}
```

**A larger challenge.** Exchange the law in the first program: a ball that falls, with $x'' + 10 = 0$. Three measurements at the beginning are enough. When does it hit the ground?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why is the curve with the law so much better in the future?","options":[
  {"t":"It has seen more measurements","why":"Both have the same nine."},
  {"t":"The law says at each moment how the movement has to go on","ok":true,"why":"Without data, the law is the only thing that holds the curve."},
  {"t":"It has more weights","why":"Both have the same 40 bells."}]},
 {"id":"q2","q":"Your PINN gives the answer “zero everywhere”, and the violation is perfect. What has happened?","options":[
  {"t":"The law counts far too much compared with the measurements","ok":true,"why":"Zero obeys this equation. Only the measurements forbid it, and nobody listened to them."},
  {"t":"The network is too large","why":"A smaller one could do the same."},
  {"t":"Everything is right, the weight stands still","why":"The measurements say something else."}]},
 {"id":"q3","q":"Equation, start and all numbers are known exactly. What do you use?","options":[
  {"t":"A PINN, it is more modern","why":"It would be slower and less exact here."},
  {"t":"Gradient boosting","why":"It does not know the law and cannot look into the future."},
  {"t":"A classical solver","ok":true,"why":"This is what they are made for. A network has to show first that it can do something they cannot."}]}
]
```

## Summary

- Laws can replace data. The loss gets a second part: how much does the curve break the law?
- The law can be checked anywhere, even where nobody measured.
- Slope and bend come from automatic differentiation.
- If a formula or a good solver exists, it is usually better. Always compare.

## Further reading

- Karniadakis and others, [Physics-informed machine learning](https://www.nature.com/articles/s42254-021-00314-5) (2021): an overview of the whole field
- Krishnapriyan and others, [Characterizing possible failure modes in physics-informed neural networks](https://arxiv.org/abs/2109.01050) (2021): where it goes wrong, and why
- SciPy, [solve_ivp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html): the classical rival, in one line
