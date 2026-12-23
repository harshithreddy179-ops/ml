## What are we learning?

How a network finds out which of its thousands of weights caused a mistake, and by how much. The method is called **[[backpropagation]]**, and it is nothing more than the [chain rule](#/learn/gradients), used from back to front.

After this lesson you can:

- draw a calculation as a [[computational-graph|computational graph]],
- pass the blame for an error backwards through it by hand,
- check a gradient by nudging a weight,
- write the training of a small network without any library.

## Why does it matter?

To train a network you need its [[gradient]]: for every weight, the answer to “if I raise you a little, does the loss go up or down, and how fast?” You could try it out, one weight at a time. For a network with a million weights that means a million runs through the network, for a single step. Backpropagation gets all the answers in **one** backward run that costs about as much as a few forward runs. Without it there would be no deep learning.

## The idea in plain words

The network has answered, and the answer is wrong. Now ask backwards, one station at a time: who gave you this number, and how much did it matter?

::: analogy The salty cake
A cake comes out too salty. The head baker does not taste every ingredient in the shop. They ask: who worked on the cake last? The decorator says, “I passed on what I was given, and I doubled whatever saltiness came in.” So the question goes one station back, with twice the weight. Station by station, the blame travels back to the person with the salt.
:::

That is backpropagation. Every station needs to know only two things:

- **how much blame arrives** from the station after it,
- **how strongly its own output reacts** to its own input.

Multiply the two, and pass the result on.

::: idea The rules for the most common stations
**Plus** passes the blame on unchanged. **Times** multiplies it by *the other* number. **ReLU** lets it through if the neuron is on, and stops it if the neuron is off. If a number was used **twice**, it gets blame from both sides, and the shares are added.
:::

## See it happen

Step forwards to calculate the loss. Then keep stepping: the blame runs back. Press any number to see its multiplication.

@lab blame

1. In **One neuron**, the prediction is very wrong, and still the blame of the weight is small. Look at the slope of tanh to see where it gets lost.
2. When all the blame is known, press **w + 0.01**. Backpropagation knew the answer before you tried it.
3. In **Two layers**, set the first weight to a negative value. The hidden neuron is off. What is the blame of the first weight now?
4. **One weight, used twice** collects two shares.

## The mathematics

The chain rule for two steps, from a number $a$ through $b$ to the loss $L$:

$$
\frac{\partial L}{\partial a} = \frac{\partial L}{\partial b}\cdot\frac{\partial b}{\partial a}
$$

::: symbols
$\frac{\partial L}{\partial a}$ | the partial derivative of L with respect to a | the blame of $a$: how fast the loss grows if only $a$ grows
$\frac{\partial L}{\partial b}$ | the same for b | the blame that arrives from the next station
$\frac{\partial b}{\partial a}$ | how b reacts to a | the slope of this one station
:::

If $a$ is used in several places, add up the products of all the paths.

For a whole layer $z = hW + b$, with the examples in rows, the same rules turn into three short lines. Write $\delta$ for the blame of $z$:

$$
\frac{\partial L}{\partial W} = h^\top \delta,\qquad \frac{\partial L}{\partial b} = \sum_{\text{rows}}\delta,\qquad \frac{\partial L}{\partial h} = \delta\, W^\top
$$

::: symbols
$h$ | h | what went into the layer, one row for each example
$W$ | W | the weights of the layer
$\delta$ | delta | the blame of the layer's sums, in the same shape as $z$
$h^\top\delta$ | h transpose times delta | input times blame, added up over all examples
$\delta W^\top$ | delta times W transpose | sends the blame back through the same weights that the values came through
:::

The last one continues to the layer before. Going through an activation function multiplies the blame, number by number, by the slope of that function. For tanh this slope is $1 - h^2$.

::: check A hidden neuron with ReLU is off for a certain example. What does this example teach the weights that lead into the neuron?
Nothing. The slope of ReLU is 0 when it is off, so the blame that arrives is multiplied by 0. If a neuron is off for *every* example, it can never learn again. That is called a dead ReLU.
:::

## A worked example

Input $x = 2$, weights $w_1 = 1$ and $w_2 = 3$, target $y = 4$. The network calculates $h = \text{ReLU}(w_1x)$ and $\hat y = w_2h$, and the loss is $(\hat y - y)^2$.

**Forwards:** $h = 2$, $\hat y = 6$, the difference is 2, and the loss is 4.

**Backwards:**

| Number | Blame that arrives | × own slope | = its blame |
|---|---|---|---|
| $\hat y$ | 1 | $2(\hat y - y) = 4$ | 4 |
| $w_2$ | 4 | $h = 2$ | 8 |
| $h$ | 4 | $w_2 = 3$ | 12 |
| $w_1$ | 12 | ReLU is on: 1, times $x = 2$ | 24 |

**Check by nudging:** with $w_1 = 1.01$ the prediction is 6.06 and the loss is $2.06^2 = 4.2436$. It grew by 0.2436 for a nudge of 0.01, so the slope is about 24. It fits.

Both weights have a positive blame, so a step downhill makes both smaller.

## Build it from scratch

A complete network with one hidden layer, trained on the puzzle that a single neuron cannot solve. First we test one gradient by nudging.

```python Backpropagation in NumPy
import numpy as np

rng = np.random.default_rng(1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)
W1, b1 = rng.normal(size=(2, 4)), np.zeros(4)
W2, b2 = rng.normal(size=(4, 1)), np.zeros(1)

def forward():
    h = np.tanh(X @ W1 + b1)
    p = 1 / (1 + np.exp(-(h @ W2 + b2)))
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return h, p, loss

def backward(h, p):
    blame2 = (p - y) / len(X)
    blame_h = blame2 @ W2.T
    blame1 = blame_h * (1 - h ** 2)
    return X.T @ blame1, blame1.sum(axis=0), h.T @ blame2, blame2.sum(axis=0)

h, p, loss = forward()
print("backpropagation says", round(backward(h, p)[0][0, 0], 5))
W1[0, 0] += 0.00001
print("nudging says        ", round((forward()[2] - loss) / 0.00001, 5))
W1[0, 0] -= 0.00001

for step in range(1001):
    h, p, loss = forward()
    if step in (0, 100, 300, 1000):
        print(f"step {step:4}  loss {loss:.4f}  answers", *p.ravel().round(2))
    for weight, slope in zip([W1, b1, W2, b2], backward(h, p)):
        weight -= 0.5 * slope
```

```output
backpropagation says -0.02928
nudging says         -0.02928
step    0  loss 0.6712  answers 0.5 0.66 0.46 0.55
step  100  loss 0.1231  answers 0.05 0.9 0.86 0.17
step  300  loss 0.0215  answers 0.01 0.98 0.98 0.03
step 1000  loss 0.0051  answers 0.0 0.99 0.99 0.01
```

::: lines
X = … y = | The four inputs, and the answers for EXACTLY ONE
W1, b1 = … W2, b2 = | Four hidden neurons and one output. The weights start at random, the biases at zero
def forward() … return h, p, loss | Forwards: hidden layer, output, log loss. Keep `h` and `p`, because the way back needs them
blame2 = | The blame of the output's sum. For a sigmoid with log loss it is simply prediction minus truth, here averaged over the four examples
blame_h = blame2 @ W2.T | Back through the weights of the second layer
blame1 = blame_h * | Back through tanh: times its slope, number by number
return X.T | Input times blame for the weights, and the sum of the blame for the biases
W1[0, 0] += 0.00001 … W1[0, 0] -= | Nudge one single weight, measure the loss again, and undo the nudge
for weight, slope in | One step downhill for all 17 numbers. `-=` changes each array in place
:::

Both methods agree. But nudging told us about 1 of 17 numbers, and needed a complete extra run for it. `backward` found all 17 at once.

## The same thing with a library

You will never have to write `backward` for a real network. PyTorch, which has [its own lessons next](#/learn/pytorch-tensors), records every calculation while it happens and then walks back through the record. This is called **[[autograd|automatic differentiation]]**. Here is the neuron from the laboratory:

```python PyTorch walks back for you
import torch

x, y = 2.0, 1.0
w = torch.tensor(-1.5, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

prediction = torch.tanh(w * x + b)
loss = (prediction - y) ** 2
loss.backward()

print("prediction", round(prediction.item(), 3), " loss", round(loss.item(), 3))
print("blame of w", round(w.grad.item(), 3), " blame of b", round(b.grad.item(), 3))
```

```output
prediction -0.964  loss 3.857
blame of w -0.555  blame of b -0.278
```

::: lines
w = torch.tensor … b = torch.tensor | `requires_grad=True` means: this is a weight, record everything that happens to it
prediction = … loss = | Ordinary arithmetic. PyTorch silently draws the graph
loss.backward() | One call: the whole walk back
w.grad | The blame ends up here. `.item()` turns it into an ordinary Python number
:::

The prediction is −0.96, the truth is 1, and yet the weight hears only a whisper: −0.56. The sum was −2, and there tanh is almost flat. In a deep network, many such whispers are multiplied with each other. That is the problem of the [next lesson](#/learn/training-deep-networks).

## Common mistakes

::: mistake “Backpropagation is the learning”
It only calculates the gradient. What to do with it is the job of the [optimizer](#/learn/optimizers): plain gradient descent, momentum or Adam.
:::

- **Changing weights while the blame is still on its way.** Calculate all gradients with the old weights, then change them all.
- **Forgetting to add the shares** when a number is used more than once.
- **Not checking home-made gradients.** A wrong gradient often still learns a little, so the mistake stays hidden. Nudge a few weights and compare.

## Try it yourself

```exercise
{"id":"times","level":1,"q":"A station calculates $c = a \\cdot b$ with $a = 5$ and $b = 3$. The blame that arrives at $c$ is 2. What is the blame of $a$?","answer":6,"tolerance":0.001,"slips":[{"value":10,"say":"That is the blame of $b$. For $a$, multiply by *the other* number."},{"value":2,"say":"Only a plus station passes the blame on unchanged."}],"hints":["If $a$ grows by 1, by how much does $c$ grow?"],"solution":["$c$ reacts to $a$ with the slope $b = 3$.","The blame is $2\\cdot3 = 6$."]}
```

```exercise
{"id":"chain","level":2,"q":"$h = \\text{ReLU}(w\\cdot x)$, $\\hat y = 2h$, loss $= (\\hat y - y)^2$. With $w = 0.5$, $x = 4$ and $y = 1$: what is the blame of $w$?","answer":48,"tolerance":0.01,"slips":[{"value":24,"say":"The slope of a square is twice the difference."},{"value":12,"say":"You stopped at $h$, or forgot to multiply by $x$."},{"value":6,"say":"That is only the blame of the prediction."}],"hints":["Forwards: $h = 2$, $\\hat y = 4$, and the difference is 3.","Backwards: $2\\cdot3 = 6$, then times 2, then times 1 because ReLU is on, then times $x$."],"solution":["The blame of $\\hat y$ is $2\\cdot3 = 6$. The blame of $h$ is $6\\cdot2 = 12$.","ReLU is on, so 12 passes through. Times $x = 4$: the blame of $w$ is 48."]}
```

```exercise
{"id":"twice","level":3,"q":"The same weight is used twice: $h = w x$ and $\\hat y = w h$, with loss $(\\hat y - y)^2$. For $w = 2$, $x = 3$ and $y = 10$, what is the blame of $w$?","answer":48,"tolerance":0.01,"slips":[{"value":24,"say":"That is the share of one use only. The weight was used twice, so add both shares."},{"value":12,"say":"That is how $\\hat y$ reacts to $w$. Multiply by the blame of $\\hat y$."}],"hints":["Forwards: $h = 6$, $\\hat y = 12$, difference 2, so the blame of $\\hat y$ is 4.","Direct use: $4\\cdot h = 24$. Through $h$: the blame of $h$ is $4\\cdot w = 8$, times $x$."],"solution":["The direct share is $4\\cdot6 = 24$.","The share through $h$ is $4\\cdot2\\cdot3 = 24$.","Together 48. Recurrent networks use the same weights at every step, so there the shares of all steps are added."]}
```

**A larger challenge.** In the notebook, add a second hidden layer to the NumPy network. You need one more matrix, one more bias, and two more lines in `backward`. Check the gradient of one weight in *each* matrix by nudging before you train.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does a plus station do with the blame that arrives?","options":[
  {"t":"It splits it in half between its two inputs","why":"Each input moves the sum by the full amount, so each gets the full blame."},
  {"t":"It passes it on unchanged to both inputs","ok":true,"why":"If either input grows by 1, the sum grows by 1. The slope is 1 on both sides."},
  {"t":"It gives it to the larger input","why":"The size of the inputs plays no part in a sum's slope."}]},
 {"id":"q2","q":"Why does the forward run have to come first?","options":[
  {"t":"Because the slopes on the way back depend on the values from the way forward","ok":true,"why":"The slope of a product is the other number, and whether a ReLU is on depends on its sum. This is why training needs much more memory than predicting."},
  {"t":"It does not, the order is a habit","why":"Without the values nobody knows the slopes."},
  {"t":"Because the loss function needs a sigmoid","why":"Any loss with a slope will do."}]},
 {"id":"q3","q":"A network has 1,000,000 weights. You want the whole gradient. Roughly what does nudging cost, compared with backpropagation?","options":[
  {"t":"The same","why":"Nudging needs one run for every single weight."},
  {"t":"About 1,000 times as much","why":"It is worse than that: count the runs."},
  {"t":"Several hundred thousand times as much","ok":true,"why":"A million forward runs against one forward and one backward run, which together cost about as much as a few forward runs."}]}
]
```

## Summary

- Every calculation is a graph. Values run forwards, blame runs backwards.
- At each station: blame that arrives, times the station's own slope.
- Used twice means two shares, added.
- One backward run gives the gradient for all weights.
- Test home-made gradients by nudging.

## Further reading

- Rumelhart, Hinton and Williams, [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0) (1986), the paper that made it famous.
- [CS231n: Backpropagation, intuitions](https://cs231n.github.io/optimization-2/) from Stanford.
- [Micrograd](https://github.com/karpathy/micrograd), a complete automatic differentiation library in about a hundred lines.
