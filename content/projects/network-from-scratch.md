## The problem

Libraries hide everything. That is comfortable until something goes wrong. In this project you build a complete neural network with NumPy only: no PyTorch, no automatic gradients. It learns to read handwritten digits.

The second half matters even more. A network with a mistake in it often **still learns**, only a little worse, and nobody notices. You will write the test that finds such mistakes, and then you will hide one on purpose to see how well it hides.

## What you need

[One neuron](#/learn/one-neuron), [layers and activations](#/learn/layers-and-activations), [backpropagation](#/learn/backpropagation) and [training deep networks](#/learn/training-deep-networks). About three hours.

## The data

1,797 real handwritten digits that come with scikit-learn. Each is a tiny picture of 8 × 8 pixels, so 64 numbers from 0 to 16, and a label from 0 to 9. You divide by 16, so that all inputs lie between 0 and 1.

## What you will have at the end

About 40 lines of your own that contain everything: starting values, forward pass, loss, backpropagation and training. Networks of any depth that read around 97% of new digits correctly. And a gradient check that you can use for the rest of your life.

## Step by step

1. **Starting values.** For each layer make a table of random weights and a row of zeros for the biases. The spread of the weights is $\sqrt{2/n}$, where $n$ is the number of inputs of the layer.
2. **Forward.** Multiply, add the bias, apply ReLU. The last layer gets softmax instead. Keep the output of *every* layer, because you need them all on the way back.
3. **Look before you train.** The ten probabilities of each picture must add up to 1. The loss of an untrained network must be near $\ln 10 \approx 2.3$, because it guesses among ten digits.
4. **Backward.** Start with the blame at the end, then walk to the front, one layer at a time.
5. **Check your gradients.** Do this *before* you train. Change one single weight a tiny bit, measure how the loss changes, and compare with what your `backward` says. Repeat it for many weights.
6. **Learn 20 pictures by heart.** A correct network can do that easily. If yours cannot, do not go on.
7. **Train** on 1,257 pictures and measure on the other 540. Compare no hidden layer, one, two and four.
8. **Sabotage.** Leave out the step in `backward` that switches off the blame of silent neurons. Train again. What does the score say? What does the gradient check say?

::: check Your network reads 96% of new digits correctly. Does this prove that your backpropagation is correct?
No. In step 8 you will see a network with a serious mistake that reaches 96% as well. A good score only shows that the steps go *roughly* in a useful direction. Whether they are the right steps, only a gradient check can tell.
:::

## The mathematics

Forward, for the layers $l = 1, 2, \dots$, with one picture per row:

$$
H_l = \max(0,\ H_{l-1}W_l + b_l), \qquad P = \text{softmax}(H_{L-1}W_L + b_L)
$$

Backward, from the last layer to the first:

$$
\Delta_L = \frac{P - Y}{n}, \qquad \frac{\partial \mathcal{L}}{\partial W_l} = H_{l-1}^\top \Delta_l, \qquad \Delta_{l-1} = (\Delta_l W_l^\top) \odot [H_{l-1} > 0]
$$

::: symbols
$H_l$ | H l | the outputs of layer l. $H_0$ are the pictures themselves
$W_l,\ b_l$ | W l, b l | weights and biases of layer l
$P$ | P | the ten probabilities for each picture
$Y$ | Y | the truth: a 1 in the column of the right digit, otherwise 0
$n$ | n | how many pictures are in the batch
$\Delta_l$ | delta l | the blame: how much the loss rises if this sum rises
$\frac{\partial \mathcal{L}}{\partial W_l}$ | the slope of the loss for W l | what you subtract from the weights, times the learning rate
$\odot\,[H_{l-1} > 0]$ | times one or zero | keep the blame only where the neuron was active
:::

The bias has the slope $\Delta_l$, added up over all pictures. The check for one weight $w$ needs only the loss:

$$
\frac{\partial \mathcal{L}}{\partial w} \approx \frac{\mathcal{L}(w + h) - \mathcal{L}(w - h)}{2h}, \qquad h = 0.00001
$$

::: symbols
$\mathcal{L}(w + h)$ | loss at w plus h | the loss after this one weight was raised a tiny bit
$h$ | h | the tiny bit
$\approx$ | is about | with h this small, the difference to the exact slope is far below one millionth
:::

## Starter code

```starter
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def start(sizes, seed=0):
    """start([64, 32, 10]) gives [[weights, biases], [weights, biases]]."""
    rng = np.random.default_rng(seed)
    # your code: weights with the right spread, biases zero
    return [[np.zeros((a, b)), np.zeros(b)] for a, b in zip(sizes, sizes[1:])]

def forward(net, X):
    """The outputs of all layers in a list: first X itself, last the probabilities."""
    layers = [X]
    # your code
    return layers

def loss(P, y):
    """The mean of -ln(probability of the right digit)."""
    # your code
    return 0.0

def backward(net, layers, y):
    """The slopes, in the same form as net: [[for the weights, for the biases], ...]."""
    # your code
    return [[np.zeros_like(w), np.zeros_like(b)] for w, b in net]

def train(net, X, y, epochs=40, rate=0.1, size=32, seed=0):
    """Small steps downhill, with 32 pictures at a time. Changes net itself."""
    # your code

def accuracy(net, X, y):
    return (forward(net, X)[-1].argmax(axis=1) == y).mean()
```

```tests
X, y = load_digits(return_X_y=True)
A, B, a, b = train_test_split(X / 16, y, test_size=0.3, random_state=0, stratify=y)
net = start([64, 32, 32, 10])
assert [w.shape for w, _ in net] == [(64, 32), (32, 32), (32, 10)], "check the shapes in start"
assert abs(net[0][0].std() - (2 / 64) ** 0.5) < 0.02, "the spread of the weights should be sqrt(2 / inputs)"
layers = forward(net, A)
assert len(layers) == 4, "keep the pictures and the output of each layer"
assert np.allclose(layers[-1].sum(axis=1), 1), "the ten probabilities must add up to 1"
first = loss(layers[-1], a)
assert 2 < first < 3, f"an untrained network should have a loss near 2.3, not {first:.2f}"
slopes, worst, rng = backward(net, layers, a), 0, np.random.default_rng(1)
for _ in range(60):
    l, part = rng.integers(3), rng.integers(2)
    table, h = net[l][part], 1e-5
    at = tuple(rng.integers(n) for n in table.shape)
    old, ends = table[at], []
    for move in (h, -h):
        table[at] = old + move
        ends.append(loss(forward(net, A)[-1], a))
    table[at] = old
    worst = max(worst, abs((ends[0] - ends[1]) / (2 * h) - slopes[l][part][at]))
assert worst < 1e-6, f"one slope is wrong by {worst:.5f}. Look at backward again"
few = start([64, 32, 10])
train(few, A[:20], a[:20], epochs=300)
assert accuracy(few, A[:20], a[:20]) == 1, "it should learn 20 pictures by heart"
train(net, A, a)
score = accuracy(net, B, b)
assert score > 0.95, f"only {score:.1%} of new digits are correct"
print(f"All tests passed. Largest error of a slope: {worst:.1e}. New digits correct: {score:.1%}")
```

## Hints

::: hint How do I get softmax without overflow?
Subtract the largest score of each row first. It changes nothing in the result: `e = np.exp(z - z.max(axis=1, keepdims=True))`, then `e / e.sum(axis=1, keepdims=True)`.
:::
::: hint How do I pick the probability of the right digit in each row?
`P[np.arange(len(y)), y]` takes column `y[0]` from row 0, column `y[1]` from row 1, and so on. The same expression helps with $P - Y$: copy `P` and subtract 1 at exactly these places.
:::
::: hint In which order does backward work?
Loop over the layers from the last to the first. In each round: compute both slopes from the blame, put them at the front of your list, then send the blame through the weights to the layer before. `layers[l]` is the *input* of layer `l`.
:::
::: hint My gradient check fails for the first layers only.
Then the last layer is right and the way back is not. Did you multiply by `before > 0`? Did you use the weights turned round, `w.T`?
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def start(sizes, seed=0):
    rng = np.random.default_rng(seed)
    return [[rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)]
            for a, b in zip(sizes, sizes[1:])]

def forward(net, X):
    layers = [X]
    for i, (w, b) in enumerate(net):
        z = layers[-1] @ w + b
        if i < len(net) - 1:
            layers.append(np.maximum(0, z))
        else:
            e = np.exp(z - z.max(axis=1, keepdims=True))
            layers.append(e / e.sum(axis=1, keepdims=True))
    return layers

def loss(P, y):
    return -np.log(P[np.arange(len(y)), y] + 1e-12).mean()

def backward(net, layers, y, sabotage=False):
    blame = layers[-1].copy()
    blame[np.arange(len(y)), y] -= 1
    blame /= len(y)
    slopes = []
    for (w, _), before in zip(reversed(net), reversed(layers[:-1])):
        slopes.insert(0, [before.T @ blame, blame.sum(axis=0)])
        blame = blame @ w.T
        if not sabotage:
            blame = blame * (before > 0)
    return slopes

def train(net, X, y, epochs=40, rate=0.1, size=32, seed=0, **how):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for rows in np.array_split(rng.permutation(len(X)), max(1, len(X) // size)):
            slopes = backward(net, forward(net, X[rows]), y[rows], **how)
            for part, slope in zip(net, slopes):
                part[0] -= rate * slope[0]
                part[1] -= rate * slope[1]

def accuracy(net, X, y):
    return (forward(net, X)[-1].argmax(axis=1) == y).mean()

def largest_error(net, X, y, **how):
    slopes, worst, rng = backward(net, forward(net, X), y, **how), 0, np.random.default_rng(0)
    for _ in range(60):
        l = rng.integers(len(net))
        w, at = net[l][0], tuple(rng.integers(n) for n in net[l][0].shape)
        old, ends = w[at], []
        for move in (1e-5, -1e-5):
            w[at] = old + move
            ends.append(loss(forward(net, X)[-1], y))
        w[at] = old
        worst = max(worst, abs((ends[0] - ends[1]) / 2e-5 - slopes[l][0][at]))
    return worst

X, y = load_digits(return_X_y=True)
A, B, a, b = train_test_split(X / 16, y, test_size=0.3, random_state=0, stratify=y)
net = start([64, 32, 32, 10])
print(f"largest error of a slope:  correct {largest_error(net, A, a):.9f}")
print(f"                          sabotage {largest_error(net, A, a, sabotage=True):.9f}")

np.seterr(all="ignore")
print("\nlayers               numbers  correct  sabotage")
for hidden in [[], [32], [32, 32], [32, 32, 32, 32]]:
    sizes, scores = [64, *hidden, 10], []
    for sabotage in (False, True):
        net = start(sizes)
        train(net, A, a, sabotage=sabotage)
        scores.append(accuracy(net, B, b))
    count = sum(w.size + c.size for w, c in net)
    print(f"{'-'.join(map(str, sizes)):19} {count:8,} {scores[0]:8.1%} {scores[1]:9.1%}")
```

```output
largest error of a slope:  correct 0.000000000
                          sabotage 0.049981839

layers               numbers  correct  sabotage
64-10                    650    95.9%     95.9%
64-32-10               2,410    97.2%     96.3%
64-32-32-10            3,466    97.4%     96.5%
64-32-32-32-32-10      5,578    97.0%     10.0%
```
:::

Look at the last two columns once more. With two hidden layers the sabotaged network loses barely one point. With four it falls apart completely: the wrong blame grows from layer to layer until the numbers are too large for the computer, and the network answers as badly as somebody who guesses. Mistakes of this kind are found by tests, not by scores.

## Common mistakes

- **Training before checking.** Then every bad result has ten possible reasons. A gradient check takes a minute and removes the worst of them.
- **All weights zero.** Then all neurons of a layer compute the same, get the same blame and stay equal for ever. The starting values must be random.
- **Forgetting the $n$.** Without the division by the number of pictures, the steps are 32 times too large and the loss jumps around.
- **Changing the weights while still walking back.** Compute all slopes first. Then change everything at once.

## Take it further

- Draw the 64 weights of single neurons in the first layer as pictures of 8 × 8 pixels. What does each neuron look for?
- Add momentum or Adam, as in [training deep networks](#/learn/training-deep-networks). How many epochs do you save?
- Compute the slopes of the same network with PyTorch and compare them with yours, number by number.
- Read the pictures that your network gets wrong. Would you have known the answer?
