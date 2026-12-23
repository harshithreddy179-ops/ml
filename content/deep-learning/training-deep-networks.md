## What are we learning?

Why a deep network with perfectly correct code may learn nothing at all, and the handful of tricks that make depth work: a good start, normalization, skip connections, and a good optimizer.

After this lesson you can:

- choose the size of the first random weights for a layer,
- recognise vanishing and exploding gradients,
- say what normalization, skip connections and [[dropout]] are for,
- pick an optimizer and a first learning rate for a new network.

## Why does it matter?

For decades people knew that deep networks *should* be powerful, and still could not train them. [Backpropagation](#/learn/backpropagation) was not the problem. The numbers were: they faded to nothing or grew without limit on their way through the layers. The cures are short, a line or two each, and today they are in every network you will ever use.

## The idea in plain words

Whisper a sentence to a neighbour, who whispers it to the next. After thirty people nothing is left. If instead everybody speaks a little louder than the person before, the thirtieth is screaming.

A deep network has exactly this problem, twice: values go forwards through all layers, and blame comes back through all layers. In each layer the numbers are multiplied by something. If that something is a little below 1, the signal fades away. This is the **[[vanishing-gradient|vanishing gradient]]**. If it is a little above 1, it blows up. This is the **exploding gradient**.

::: analogy A row of photocopies
Copy a page, copy the copy, and so on, with the contrast set slightly wrong. The first copy looks fine. The thirtieth is white or black. Every tool in this lesson is a way to keep the contrast right.
:::

**Four tools:**

1. **Start with the right size.** Pick the first random weights so that a layer neither shrinks nor stretches its signal.
2. **Normalize.** After a layer, bring the numbers back to average 0 and spread 1, whatever happened.
3. **Skip connections.** Give the signal a road *around* every layer: add the input of the layer to its output.
4. **Use an optimizer that adapts,** so that layers with small slopes still move.

## See it happen

Send random data through twelve layers. The upper picture shows the values in each layer, the lower one their size forwards and the size of the blame backwards.

@lab signal

1. Start with **Much too small**. How much slope is left for the first layer?
2. With Tanh, try **Xavier: 1**. Then switch to ReLU without changing anything else. What happens, and which button repairs it?
3. Choose a bad start again and switch on **Layer normalization**. Then switch it off and add **Skip connections** instead.

## The mathematics

One neuron adds up $n$ products of an input and a weight. If the inputs have the average square 1, and the weights are random with the spread $\sigma$, the sum has the spread

$$
\text{spread of } z = \sigma\sqrt{n}
$$

::: symbols
$n$ | n | the number of inputs of the neuron
$\sigma$ | sigma | the spread (standard deviation) of the random weights
$z$ | z | the sum before the activation function
:::

We want this to be 1, so the weights must be small, and smaller for wider layers:

$$
\sigma_{\text{Xavier}} = \frac{1}{\sqrt n},\qquad \sigma_{\text{He}} = \sqrt{\frac{2}{n}}
$$

::: symbols
$\sigma_{\text{Xavier}}$ | sigma Xavier | for tanh and similar functions. Libraries often use the average of the number of inputs and outputs instead of $n$
$\sigma_{\text{He}}$ | sigma He | for ReLU. It sets about half of the values to zero, so half of the average square is lost, and the 2 puts it back
:::

These rules are called **[[initialization]]**, after Xavier Glorot (2010) and Kaiming He (2015).

**Never start all weights at zero.** Then all neurons of a layer calculate the same, receive the same blame, and stay the same forever. Random numbers make them different. Biases may start at zero.

**Normalization** repairs the size while the network is running:

$$
\text{norm}(h) = \gamma\cdot\frac{h-\mu}{s}+\beta
$$

::: symbols
$\mu,\; s$ | mu, s | the average and the spread of the numbers in $h$
$\gamma,\; \beta$ | gamma, beta | two learned numbers, so that the network can choose another size if it wants to
:::

**Batch normalization** takes the average over all examples of a batch, separately for each neuron. It is common in networks for pictures. **Layer normalization** takes it over all neurons, separately for each example. It is used in transformers, because it works the same for one example as for a thousand.

A **[[skip-connection|skip connection]]** makes a layer calculate a change instead of a whole new value:

$$
h_{\text{new}} = h + F(h)
$$

::: symbols
$F(h)$ | F of h | what the layer calculates
$h +$ | h plus | the road around the layer. A plus station passes blame on unchanged, so blame always gets through
:::

Networks built like this are called [[resnet|residual networks]], or ResNets. In 2015 they went from about 20 layers to more than 100.

::: check A layer has 400 inputs, and the activation function is tanh. You start with weights of spread 1, because that sounds normal. What do the neurons see?
Sums with a spread of $\sqrt{400} = 20$. Almost all of them are far beyond −3 or 3, where tanh is flat. The right spread is $1/20 = 0.05$.
:::

## A worked example

A network for pictures has layers with $n = 512$ inputs and ReLU. What start does it need?

$$
\sigma = \sqrt{2/512} = 0.0625
$$

What if you use Xavier by mistake, $1/\sqrt{512} = 0.0442$? The size shrinks by the factor $0.0442/0.0625 = 0.71$ in every layer. After 1 layer nobody notices. After 20 layers, $0.71^{20} \approx 0.001$ is left. One thousandth of the signal, from one missing 2.

## Build it from scratch

Thirty layers, five starts. The program sends numbers forwards and random blame backwards, and measures what arrives.

```python Thirty layers, five starts
import numpy as np

n, layers = 256, 30
x = np.random.default_rng(0).normal(size=(500, n))
relu = lambda z: np.maximum(0, z)
starts = {
    "tanh, too small": (np.tanh, 0.03),
    "tanh, too large": (np.tanh, 0.2),
    "tanh, Xavier": (np.tanh, np.sqrt(1 / n)),
    "ReLU, Xavier": (relu, np.sqrt(1 / n)),
    "ReLU, He": (relu, np.sqrt(2 / n)),
}

print("                 values in layer    blame in")
print("start               1       30       layer 1")
for name, (bend, size) in starts.items():
    rng = np.random.default_rng(1)
    h, weights, slopes, spread = x, [], [], []
    for _ in range(layers):
        W = rng.normal(size=(n, n)) * size
        h = bend(h @ W)
        weights.append(W)
        slopes.append(1 - h ** 2 if bend is np.tanh else (h > 0) * 1.0)
        spread.append(h.std())
    blame = rng.normal(size=h.shape)
    for W, slope in zip(weights[::-1], slopes[::-1]):
        blame = (blame * slope) @ W.T
    print(f"{name:16} {spread[0]:5.2f}  {spread[-1]:8.2g}  {blame.std():10.2g}")
```

```output
                 values in layer    blame in
start               1       30       layer 1
tanh, too small   0.40   2.1e-10     2.2e-10
tanh, too large   0.87      0.85     2.3e+04
tanh, Xavier      0.63      0.13        0.16
ReLU, Xavier      0.58   2.5e-05     3.1e-05
ReLU, He          0.82      0.83           1
```

::: lines
x = … relu = | 500 random examples with 256 numbers each, and the ReLU function in one line
starts = { | Five combinations of an activation function and a size for the first weights
h = bend(h @ W) | One layer: weigh, add up, bend. No training happens here
slopes.append | The slope of the activation function at every neuron: $1-h^2$ for tanh, 1 or 0 for ReLU
blame = rng.normal | Invented blame with the spread 1 at the last layer
for W, slope in | Walk back: times the slope, then through the same weights
print(f"{name:16} | The spread of the values after 1 and after 30 layers, and of the blame that reaches the first layer. `2.1e-10` means 0.00000000021
:::

After *one* layer all five look harmless. After thirty, two have faded away. In “too large” the values look fine, but the blame has exploded to more than twenty thousand times its size. Only ReLU with He passes both through unchanged, and tanh with Xavier fades slowly.

## The same thing with a library

Now the last tool. One network, one start, four ways to step downhill:

```python Four optimizers, one network
import warnings
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")
X, y = load_digits(return_X_y=True)
A, B, a, b = train_test_split(X / 16, y, stratify=y, random_state=0)

print("               loss after")
print("optimizer        1 round  50 rounds   test")
for name, options in {
    "plain": dict(solver="sgd", momentum=0, learning_rate_init=0.1),
    "momentum": dict(solver="sgd", momentum=0.9, learning_rate_init=0.1),
    "Adam": dict(solver="adam", learning_rate_init=0.001),
    "Adam, too large": dict(solver="adam", learning_rate_init=0.3),
}.items():
    net = MLPClassifier((64, 64), batch_size=32, max_iter=50, tol=0, n_iter_no_change=100, random_state=0, **options)
    net.fit(A, a)
    loss = net.loss_curve_
    print(f"{name:16} {loss[0]:7.3f} {loss[-1]:10.4f} {net.score(B, b):6.1%}")
```

```output
               loss after
optimizer        1 round  50 rounds   test
plain              1.968     0.0149  97.1%
momentum           1.024     0.0009  97.8%
Adam               2.063     0.0074  97.1%
Adam, too large    4.785     2.3670   9.6%
```

::: lines
X, y = load_digits … A, B, a, b = | 1,797 small pictures of handwritten digits, scaled to 0 to 1
for name, options in | The same network and the same start. Only the optimizer and its [[learning-rate|learning rate]] differ
tol=0, n_iter_no_change=100 | Do not stop early, so that all four get 50 rounds
loss = net.loss_curve_ | The training loss after every round
:::

Three of them end up in nearly the same place, and momentum gets there first. The last one has learned nothing: a loss of 2.3 is $\ln 10$, the price of guessing among ten digits. **A wrong learning rate does more harm than a wrong optimizer.**

A good first plan for your own networks:

- **Optimizer:** AdamW, which is Adam with a cleaner way to keep the weights small. For pictures, SGD with momentum is just as good if you have time to tune it.
- **Learning rate:** 0.001 for Adam. Then try three times as much and a third.
- **Schedule:** a short warm-up from near zero, then slowly lower it.
- **Clip the gradient:** if its length is above a limit, shorten it. One wild batch then cannot ruin everything.

**Against overfitting** there is one more tool. **Dropout** switches off a random part of the neurons in every training step, for example 20%. No neuron can rely on one particular neighbour, so the knowledge spreads out. For predictions, all neurons are on.

## Common mistakes

::: mistake “The loss does not move, so the model is too small”
Look at the numbers first: the start, the scale of the inputs, the learning rate. A larger network with the same fault stays just as stuck.
:::

- **Forgetting to scale the inputs.** The best start in the world assumes inputs of a size around 1.
- **All weights at zero.** All neurons of a layer stay twins forever.
- **Dropout or batch normalization still in training mode when predicting.** Then the same picture gets a different answer every time.
- **Changing five things at once.** Change one, look at the curve, then the next.

## Try it yourself

```exercise
{"id":"xavier","level":1,"q":"A tanh layer has 100 inputs. What spread should its first random weights have, by the rule $1/\\sqrt n$?","answer":0.1,"tolerance":0.0005,"slips":[{"value":0.01,"say":"Take the square root of $n$ first."},{"value":10,"say":"One *divided by* the root. Wide layers need small weights."}],"hints":["$\\sqrt{100} = 10$"],"solution":["$1/\\sqrt{100} = 1/10 = 0.1$."]}
```

```exercise
{"id":"fade","level":2,"q":"In every layer the blame is multiplied by 0.8. How much of it is left after 10 layers? Give three decimals.","answer":0.107,"tolerance":0.0006,"slips":[{"value":8,"say":"It is multiplied again and again, not once by 10."},{"value":0.134,"say":"That is after 9 layers."}],"hints":["$0.8 \\cdot 0.8 \\cdot 0.8 \\ldots$, ten times.","$0.8^{10}$"],"solution":["$0.8^{10} = 0.107$. About a tenth. After 50 layers it would be 0.00001."]}
```

```exercise
{"id":"halved","level":3,"q":"A ReLU network was started with Xavier instead of He, so each layer multiplies the size of the signal by $1/\\sqrt2$. By what number has the size been *divided* after 20 layers?","answer":1024,"tolerance":1,"slips":[{"value":1048576,"say":"That is $2^{20}$. Each layer divides by $\\sqrt2$, not by 2."},{"value":28.28,"say":"The factors multiply. They do not add up."}],"hints":["Two layers divide by $\\sqrt2\\cdot\\sqrt2 = 2$.","Twenty layers are ten such pairs."],"solution":["Every pair of layers divides by 2, and there are 10 pairs.","$2^{10} = 1024$. Less than a thousandth of the signal is left."]}
```

**A larger challenge.** In the notebook, add a skip connection to the thirty layers: `h = h + bend(h @ W)`, and on the way back `blame = blame + (blame * slope) @ W.T`. Run all five starts again. Which problem is solved, and which new one appears? Then look up why transformers put a normalization in front of every layer.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why must the first weights of a layer be random?","options":[
  {"t":"So that the loss starts lower","why":"Random weights give a random answer. The loss starts high."},
  {"t":"Because gradient descent needs noise","why":"It works without noise as well."},
  {"t":"Because identical neurons would get identical blame and stay identical","ok":true,"why":"Then a hundred neurons can do no more than one."}]},
 {"id":"q2","q":"The first layers of a deep network hardly change during training, the last ones change a lot. What is the likely cause?","options":[
  {"t":"The gradient vanishes on its way back","ok":true,"why":"The blame is multiplied by something below 1 in every layer. The first layers sit at the end of the line."},
  {"t":"The first layers have already learned everything","why":"At the start of training they are random."},
  {"t":"The learning rate is too high","why":"Then the loss would jump or explode, in all layers."}]},
 {"id":"q3","q":"Why does a skip connection help the blame to reach the first layers?","options":[
  {"t":"It makes the network shorter","why":"All layers are still there and still calculate."},
  {"t":"A plus station passes the blame on unchanged","ok":true,"why":"So there is always one road back on which nothing is multiplied."},
  {"t":"It sets the weights to the right size","why":"That is the job of the initialization."}]}
]
```

## Summary

- Values and blame are multiplied in every layer. Slightly below 1 they vanish, slightly above 1 they explode.
- Start with a spread of $1/\sqrt n$ for tanh and $\sqrt{2/n}$ for ReLU, never with zeros.
- Normalization repairs the size, skip connections go around the problem.
- AdamW with a learning rate of 0.001 is a good first try. The learning rate matters most.

## Further reading

- Glorot and Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010)
- He and others, [Delving deep into rectifiers](https://arxiv.org/abs/1502.01852) (2015), and [Deep residual learning](https://arxiv.org/abs/1512.03385) (2015)
- Google, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook), practical advice on what to try in which order.
