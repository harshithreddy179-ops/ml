## What are we learning?

How neurons work together in layers, how numbers flow through a network, and why the small bent function inside every neuron is what makes the whole thing work.

After this lesson you can:

- follow numbers through a network by hand,
- count how many numbers a network has to learn,
- explain why layers without an [[activation-function|activation function]] are worth nothing,
- choose the last layer that fits your question.

## Why does it matter?

[One neuron](#/learn/one-neuron) can only draw a straight border. Faces, voices and sentences are not separated by straight borders. Put neurons in layers, and they can draw any border you like. This step, from one neuron to a few layers, is the step from classical statistics to deep learning.

## The idea in plain words

Remember the puzzle that one neuron cannot solve: say yes if *exactly one* of two switches is on. Split it into two easy questions.

- Neuron A: is *at least one* on?
- Neuron B: is it true that *not both* are on?
- A third neuron: do A and B both say yes?

Each of the three is easy for one neuron. Together they solve the puzzle. The first two form a **[[hidden-layer|hidden layer]]**: nobody sees their answers from outside. They translate the inputs into something the last neuron can work with.

That is the whole idea of a neural network. **Every layer rewrites the data, until the question becomes easy.**

::: analogy A newspaper office
Reporters look at raw events and each answers one small question. Editors never see the events, only the reports, and combine them. The chief editor reads the editors' summaries and makes one decision. Nobody in the building needs to understand everything.
:::

**Why bent functions?** Suppose the neurons only weigh and add. Then the second layer adds up sums of sums, and a sum of sums is just another sum. A hundred such layers can do exactly what one can. The activation function puts a bend after every layer. Bends do not melt together, so every new neuron adds something new.

## See it happen

Train a network on points that no straight line can separate. Then look inside: every small picture shows where one neuron says yes.

@lab network

1. Press **Train** and watch the borders bend.
2. Look at the first hidden layer. Every neuron there has a straight border. In the second layer the borders are already bent.
3. Remove hidden neurons until it fails. How few are enough?
4. Set the activation function to **None**. Now add as many layers as you like.

How do straight pieces become a curve? Here every neuron is one bend, and you can bend by hand.

@lab bends

## The mathematics

Write one layer for all its neurons at once. Every neuron has its own column of weights:

$$
h = f\!\left(W_1^\top x + b_1\right),\qquad \hat y = g\!\left(W_2^\top h + b_2\right)
$$

::: symbols
$x$ | x | the inputs
$W_1$ | W one | the weights of the hidden layer: one row for each input, one column for each neuron
$b_1$ | b one | its biases, one for each neuron
$f$ | f | the activation function, applied to every number separately
$h$ | h | the answers of the hidden neurons, which are the inputs of the next layer
$g$ | g | the function of the last layer. It depends on the question
$\hat y$ | y hat | the answer of the network
:::

Calculating from the input to the answer is called **[[forward-pass|forward propagation]]**.

**The usual activation functions**

| Name | Formula | Where it is used |
|---|---|---|
| ReLU | $\max(0, z)$ | the standard inside most networks: cheap, and its slope is 1 when it is on |
| GELU, SiLU | a smooth ReLU | inside transformers |
| tanh | squeezes into −1 to 1 | inside recurrent networks |
| sigmoid | squeezes into 0 to 1 | the last layer for yes or no, and gates |

**Without a bend, layers collapse.** If $f$ does nothing, then

$$
W_2^\top (W_1^\top x) = (W_1 W_2)^\top x
$$

::: symbols
$W_1W_2$ | W one times W two | a matrix product, which is again just one matrix: one layer
:::

**How many numbers are there to learn?** A layer with $n$ inputs and $m$ neurons has $n \cdot m$ weights and $m$ biases, so $(n+1)\cdot m$ numbers. Together they are the [[parameter|parameters]].

**The last layer follows from the question:**

| Question | Last layer | Loss |
|---|---|---|
| A number, such as a price | one neuron, no activation | mean squared error |
| Yes or no | one neuron, sigmoid | log loss |
| One of $K$ classes | $K$ neurons, softmax | cross-entropy |

**How much can such a network do?** With one hidden layer and *enough* neurons it can come as close as you like to any continuous function on a limited range. This is the **universal approximation theorem**. It promises that good weights exist. It does not say how many neurons you need, and it does not say that training will find those weights.

::: check A network has 3 inputs, 4 hidden neurons and 1 output. How many numbers does it learn?
Hidden layer: $(3+1)\cdot4 = 16$. Output: $(4+1)\cdot1 = 5$. Together 21. The +1 is the bias of each neuron.
:::

## A worked example

Two inputs, $x = (1, 2)$. Two hidden neurons with ReLU, one output without activation.

- Hidden 1: weights $(1, 1)$, bias $-1$. $z = 1 + 2 - 1 = 2$, and $\text{ReLU}(2) = 2$.
- Hidden 2: weights $(2, -2)$, bias $0$. $z = 2 - 4 = -2$, and $\text{ReLU}(-2) = 0$. This neuron is off.
- Output: weights $(3, 5)$, bias $1$. $\hat y = 3\cdot2 + 5\cdot0 + 1 = 7$.

The second hidden neuron has a large weight to the output, but for this input it is silent, so it adds nothing. For another input it wakes up. That is how a network with fixed weights behaves differently in different places.

## Build it from scratch

Here are the three neurons from above, as two layers. Then a test of the claim that layers without a bend collapse.

```python Two layers, set by hand
import numpy as np

def step(z):
    return (z > 0).astype(int)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1 = np.array([[2, -2],
               [2, -2]])
b1 = np.array([-1, 3])
W2 = np.array([[2],
               [2]])
b2 = np.array([-3])

hidden = step(X @ W1 + b1)
output = step(hidden @ W2 + b2)
print("inputs  A B  answer")
for x, h, y in zip(X, hidden, output):
    print("  ", *x, "  ", *h, "   ", *y)

rng = np.random.default_rng(0)
first, second, third = [rng.normal(size=s) for s in [(2, 50), (50, 50), (50, 1)]]
three_layers = X @ first @ second @ third
one_layer = X @ (first @ second @ third)
print("without bends, 3 layers equal 1:", np.allclose(three_layers, one_layer))
```

```output
inputs  A B  answer
   0 0    0 1     0
   0 1    1 1     1
   1 0    1 1     1
   1 1    1 0     0
without bends, 3 layers equal 1: True
```

::: lines
def step(z) | The activation function: 1 above zero, otherwise 0
X = … b2 = | All four inputs as rows. In `W1`, the first column is neuron A and the second is neuron B
hidden = step(X @ W1 + b1) | One line for the whole layer and all four inputs: weigh, add the bias, bend
output = step(hidden @ W2 + b2) | The next layer only sees the hidden answers
first, second, third = | Three layers of random weights, with 50 neurons in the middle
three_layers = … one_layer = | Going through three layers, or through one layer whose weights are the product
:::

Look at the columns A and B. The inputs 01 and 10 arrive at the last neuron as *the same* pair, 1 1. The hidden layer has folded two opposite corners on top of each other. Now one straight border is enough.

## The same thing with a library

scikit-learn calls such a network an MLP, short for **multilayer perceptron**.

```python With and without a bend
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = make_moons(1000, noise=0.2, random_state=0)
A, B, a, b = train_test_split(X, y, random_state=0)

print("layers    activation numbers  test")
for layers in [(16,), (16, 16)]:
    for bend in ["identity", "relu", "tanh"]:
        net = MLPClassifier(layers, activation=bend, learning_rate_init=0.01, max_iter=3000, random_state=0)
        net.fit(A, a)
        numbers = sum(w.size for w in net.coefs_ + net.intercepts_)
        print(f"{str(layers):9} {bend:10} {numbers:7}  {net.score(B, b):.1%}")
```

```output
layers    activation numbers  test
(16,)     identity        65  83.2%
(16,)     relu            65  95.2%
(16,)     tanh            65  94.8%
(16, 16)  identity       337  83.2%
(16, 16)  relu           337  96.0%
(16, 16)  tanh           337  96.4%
```

::: lines
X, y = make_moons | 1,000 points in two crescents that reach into each other
for layers in | `(16,)` is one hidden layer of 16 neurons, `(16, 16)` is two
for bend in | `identity` means no activation function at all
net = MLPClassifier … net.fit | Build the network and train it with Adam
numbers = | Count everything it learned: weights and biases
:::

Without a bend, the network with 337 numbers is exactly as good as the one with 65, and exactly as good as a straight line. With a bend, both follow the crescents.

## Common mistakes

::: mistake Forgetting the activation function
In home-made code this gives no error. The network trains and prints a loss. It is just secretly a linear model. If a deep network is never better than logistic regression, look for this first.
:::

- **An activation function on the last layer of a regression.** With ReLU at the end, the network can never predict a negative number.
- **Softmax twice.** Many loss functions apply it for you. Read what yours expects.
- **Starting too large.** Begin with one hidden layer. Add more only if it helps on validation data.
- **Unscaled inputs.** Networks need [scaled features](#/learn/preparing-features) even more than linear models do.

## Try it yourself

```exercise
{"id":"count","level":1,"q":"A network reads pictures of 64 pixels. It has one hidden layer of 10 neurons and 10 outputs, all with biases. How many numbers does it learn?","answer":760,"tolerance":0.5,"slips":[{"value":740,"say":"You left out the biases: 10 in the hidden layer and 10 in the output layer."},{"value":650,"say":"That is the hidden layer only."},{"value":750,"say":"Both layers have 10 biases. You counted only one of them."}],"hints":["Hidden layer: $(64 + 1)\\cdot 10$.","Output layer: $(10+1)\\cdot10$."],"solution":["$65\\cdot10 = 650$ and $11\\cdot10 = 110$.","Together 760."]}
```

```exercise
{"id":"forward","level":2,"q":"Input $x = (2, 1)$. Hidden neuron 1 has weights $(1, -1)$ and bias 0. Hidden neuron 2 has weights $(-1, 1)$ and bias 0. Both use ReLU. The output has weights $(4, 3)$, bias $-1$ and no activation. What is the output?","answer":3,"tolerance":0.001,"slips":[{"value":0,"say":"Apply ReLU to the second hidden neuron: a negative sum becomes 0."},{"value":4,"say":"Do not forget the bias of the output."}],"hints":["Hidden 1: $2 - 1 = 1$. Hidden 2: $-2 + 1 = -1$, and ReLU makes that 0.","Then $4\\cdot1 + 3\\cdot0 - 1$."],"solution":["The hidden values are 1 and 0.","$4\\cdot1 + 3\\cdot0 - 1 = 3$."]}
```

```exercise
{"id":"absolute","level":3,"q":"Look again at the two hidden neurons of the last exercise. They calculate $\\max(0, x_1 - x_2)$ and $\\max(0, x_2 - x_1)$. The output should be the *distance* between $x_1$ and $x_2$, so $|x_1 - x_2|$. Both output weights must be equal and the bias is 0. What is that weight?","answer":1,"tolerance":0.001,"slips":[{"value":0.5,"say":"For every input at most one of the two neurons is on, so nothing has to be halved."},{"value":2,"say":"That gives twice the distance."}],"hints":["Try $x = (5, 2)$. Which neuron is on, and what does it say?","The first says 3, the second 0. The distance is 3."],"solution":["For $x = (5,2)$ the hidden values are 3 and 0, and the distance is 3, so the weight must be 1.","Two bends make a V shape: $|x_1-x_2| = 1\\cdot\\max(0,x_1-x_2) + 1\\cdot\\max(0,x_2-x_1)$. No single neuron could do that."]}
```

**A larger challenge.** In the notebook, replace the crescents with two circles, one inside the other (`make_circles`). Find the smallest single hidden layer that gets above 95%. Before you run it, guess: how many straight borders do you need to fence in a circle?

## Check your understanding

```quiz
[
 {"id":"q1","q":"A colleague builds a network with 20 layers but forgets the activation functions. What can it learn?","options":[
  {"t":"Very complex borders, but slowly","why":"Depth without bends adds nothing, however long it trains."},
  {"t":"Only straight borders","ok":true,"why":"Twenty matrices multiplied together are one matrix. It is a linear model with many wasted numbers."},
  {"t":"Nothing at all","why":"It can still learn whatever logistic regression can."}]},
 {"id":"q2","q":"You predict tomorrow's temperature in degrees Celsius. What should the last layer be?","options":[
  {"t":"One neuron without an activation function","ok":true,"why":"The answer can be any number, also a negative one."},
  {"t":"One neuron with ReLU","why":"It could never predict frost."},
  {"t":"One neuron with a sigmoid","why":"It could only say numbers between 0 and 1."}]},
 {"id":"q3","q":"What does the universal approximation theorem promise?","options":[
  {"t":"Training always finds good weights","why":"It says nothing about training."},
  {"t":"One hidden layer is always the best choice","why":"It may need an enormous number of neurons where a deeper network needs few."},
  {"t":"With enough hidden neurons, weights exist that come close to any continuous function on a limited range","ok":true,"why":"They exist. Finding them, and having enough data, is another matter."}]}
]
```

## Summary

- A hidden layer translates the inputs into something easier for the next layer.
- The activation function is the bend that keeps layers from collapsing into one.
- A layer with $n$ inputs and $m$ neurons learns $(n+1)\cdot m$ numbers.
- The last layer and the loss follow from the question.

## Further reading

- [Deep Learning, chapter 6](https://www.deeplearningbook.org/contents/mlp.html) by Goodfellow, Bengio and Courville, free online.
- [scikit-learn: Neural network models](https://scikit-learn.org/stable/modules/neural_networks_supervised.html)
- [Dive into Deep Learning: Multilayer perceptrons](https://d2l.ai/chapter_multilayer-perceptrons/index.html), a free book with code.
