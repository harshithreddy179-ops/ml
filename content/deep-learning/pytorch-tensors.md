## What are we learning?

The two things PyTorch gives you: [[tensor|tensors]], which are arrays that can live on a graphics card, and [[autograd|automatic differentiation]], which works out every gradient for you.

After this lesson you can:

- create tensors and read their shape, type and device,
- change a shape without mixing up your data,
- let PyTorch calculate gradients with `backward()`,
- train a small model with nothing but tensors.

## Why does it matter?

Almost every research paper in deep learning comes with PyTorch code, and most models you will ever download run on it. You could keep writing the backward pass by hand, as in [the last module](#/learn/backpropagation). It works. But with 50 layers it is a week of careful work, and one wrong sign is hard to find.

Install it with `pip install torch`. A graphics card is not needed for anything in this module.

## The idea in plain words

A **tensor** is a block of numbers with a shape. You know them from [NumPy](#/learn/numpy-arrays), and nearly everything you learned there still works. Three properties matter:

- **shape**: how many numbers along each axis, for example `[32, 3, 224, 224]`: 32 pictures, 3 colours, 224 rows, 224 columns,
- **dtype**: the kind of number. Weights are `float32`, labels are `int64`,
- **device**: where it lives, `cpu` or a graphics card such as `cuda`.

What NumPy does not have is a **memory of how a number was made**. Mark a tensor with `requires_grad=True`, and PyTorch writes down every calculation it takes part in. Call `backward()` on the result, and PyTorch walks through its notes from back to front and leaves the blame in `.grad`.

::: analogy A flight recorder
You fly the plane as always: plus, times, any function you like. The recorder in the back writes down every movement. After landing you ask one question, “what caused this?”, and it replays the flight backwards.
:::

## See it happen

Most errors in deep learning code are not about mathematics. They are about shapes. Here you can practise with 24 numbers: two pictures, three rows, four columns.

@lab tensor

1. Press **.reshape(2, 4, 3)**. Then undo, and press **.permute(0, 2, 1)**. Both results have the shape `[2, 4, 3]`. Only one of them turned the pictures.
2. Try **.mean(dim=1)**. Which axis disappeared?
3. Solve the five jobs. The last one is a real step inside every transformer.

And here is the recorder at work, when one weight is used twice:

@lab blame {"graph":"twice"}

## The mathematics

**Shapes in a matrix product.** The inner lengths must be equal, and they disappear:

$$
[n, d]\;\cdot\;[d, m]\;\rightarrow\;[n, m]
$$

::: symbols
$n$ | n | the number of examples in the batch
$d$ | d | how many numbers describe one example
$m$ | m | the number of neurons in the layer
:::

So 32 pictures with 784 pixels, times weights for 128 neurons, give `[32, 784] @ [784, 128]`, which is `[32, 128]`. One row for each picture, one column for each neuron.

**Shapes of gradients.** The gradient of the loss has exactly the shape of the weight it belongs to, because every weight has its own slope:

$$
\text{shape}\!\left(\frac{\partial L}{\partial W}\right) = \text{shape}(W)
$$

::: symbols
$\frac{\partial L}{\partial W}$ | the gradient of L with respect to W | what PyTorch stores in `W.grad`
:::

**Gradients add up.** Every call of `backward()` *adds* to `.grad`. That is on purpose: if a weight is used in several places, its shares must be added. But it means that you have to clear `.grad` before the next step.

::: check A picture has the shape `[3, 32, 32]`: colour, row, column. Matplotlib wants the colours last. Should you use `reshape(32, 32, 3)` or `permute(1, 2, 0)`?
`permute(1, 2, 0)`. It moves the axes together with their numbers. `reshape` gives the right shape without any error, but it cuts the row of numbers in the wrong places, and the picture becomes coloured noise.
:::

## A worked example

One weight $w = 1$, input $x = 2$, target $y = 5$, loss $(wx - y)^2$.

- Forwards: $wx = 2$, the difference is $-3$, the loss is 9.
- Backwards: $2\cdot(-3)\cdot x = -12$. After `loss.backward()`, `w.grad` is −12.
- Calculate the loss again and call `backward()` once more *without clearing*: `w.grad` is now −24, although the true slope is still −12.

## Build it from scratch

How heavy is a penguin, judging by its flippers? First with tensors only, and with the gradient worked out by hand, as in [linear regression](#/learn/linear-regression).

```python Tensors, and a gradient by hand
import pandas as pd
import torch

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv").dropna()
flipper = torch.tensor(df["flipper_length_mm"].values, dtype=torch.float32)
y = torch.tensor(df["body_mass_g"].values, dtype=torch.float32) / 1000
x = (flipper - flipper.mean()) / flipper.std()
print("shape", x.shape, "type", x.dtype, "device", x.device)

w, b = 0.0, 0.0
for step in range(101):
    error = w * x + b - y
    if step in (0, 10, 100):
        print(f"step {step:3}  loss {(error ** 2).mean():.4f}  w {w:.3f}  b {b:.3f}")
    w = w - 0.1 * 2 * (error * x).mean()
    b = b - 0.1 * 2 * error.mean()
```

```output
shape torch.Size([333]) type torch.float32 device cpu
step   0  loss 18.3458  w 0.000  b 0.000
step  10  loss 0.3636  w 0.627  b 3.755
step 100  loss 0.1538  w 0.703  b 4.207
```

::: lines
flipper = … y = | Turn two columns into tensors. The weight is in kilograms, to keep the numbers small
x = (flipper | Standardize: average 0, spread 1
error = w * x | All 333 penguins at once. The single number `w` is stretched over all of them, as in NumPy
w = w - … b = b - | The gradient of the squared error, which we had to work out ourselves
:::

The result reads: an average penguin weighs 4.2 kg, and flippers one spread longer mean 0.7 kg more.

## The same thing with a library

Now the same model, but PyTorch finds the gradient. We run it twice, and the second time we “forget” to clear the gradients.

```python Let autograd do it
import pandas as pd
import torch

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv").dropna()
flipper = torch.tensor(df["flipper_length_mm"].values, dtype=torch.float32)
y = torch.tensor(df["body_mass_g"].values, dtype=torch.float32) / 1000
x = (flipper - flipper.mean()) / flipper.std()

def train(clear):
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    losses = []
    for step in range(101):
        loss = ((w * x + b - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= 0.1 * w.grad
            b -= 0.1 * b.grad
        if clear:
            w.grad, b.grad = None, None
        losses.append(round(loss.item(), 3))
    print("  loss, every 20 steps:", losses[0:101:20])
    print(f"  at the end: w = {w.item():.3f}, b = {b.item():.3f}")

print("cleared after every step")
train(clear=True)
print("never cleared")
train(clear=False)
```

```output
cleared after every step
  loss, every 20 steps: [18.346, 0.156, 0.154, 0.154, 0.154, 0.154]
  at the end: w = 0.703, b = 4.207
never cleared
  loss, every 20 steps: [18.346, 18.695, 13.486, 5.948, 0.755, 1.124]
  at the end: w = 0.815, b = 5.175
```

::: lines
w = torch.tensor … b = torch.tensor | The two weights. `requires_grad=True` switches the recorder on
loss = … loss.backward() | Write the loss, ask for the blame. No derivative in sight
with torch.no_grad() … b -= | Change the weights without recording the change itself
if clear … w.grad, b.grad | Forget the old gradients. Later an optimizer does this with `optimizer.zero_grad()`
losses.append | `.item()` turns a tensor with one number into a plain Python number
:::

With clearing, the numbers are the same as before, to the last digit shown. Without it, the loss swings up and down forever. Every step drags along the blame of all the steps before it.

## Common mistakes

::: mistake Forgetting to clear the gradients
There is no error message. The loss just behaves strangely. Whenever a loss swings for no reason, look for `zero_grad()` first.
:::

- **`reshape` where `permute` was needed.** The shape is right, the data is scrambled, and nobody warns you.
- **Shapes `[n]` and `[n, 1]` in one subtraction.** [Broadcasting](#/learn/numpy-broadcasting) turns that into a table of $n \times n$ differences. PyTorch's loss functions print a warning. Read it.
- **Keeping `loss` instead of `loss.item()` in a list.** Each stored loss holds on to its whole recording, and the memory fills up.
- **Mixing types.** `float64` data from pandas meets `float32` weights: “expected Float but found Double”. Add `dtype=torch.float32`.

## Try it yourself

```exercise
{"id":"size","level":1,"q":"A batch of pictures has the shape $[8, 3, 32, 32]$. How many numbers does it hold?","answer":24576,"tolerance":0.5,"slips":[{"value":3072,"say":"That is one picture. The batch has 8 of them."},{"value":75,"say":"Multiply the lengths. Do not add them."}],"hints":["One picture: $3\\cdot32\\cdot32 = 3072$."],"solution":["$8\\cdot3\\cdot32\\cdot32 = 24576$. As float32 with 4 bytes each, that is about 98 kB."]}
```

```exercise
{"id":"product","level":2,"q":"`X` has the shape $[64, 784]$ and `W` has the shape $[784, 10]$. How many numbers are in `(X @ W).mean(dim=0)`?","answer":10,"tolerance":0.1,"slips":[{"value":640,"say":"That is the size of `X @ W`. Averaging over dim 0 removes the 64."},{"value":64,"say":"`dim=0` is the axis that disappears, not the one that stays."}],"hints":["`X @ W` has the shape $[64, 10]$.","Averaging over dim 0 leaves one number for each column."],"solution":["$[64,784]\\cdot[784,10] = [64, 10]$.","The average over the 64 rows has the shape $[10]$, so 10 numbers."]}
```

```exercise
{"id":"three","level":3,"q":"$w = 2$, and the loss is $(3w - 4)^2$. You calculate the loss and call `backward()` three times in a row, always without clearing and without changing $w$. What is `w.grad`?","answer":36,"tolerance":0.01,"slips":[{"value":12,"say":"That is one call. The gradients of all three calls are added."},{"value":1728,"say":"They are added, not multiplied."},{"value":4,"say":"You found the loss, or forgot the inner slope 3."}],"hints":["The difference is $3\\cdot2 - 4 = 2$.","One call gives $2\\cdot2\\cdot3 = 12$."],"solution":["The slope is $2\\cdot(3w-4)\\cdot3 = 2\\cdot2\\cdot3 = 12$.","Three calls add up to $12 + 12 + 12 = 36$."]}
```

**A larger challenge.** In the notebook, add beak length as a second input, so that `X` has the shape `[333, 2]` and `w` the shape `[2]`. Write the prediction with `@`. Print the shape of `w.grad`. Then make the mistake on purpose: give `y` the shape `[333, 1]` and look at the shape of `X @ w - y`.

## Check your understanding

```quiz
[
 {"id":"q1","q":"`a` has the shape $[2, 6]$. Which command puts all numbers of column 0 into one row, in order?","options":[
  {"t":"`a.reshape(6, 2)`","why":"It keeps the reading order: the first row would be the first two numbers of row 0."},
  {"t":"`a.permute(1, 0)`","ok":true,"why":"The axes change places, so columns become rows."},
  {"t":"`a.mean(dim=0)`","why":"That averages the two numbers of each column into one."}]},
 {"id":"q2","q":"Why is the update of the weights written inside `with torch.no_grad():`?","options":[
  {"t":"Because the weights have no gradient","why":"They do: it was just calculated."},
  {"t":"To make the calculation more accurate","why":"The numbers are the same."},
  {"t":"Because the update itself should not be recorded as part of the model","ok":true,"why":"It is bookkeeping, not a step of the prediction. PyTorch even refuses to change such a weight in place while recording."}]},
 {"id":"q3","q":"What does `loss.backward()` change?","options":[
  {"t":"The weights","why":"It never touches them. That is the job of the update step."},
  {"t":"The `.grad` of every tensor that was marked with `requires_grad=True`","ok":true,"why":"It adds the new blame to whatever is already there."},
  {"t":"The loss","why":"The loss stays what it is until you calculate it again."}]}
]
```

## Summary

- A tensor has a shape, a dtype and a device.
- `reshape` keeps the reading order, `permute` moves the axes.
- `requires_grad=True` records, `backward()` walks back, `.grad` holds the result.
- Gradients add up, so clear them after every step.

## Further reading

- [PyTorch: Tensors](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html), the official introduction.
- [PyTorch: Automatic differentiation](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
- [Dive into Deep Learning: Data manipulation](https://d2l.ai/chapter_preliminaries/ndarray.html)
