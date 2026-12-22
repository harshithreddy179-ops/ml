## What are we learning?

How to give a piece of work a name, feed it values and get a result back. Functions are how you keep a program small enough to think about.

## Writing one

```python A function has inputs and an output
def predict(hours, weight=8, bias=20):
    """Predicted score for a number of hours studied."""
    return weight * hours + bias

print(predict(5))
print(predict(5, weight=10))
print(predict(hours=2, bias=0))
print(predict.__doc__)
```

```output
60
70
16
Predicted score for a number of hours studied.
```

`weight=8` is a default, used when the caller says nothing. Naming arguments in the call makes it readable, and you will see that style throughout scikit-learn.

`return` hands back a value and ends the function. Without it you get `None`. **Printing is not returning**: a printed value cannot be used in the next calculation.

```python Returning several values
def summary(values):
    mean = sum(values) / len(values)
    spread = max(values) - min(values)
    return mean, spread

mean, spread = summary([55, 80, 72])
print(mean, spread)
```

```output
69.0 25
```

## What happens during a call

Each call gets its own small workspace, called a frame. Names inside it are invisible outside, and it disappears when the function returns. Step through a function that calls another:

@lab tracer {"name":"calls"}

::: analogy A kitchen with a hatch
You pass ingredients through the hatch and a plate comes back. What the cook calls things inside is no concern of yours, and the cook cannot see your table.
:::

The analogy has a leak. If you pass a *list* through the hatch, the cook receives your list and not a copy. A function that changes it changes yours.

## A function that calls itself

A function may call itself on a smaller problem, as long as some case is answered directly. This is [[recursion]]. Watch the frames pile up and then unwind.

@lab tracer {"name":"recursion"}

Decision trees are built and read this way, so it will come back.

## Functions are values too

A function can be stored, passed on and returned like any number. Gradient descent, for instance, does not care which function it is minimising:

```python Passing a function to a function
def numeric_slope(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

def square(x):
    return x * x

print(round(numeric_slope(square, 3), 4))
print(round(numeric_slope(lambda x: x**3, 2), 4))
```

```output
6.0
12.0
```

`lambda x: x**3` is a function without a name, for when it is used only once.

## Type hints and a flexible number of arguments

```python Reading real library code
def clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))

def average(*values):               # any number of values, as a tuple
    return sum(values) / len(values)

def train(**settings):              # any named settings, as a dictionary
    return settings

print(clip(1.7), clip(-0.2), clip(0.4))
print(average(2, 4, 9))
print(train(lr=0.1, epochs=5))
```

```output
1.0 0.0 0.4
5.0
{'lr': 0.1, 'epochs': 5}
```

Type hints such as `value: float` are notes for people and editors. Python does not enforce them.

## Common mistakes

::: mistake A list as a default value
`def add(item, basket=[])` creates that list **once**, when the function is defined. Every call then shares it. Use `basket=None` and create the list inside.
:::

```python The shared default, seen
def add(item, basket=[]):
    basket.append(item)
    return basket

print(add("rice"))
print(add("salt"))

def add_safely(item, basket=None):
    basket = [] if basket is None else basket
    basket.append(item)
    return basket

print(add_safely("rice"))
print(add_safely("salt"))
```

```output
['rice']
['rice', 'salt']
['rice']
['salt']
```

- **Printing inside instead of returning.** Let functions compute, and let the caller decide what to show.
- **Doing five things in one function.** If its name needs the word “and”, split it.
- **Relying on names from outside.** Pass in what the function needs. Otherwise it breaks when the notebook’s cells run in another order.

## Try it yourself

```exercise
{"id":"compose","q":"With `def f(x, k=3): return k * x + 1`, what is `f(f(2), k=2)`?","answer":15,"tolerance":0.01,"slips":[{"value":22,"say":"The outer call has k=2, not 3."},{"value":11,"say":"The inner call uses the default k=3."}],"hints":["Work out the inner call first. Which k does it use?","f(2) = 3 × 2 + 1 = 7. Now call f(7, k=2)."],"solution":["Inner: $3 \\times 2 + 1 = 7$.","Outer: $2 \\times 7 + 1 = 15$."]}
```

In the notebook: write `standardise(values)`, which returns each value minus the mean, divided by the [[standard-deviation|standard deviation]]. Test it on a list whose values are all equal. What should it do?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does `x = print(5)` leave in `x`?","options":[
  {"t":"5","why":"print shows its argument. It does not hand it back."},
  {"t":"`None`","ok":true,"why":"print returns nothing, and nothing is spelled None."},
  {"t":"The text “5”","why":"The text went to the screen, not to x."}]},
 {"id":"q2","q":"A function sets `total = 0` inside. What happens to a variable called `total` outside?","options":[
  {"t":"It becomes 0","why":"Assignment inside a function creates a local name."},
  {"t":"Python reports a clash","why":"Different frames may use the same names freely."},
  {"t":"Nothing","ok":true,"why":"The inside name lives in its own frame and disappears with it."}]},
 {"id":"q3","q":"A recursive function never stops. What is most likely missing?","options":[
  {"t":"A case that is answered without another call","ok":true,"why":"Without a base case, frames pile up until Python raises a RecursionError."},
  {"t":"A default argument","why":"Defaults have nothing to do with stopping."},
  {"t":"A docstring","why":"That only helps readers."}]}
]
```

## Summary

- Inputs in, one result out, through `return`.
- Each call has its own frame of names. Mutable arguments are shared, not copied.
- Functions are values, so you can pass one to another.
- Never use a list or dictionary as a default value.

## Further reading

- [The Python tutorial: defining functions](https://docs.python.org/3/tutorial/controlflow.html#defining-functions).
- [Python Tutor](https://pythontutor.com/), which draws frames for any short program you paste in.
