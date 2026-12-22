## What are we learning?

How to give a piece of work a name, feed it values and get a result back. Functions are how you keep a program small enough to think about.

After this lesson you can:

- write a function with inputs, default values and a result,
- say which names exist inside a call and which outside,
- hand one function to another, as machine learning libraries do all the time.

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

::: lines
def predict( | `def` defines a function. Nothing is calculated yet. `hours` must be given in every call, the other two have defaults
"""Predicted | A docstring: one sentence for people about what the function does
return | Work out this value and hand it back to whoever called
print(predict(5)) | A call. Hours is 5, so $8 \times 5 + 20 = 60$
print(predict(5, weight=10)) | The same, but with a different weight
print(predict(hours=2 | Inputs may be named. Then their order does not matter
print(predict.__doc__) | The docstring can be read by programs too. Editors show it as help
:::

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

::: lines
mean = … spread = | Names that exist only inside the function
return mean, spread | Two values with a comma between them are packed into a tuple
mean, spread = summary | And unpacked again here. These two names live outside and are different ones, even though they look the same
:::

## What happens during a call

Each call gets its own small workspace, called a frame. Names inside it are invisible outside, and it disappears when the function returns. Step through a function that calls another:

@lab tracer {"name":"calls"}

::: analogy A kitchen with a hatch
You pass ingredients through the hatch and a plate comes back. What the cook calls things inside is no concern of yours, and the cook cannot see your table.
:::

The analogy has a leak. If you pass a *list* through the hatch, the cook receives your list and not a copy. A function that changes it changes yours.

::: check Which of these changes the caller’s list: values.append(0) or values = values + [0]?
Only the first. `append` changes the list itself, and both sides hold the same list. `values + [0]` builds a *new* list, and the `=` moves only the function’s own tag to it. The caller still has the old one.
:::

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

::: lines
def numeric_slope | `f` is itself a function. `h` is a tiny step, 0.00001
return (f(x + h) | How much does the value change from just left of `x` to just right of it, per unit? That is the slope of a curve, the subject of a later lesson
def square … return x * x | An ordinary function to try it on
numeric_slope(square, 3) | `square` stands here without brackets: we hand over the function itself and do not call it
lambda x: | The same with a function that never gets a name
:::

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

::: lines
def clip | Each input says which type is expected, and `-> float` says what comes back
return max(low | From the inside out: not more than `high`, then not less than `low`
def average(*values) … return sum | The star packs all inputs into one tuple, however many there are
def train(**settings) … return settings | Two stars pack all *named* inputs into a dictionary
print(clip(1.7) | 1.7 is cut to 1, −0.2 is lifted to 0, and 0.4 may stay
:::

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

::: lines
def add(item … return basket | The empty list is made once, when Python reads this line
print(add("rice")) … print(add("salt")) | The second call still finds the rice from the first
def add_safely … return basket | `None` is the default, and a fresh list is made inside each call
:::

- **Printing inside instead of returning.** Let functions compute, and let the caller decide what to show.
- **Doing five things in one function.** If its name needs the word “and”, split it.
- **Relying on names from outside.** Pass in what the function needs. Otherwise it breaks when the notebook’s cells run in another order.

## Try it yourself

```exercise
{"id":"defaults","level":1,"q":"With `def area(width, height=2): return width * height`, what is `area(5) + area(2, height=3)`?","answer":16,"tolerance":0.001,"slips":[{"value":14,"say":"In the second call, height=3 replaces the default."},{"value":21,"say":"In the first call, height is not given, so the default 2 is used."}],"hints":["In the first call nobody says how high. What is used?","The calls give 5 × 2 and 2 × 3."],"solution":["The first call uses the default: $5 \\times 2 = 10$.","The second one gets its own height: $2 \\times 3 = 6$.","Together $10 + 6 = 16$."]}
```

```exercise
{"id":"compose","level":2,"q":"With `def f(x, k=3): return k * x + 1`, what is `f(f(2), k=2)`?","answer":15,"tolerance":0.01,"slips":[{"value":22,"say":"The outer call has k=2, not 3."},{"value":11,"say":"The inner call uses the default k=3."}],"hints":["Work out the inner call first. Which k does it use?","f(2) = 3 × 2 + 1 = 7. Now call f(7, k=2)."],"solution":["Inner: $3 \\times 2 + 1 = 7$.","Outer: $2 \\times 7 + 1 = 15$."]}
```

```exercise
{"id":"recursion","level":3,"q":"A function calls itself: `def f(n): return 1 if n <= 1 else f(n - 1) + f(n - 2)`. What is `f(6)`?","answer":13,"tolerance":0.001,"slips":[{"value":8,"say":"That is f(5). One more step."},{"value":21,"say":"That is f(7). Count again from f(0) = 1 and f(1) = 1."}],"hints":["Start from below: f(0) and f(1) are both 1.","f(2) = 2, f(3) = 3, f(4) = 5."],"solution":["Each value is the sum of the two before it: 1, 1, 2, 3, 5, 8, 13. So `f(6)` is 13.","Python works from the top instead, and calculates `f(2)` five times on the way. Remembering earlier results would save that work."]}
```

**A larger challenge.** In the notebook, write `standardise(values)`, which returns each value minus the mean, divided by the [[standard-deviation|standard deviation]]. Test it on a list whose values are all equal. What should it do?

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
