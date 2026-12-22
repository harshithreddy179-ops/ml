## What are we learning?

What NumPy does when two arrays have different shapes, and how to multiply matrices. These two rules let you write a model’s prediction for a thousand examples in a single short line.

After this lesson you can:

- predict the shape of a result before you run the line,
- standardise every column of a table without a loop,
- tell `*` from `@`, and predict for a thousand examples in one line.

## The rule for unequal shapes

Adding a number to an array works, though the number has no shape. NumPy behaves as if the number were copied into every cell. This is [[broadcasting]], and the full rule is short:

1. Line the shapes up **from the right**.
2. In each position the lengths must be equal, or one of them must be 1.
3. A length of 1, or a missing one, is stretched to match.

Otherwise NumPy raises a `ValueError`. Try the pairs. Hollow cells are the imaginary copies.

@lab shapes

```python Three common uses
import numpy as np

X = np.array([[1.0, 200.0],
              [2.0, 300.0],
              [3.0, 700.0]])

print(X - X.mean(axis=0))                    # (3, 2) - (2,)
print(X / X.sum(axis=1, keepdims=True))      # (3, 2) / (3, 1)

row, col = np.arange(1, 4), np.arange(1, 5)
print(row.reshape(3, 1) * col)               # (3, 1) * (4,) is a times table
```

```output
[[  -1. -200.]
 [   0. -100.]
 [   1.  300.]]
[[0.00497512 0.99502488]
 [0.00662252 0.99337748]
 [0.00426743 0.99573257]]
[[ 1  2  3  4]
 [ 2  4  6  8]
 [ 3  6  9 12]]
```

::: lines
X = np.array([[1.0 … [3.0, 700.0]]) | Three examples in rows, two features in columns
print(X - X.mean(axis=0)) | The column means are 2 and 400. NumPy stretches them over all three rows, so each column loses its own mean
print(X / X.sum(axis=1 | One total for each row, kept as a column. Every row is divided by its own total, so it adds up to 1
row, col = … print(row.reshape(3, 1) | A column times a row. Both are stretched, and a full table appears
:::

`keepdims=True` keeps the summed axis with length 1, so the result still lines up with the rows. Without it, shape `(3,)` would be compared with the 2 columns and fail.

::: check Do the shapes (8, 1, 6) and (7, 1) fit together, and what comes out?
Yes. From the right: 6 and 1 give 6, then 1 and 7 give 7, then 8 meets nothing and stays. The result has the shape `(8, 7, 6)`.
:::

## Standardising a table

This is [[feature-scaling|feature scaling]], one of the commonest steps in machine learning, and it is pure broadcasting:

```python Every column to mean 0 and spread 1
import numpy as np

np.set_printoptions(suppress=True)      # write 39345.1 and not 3.93e+04
rng = np.random.default_rng(1)
X = np.column_stack([rng.normal(35, 10, 500), rng.normal(40000, 9000, 500)])

Z = (X - X.mean(axis=0)) / X.std(axis=0)
print("before", X.mean(axis=0).round(1), X.std(axis=0).round(1))
print("after ", np.abs(Z.mean(axis=0)).round(6), Z.std(axis=0).round(6))
```

```output
before [   34.6 39345.1] [   9.1 9487.5]
after  [0. 0.] [1. 1.]
```

::: lines
np.set_printoptions | How numbers are shown, not what they are
rng = … X = | 500 invented people: an age around 35, and an income around 40,000. The two columns are put side by side
Z = | Two stretches in one line: take away each column’s mean, then divide by each column’s spread
print("before" | The two columns live on very different scales
print("after " | Now both have mean 0 and spread 1
:::

## Matrix multiplication

`*` multiplies cell by cell. `@` is [[matrix-multiplication|matrix multiplication]]: each cell of the answer is a row of the left times a column of the right, added up.

```python * is not @
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[0, 1], [1, 0]])
print(A * B)
print(A @ B)
print(A @ np.array([10, 1]))
```

```output
[[0 2]
 [3 0]]
[[2 1]
 [4 3]]
[12 34]
```

::: lines
A = … B = | Two small matrices
print(A * B) | Cell by cell: $1 \times 0$, $2 \times 1$, $3 \times 1$, $4 \times 0$
print(A @ B) | Rows times columns. Top left: row (1, 2) and column (0, 1) give $1 \times 0 + 2 \times 1 = 2$
print(A @ np.array([10, 1])) | Every row meets the vector: $1 \times 10 + 2 \times 1 = 12$, and $3 \times 10 + 4 \times 1 = 34$
:::

The inner lengths must agree: `(3, 2) @ (2, 4)` gives `(3, 4)`. The 2s meet and vanish.

Here is why this matters. A linear model multiplies each feature by a weight and adds a bias. With two features, one prediction is $w_1x_1 + w_2x_2 + b$, where the $x$ are the features, the $w$ their weights and $b$ is the bias. For all examples at once:

```python A thousand predictions in one line
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 3))       # 1000 examples, 3 features
w = np.array([2.0, -1.0, 0.5])
b = 4.0

pred = X @ w + b                     # (1000, 3) @ (3,) + ()
by_hand = X[0, 0]*2.0 + X[0, 1]*-1.0 + X[0, 2]*0.5 + 4.0
print(pred.shape, np.isclose(pred[0], by_hand))
```

```output
(1000,) True
```

::: lines
X = rng.normal | 1000 invented examples in rows, 3 features in columns
w = … b = | One weight for each feature, and the bias
pred = | Every row times the weights, plus the bias: 1000 predictions
by_hand = | The first example calculated the long way
print(pred.shape | `isclose` asks whether both are equal up to rounding
:::

A neural network layer is this same line, with a matrix in place of `w`.

## Random numbers you can repeat

```python A seeded generator
import numpy as np

rng = np.random.default_rng(42)
print(rng.integers(1, 7, size=5))
print(rng.normal(0, 1, size=3).round(3))
print(rng.permutation(6))

again = np.random.default_rng(42)
print(again.integers(1, 7, size=5))
```

```output
[1 5 4 3 3]
[ 0.941 -1.951 -1.302]
[5 4 0 3 1 2]
[1 5 4 3 3]
```

::: lines
rng = np.random.default_rng(42) | A generator of random numbers, started with the seed 42
print(rng.integers | Five throws of a die. The end, 7, is not included
print(rng.normal | Three values from a bell curve with centre 0 and spread 1
print(rng.permutation(6)) | The numbers 0 to 5 in a random order, useful for shuffling rows
again = … print(again | A second generator with the same seed gives the same five throws
:::

The same [[random-seed|seed]] gives the same numbers, so an experiment can be repeated exactly. Always write the seed down.

## Common mistakes

::: mistake Broadcasting when you did not mean to
Subtracting predictions of shape `(100,)` from targets of shape `(100, 1)` raises no error. It quietly builds a 100 by 100 table, and the average of its squares looks like a loss. Check shapes before you subtract.
:::

```python The silent bug
import numpy as np

y = np.array([[1.0], [2.0], [3.0]])     # (3, 1)
pred = np.array([1.0, 2.0, 3.0])        # (3,)
print((y - pred).shape, ((y - pred) ** 2).mean().round(3))
print(((y.ravel() - pred) ** 2).mean())
```

```output
(3, 3) 1.333
0.0
```

::: lines
y = … pred = | The same three numbers, once as a column and once flat
print((y - pred).shape | `(3, 1)` and `(3,)` are stretched to `(3, 3)`, so every target meets every prediction
print(((y.ravel() | `ravel` makes the column flat. Now each target meets its own prediction
:::

The prediction is perfect, yet the first line reports an error above zero.

- **Reshaping when you meant to transpose.** `reshape` keeps the reading order and reflows it. `.T` swaps rows and columns.
- **Dividing by a zero spread.** A constant column has a standard deviation of 0. Drop it, or replace the 0 by 1.

## Try it yourself

```exercise
{"id":"stretch","level":1,"q":"`A` has shape `(3, 4)` and `B` has shape `(4,)`. How many numbers are in `A + B`?","answer":12,"tolerance":0.001,"slips":[{"value":16,"say":"The arrays are not put together. B is stretched over the rows of A."},{"value":48,"say":"Stretching adds no new axis here: 4 meets 4, and 3 meets nothing."}],"hints":["Line the shapes up from the right.","The result has the shape (3, 4)."],"solution":["4 and 4 agree, and the missing length is stretched to 3.","The result has the shape `(3, 4)`, so $3 \\times 4 = 12$ numbers."]}
```

```exercise
{"id":"axes","level":2,"q":"`A` has shape `(64, 10)` and `W` has shape `(10, 32)`. How many numbers are in `A @ W`?","answer":2048,"tolerance":0.5,"slips":[{"value":20480,"say":"The inner 10 disappears."},{"value":320,"say":"That is the size of W."}],"hints":["The result has the outer lengths.","Shape (64, 32)."],"solution":["The 10s meet and vanish, so the shape is $(64, 32)$.","$64 \\times 32 = 2048$. In a network this is a batch of 64 examples going from 10 numbers to 32."]}
```

```exercise
{"id":"pairs","level":3,"q":"`P` has shape `(100, 1, 2)`: a hundred points. `Q` has shape `(1, 40, 2)`: forty others. How many numbers are in `((P - Q) ** 2).sum(axis=2)`?","answer":4000,"tolerance":0.5,"slips":[{"value":8000,"say":"That is the size before the sum. axis=2 disappears."},{"value":140,"say":"Every one of the 100 points meets every one of the 40."}],"hints":["The shape of P − Q is (100, 40, 2).","The sum removes the last axis."],"solution":["The lengths of 1 are stretched, so `P - Q` has the shape `(100, 40, 2)`.","The sum over the last axis leaves $(100, 40)$, which is $100 \\times 40 = 4000$ squared distances, one for every pair."]}
```

**A larger challenge.** In the notebook, given 5 points in a `(5, 2)` array, compute the `(5, 5)` table of distances between all pairs in one line. Hint: `P[:, None, :] - P[None, :, :]`.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which pair of shapes cannot be added?","options":[
  {"t":"`(8, 1, 6)` and `(7, 1)`","why":"From the right: 6 and 1, then 1 and 7, then 8 and nothing. All fine: (8, 7, 6)."},
  {"t":"`(3, 4)` and `(3,)`","ok":true,"why":"From the right, 4 meets 3. They differ and neither is 1."},
  {"t":"`(5, 5)` and `()`","why":"A single number goes with anything."}]},
 {"id":"q2","q":"`X` is `(100, 4)`. Which centres each column?","options":[
  {"t":"`X - X.mean(axis=0)`","ok":true,"why":"Four means, lined up with four columns."},
  {"t":"`X - X.mean(axis=1)`","why":"That gives 100 means, which do not line up with 4 columns."},
  {"t":"`X - X.mean()`","why":"One overall mean mixes columns with different units."}]},
 {"id":"q3","q":"What does `(2, 5) @ (2, 5)` give?","options":[
  {"t":"Shape `(2, 5)`","why":"That is what `*` gives."},
  {"t":"Shape `(2, 2)`","why":"You would need to transpose the second one first."},
  {"t":"An error","ok":true,"why":"The inner lengths are 5 and 2, which differ."}]}
]
```

## Summary

- Compare shapes from the right. Equal or 1 is allowed.
- `keepdims=True` keeps a result lined up with its source.
- `@` joins the inner lengths, and `X @ w + b` predicts for every row.
- Check shapes before subtracting, because broadcasting can hide a mistake.

## Further reading

- [NumPy: broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html).
- [NumPy: random generator](https://numpy.org/doc/stable/reference/random/generator.html).
