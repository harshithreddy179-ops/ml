## What are we learning?

How to hold thousands of numbers in one object and work on all of them at once. [[numpy|NumPy]] arrays are the shared language of the Python data world: pandas, scikit-learn and PyTorch all speak it.

## Why does it matter?

A Python list can hold anything, so Python must check every item before adding it to another. A NumPy array holds one type in one solid block of memory, and hands the whole job to fast compiled code. For a million numbers the difference is usually tens of times. You will write less, too, because loops disappear.

## Making arrays

```python Creation, shape and type
import numpy as np

a = np.array([1, 2, 3])
m = np.array([[1, 2, 3], [4, 5, 6]])
print(a.shape, m.shape, m.ndim, m.size)
print(a.dtype, np.array([1.5, 2]).dtype)

print(np.zeros((2, 3)))
print(np.arange(0, 10, 3), np.linspace(0, 1, 5))
print(np.arange(12).reshape(3, 4))
```

```output
(3,) (2, 3) 2 6
int64 float64
[[0. 0. 0.]
 [0. 0. 0.]]
[0 3 6 9] [0.   0.25 0.5  0.75 1.  ]
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]]
```

The [[shape]] is the most important fact about an array. `(2, 3)` means 2 rows and 3 columns. An array of 60,000 grey pictures of 28 by 28 pixels has shape `(60000, 28, 28)`.

The [[dtype]] is the type shared by every item. Whole numbers default to 64-bit integers and decimals to 64-bit floats. Deep learning mostly uses `float32`, which takes half the memory.

```python Types have consequences
import numpy as np

a = np.array([1, 2, 3])
a[0] = 9.7               # an integer array cannot hold a decimal
print(a)
print(a.astype(float) / 2)

small = np.array([250], dtype=np.uint8)
print(small + np.uint8(10))    # 8 bits stop at 255, then start again
```

```output
[9 2 3]
[4.5 1.  1.5]
[4]
```

The last line is a true story from image processing. Convert pixels to floats before doing arithmetic.

## Arithmetic without loops

```python Every item at once
import numpy as np

marks = np.array([55, 80, 72, 91])
print(marks + 5)
print(marks / 100)
print(marks >= 75)
print(marks[marks >= 75])
print((marks >= 60) & (marks < 90))
print(np.where(marks >= 60, "pass", "fail"))
```

```output
[60 85 77 96]
[0.55 0.8  0.72 0.91]
[False  True False  True]
[80 91]
[False  True  True False]
['fail' 'pass' 'pass' 'pass']
```

`marks >= 75` gives an array of true and false, called a [[mask]]. Using it as an index keeps only the true positions. Combine masks with `&`, `|` and `~`, with brackets round each part. The words `and` and `or` do not work here.

## Picking parts out

Rows come first, then columns, with a colon for “all”. Type an index and see what comes back.

@lab slicer

```python Indexing in two dimensions
import numpy as np

a = np.arange(20).reshape(4, 5)
print(a[1, 2], a[-1, -1])
print(a[:, 1])
print(a[1:3, 2:])
print(a[[0, 3]])          # chosen rows
```

```output
7 19
[ 1  6 11 16]
[[ 7  8  9]
 [12 13 14]]
[[ 0  1  2  3  4]
 [15 16 17 18 19]]
```

::: idea A slice is a view
A slice of an array is a window onto the same memory, not a copy. Change the window and the original changes. Write `.copy()` when you want independence.
:::

```python Views and copies
import numpy as np

a = np.arange(6)
view, copy = a[:3], a[:3].copy()
view[0] = 100
print(a, copy)
```

```output
[100   1   2   3   4   5] [0 1 2]
```

## Summaries, along an axis

```python Down the columns or across the rows
import numpy as np

m = np.array([[55, 80, 72],
              [90, 60, 75]])
print(m.sum(), m.mean())
print(m.mean(axis=0))     # one answer per column
print(m.mean(axis=1))     # one answer per row
print(m.max(axis=1), m.argmax(axis=1))
print(m.std().round(2))
```

```output
432 72.0
[72.5 70.  73.5]
[69. 75.]
[80 90] [1 0]
11.76
```

`axis` names the axis that **disappears**. The shape is `(2, 3)`, so `axis=0` removes the 2 and leaves 3 answers.

## Text and sets

NumPy can also clean arrays of text and compare collections:

```python String and set functions
import numpy as np

city = np.array([" Pune", "delhi", "PUNE "])
clean = np.strings.lower(np.strings.strip(city))
print(clean, np.unique(clean, return_counts=True))

a, b = np.array([1, 2, 3, 3]), np.array([3, 4])
print(np.intersect1d(a, b), np.union1d(a, b), np.setdiff1d(a, b), np.isin(a, b))
```

```output
['pune' 'delhi' 'pune'] (array(['delhi', 'pune'], dtype='<U5'), array([1, 2]))
[3] [1 2 3 4] [1 2] [False False  True  True]
```

## Common mistakes

::: mistake Reading axis the wrong way round
`axis=0` does not mean “for each row”. It means “walk down the rows and collapse them”, which gives one number per column. When unsure, print the shape before and after.
:::

- **Shapes `(3,)` and `(3, 1)` are different.** The first is flat, the second is a column. scikit-learn wants inputs with two axes, so you will often write `x.reshape(-1, 1)`. The −1 means “work it out”.
- **Comparing with `==` and using the result in an `if`.** You get an array, not one answer. Use `np.array_equal` or `np.allclose`.
- **Growing an array in a loop with `np.append`.** It copies everything each time. Collect in a list and convert once.

## Try it yourself

```exercise
{"id":"batch","q":"`images` has shape `(500, 28, 28)`. What is `images.reshape(500, -1).shape[1]`?","answer":784,"tolerance":0.1,"slips":[{"value":56,"say":"The two lengths multiply, they do not add."},{"value":28,"say":"Both remaining axes are folded into one."}],"hints":["The total number of items must stay the same.","Each image has 28 × 28 values."],"solution":["$28 \\times 28 = 784$. This flattening is exactly what a simple classifier needs: one row per picture."]}
```

In the notebook: make a table of 5 students and 3 tests with `np.random.default_rng(0).integers(40, 100, (5, 3))`. Find each student’s average, the hardest test, and the students above the overall average, without writing a loop.

## Check your understanding

```quiz
[
 {"id":"q1","q":"`a` has shape `(4, 5)`. What is the shape of `a.sum(axis=1)`?","options":[
  {"t":"`(5,)`","why":"That is axis=0, which collapses the 4 rows."},
  {"t":"`(4,)`","ok":true,"why":"Axis 1 has length 5 and disappears, leaving one sum per row."},
  {"t":"`(1, 5)`","why":"A summed axis is removed unless you ask for keepdims=True."}]},
 {"id":"q2","q":"After `b = a[2:4]` and `b[0] = 0`, what happened to `a`?","options":[
  {"t":"Nothing, b is separate","why":"That is how lists behave. Array slices share memory."},
  {"t":"All of a became 0","why":"Only one item was set."},
  {"t":"`a[2]` is now 0","ok":true,"why":"b is a view, and its position 0 is a’s position 2."}]},
 {"id":"q3","q":"Which selects values between 10 and 20?","options":[
  {"t":"`a[(a > 10) & (a < 20)]`","ok":true,"why":"Two masks combined item by item."},
  {"t":"`a[10 < a < 20]`","why":"Python turns this into `and`, which cannot judge a whole array."},
  {"t":"`a[10:20]`","why":"That selects by position, not by value."}]}
]
```

## Summary

- An array has one type and a shape. Print both when anything is odd.
- Arithmetic and comparisons act on every item. Masks select.
- `axis` names the axis that disappears.
- Slices are views, so copy when you need to.

## Further reading

- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html).
- [NumPy for MATLAB users](https://numpy.org/doc/stable/user/numpy-for-matlab-users.html), useful if that is where you come from.
