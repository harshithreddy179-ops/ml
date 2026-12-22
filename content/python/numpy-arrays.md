## What are we learning?

How to hold thousands of numbers in one object and work on all of them at once. [[numpy|NumPy]] arrays are the shared language of the Python data world: pandas, scikit-learn and PyTorch all speak it.

After this lesson you can:

- make an array and read its shape,
- calculate with all items at once, and select some with a condition,
- summarise a table down its columns or across its rows.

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

::: lines
import numpy as np | Load NumPy. Everybody shortens the name to `np`
a = … m = | An array made from a list, and a table made from a list of lists
print(a.shape | The shape, the number of axes, the number of items. `(3,)` is how Python writes a tuple with one number
print(a.dtype | Whole numbers stay whole. A single decimal is enough to make all items decimal
np.zeros | A table full of zeros. The inner brackets are its shape: 2 rows, 3 columns
np.arange(0, 10, 3) | `arange` works like `range`. `linspace` gives five evenly spaced values, both ends included
reshape(3, 4) | The numbers 0 to 11, poured row by row into 3 rows of 4
:::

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

::: lines
a[0] = 9.7 | The decimals are cut off, without a warning
a.astype(float) | A new array that can hold decimals
small = … print(small | `uint8` holds whole numbers from 0 to 255, the usual type for pixels. $250 + 10$ goes past the end, starts again at 0 and arrives at 4
:::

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

::: lines
print(marks + 5) … print(marks / 100) | The calculation happens to every item
print(marks >= 75) | So does the question. One true or false per item
print(marks[marks >= 75]) | The answers used as a filter: keep the items where it says true
print((marks >= 60) & | Both conditions, item by item. Each needs its own brackets
np.where | For every item: the first value if the condition is true, otherwise the second
:::

`marks >= 75` gives an array of true and false, called a [[mask]]. Using it as an index keeps only the true positions. Combine masks with `&`, `|` and `~`, with brackets round each part. The words `and` and `or` do not work here.

::: check How do you count the students with at least 60, without a loop?
`(marks >= 60).sum()`. True counts as 1 and false as 0, so the sum of a mask is a count: 3. And `(marks >= 60).mean()` is the *share*, 0.75.
:::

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

::: lines
a = np.arange(20) | The numbers 0 to 19 in 4 rows of 5
print(a[1, 2] | Row 1, column 2. Then the last row and the last column
print(a[:, 1]) | All rows, column 1
print(a[1:3, 2:]) | Rows 1 and 2, and the columns from 2 to the end
print(a[[0, 3]]) | A list of positions picks exactly these rows
:::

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

::: lines
view, copy = | The same three items, once as a window and once as a real copy
view[0] = 100 | Write through the window
print(a, copy) | The original has changed, the copy has not
:::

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

::: lines
m = np.array([[55 … [90, 60 | Two students in rows, three tests in columns
print(m.sum() | All six numbers together
print(m.mean(axis=0)) | Walk down the rows: one mean for each test
print(m.mean(axis=1)) | Walk along the columns: one mean for each student
print(m.max(axis=1) | The best mark of each student, and the *position* where it stands
print(m.std() | The [[standard-deviation]]: how far the marks typically lie from their mean
:::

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

::: lines
city = | Three spellings of two cities
clean = | From the inside out: cut the spaces, then write everything in small letters
np.unique | Every value once, and how often it occurs
np.intersect1d | In both, in either, only in the first. `isin` asks for each item of `a` whether it is also in `b`
:::

## Common mistakes

::: mistake Reading axis the wrong way round
`axis=0` does not mean “for each row”. It means “walk down the rows and collapse them”, which gives one number per column. When unsure, print the shape before and after.
:::

- **Shapes `(3,)` and `(3, 1)` are different.** The first is flat, the second is a column. scikit-learn wants inputs with two axes, so you will often write `x.reshape(-1, 1)`. The −1 means “work it out”.
- **Comparing with `==` and using the result in an `if`.** You get an array, not one answer. Use `np.array_equal` or `np.allclose`.
- **Growing an array in a loop with `np.append`.** It copies everything each time. Collect in a list and convert once.

## Try it yourself

```exercise
{"id":"cell","level":1,"q":"What is `np.arange(12).reshape(3, 4)[1, 2]`?","answer":6,"tolerance":0.001,"slips":[{"value":9,"say":"Rows come first: row 1, column 2."},{"value":1,"say":"Counting starts at 0, for rows and for columns."}],"hints":["The rows are 0 to 3, then 4 to 7, then 8 to 11.","Row 1 is the second one: 4, 5, 6, 7."],"solution":["Row 1 holds 4, 5, 6 and 7. Its column 2 is 6."]}
```

```exercise
{"id":"batch","level":2,"q":"`images` has shape `(500, 28, 28)`. What is `images.reshape(500, -1).shape[1]`?","answer":784,"tolerance":0.1,"slips":[{"value":56,"say":"The two lengths multiply, they do not add."},{"value":28,"say":"Both remaining axes are folded into one."}],"hints":["The total number of items must stay the same.","Each image has 28 × 28 values."],"solution":["$28 \\times 28 = 784$. This flattening is exactly what a simple classifier needs: one row per picture."]}
```

```exercise
{"id":"above","level":3,"q":"With `m = np.array([[55, 80, 72], [90, 60, 75]])`, what is `(m > m.mean()).sum()`?","answer":3,"tolerance":0.001,"slips":[{"value":4,"say":"One of the marks is exactly the mean, and 72 is not greater than 72."},{"value":245,"say":"That adds the marks themselves. The brackets hold true and false, and each true counts as 1."}],"hints":["The six marks add up to 432.","The mean is 72. Which marks are greater?"],"solution":["The mean is $432 / 6 = 72$.","80, 90 and 75 are greater, so the mask has three trues, and the sum is 3."]}
```

**A larger challenge.** In the notebook, make a table of 5 students and 3 tests with `np.random.default_rng(0).integers(40, 100, (5, 3))`. Find each student’s average, the hardest test, and the students above the overall average, without writing a loop.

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
