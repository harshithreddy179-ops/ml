## What are we learning?

What a matrix *does*, why matrix multiplication has its odd rule, and what it means for a matrix to have no inverse.

## Why does it matter?

A dataset is a matrix. A layer of a neural network is a matrix. Rotating a photo is a matrix. Graphics cards became the engines of AI because they multiply matrices quickly.

## The idea in plain words

A [[matrix]] is a table of numbers with rows and columns. But look at it as a machine: a vector goes in, another vector comes out.

In two dimensions you can watch the machine work on the whole plane at once. It stretches, turns, flips or squashes, and it always keeps straight lines straight and the centre in place. That is called a **linear transformation**.

::: idea Read the columns
The first column says where the arrow $[1,0]$ lands. The second says where $[0,1]$ lands. Every other point is built from those two, so these four numbers determine everything.
:::

## See it happen

Drag the two arrow tips. The blue one is the first column and the orange one is the second.

@lab matrix {"start":"identity"}

1. Build a rotation by a quarter turn. What are the four numbers?
2. Put both arrows on the same line. The plane collapses.
3. Swap the two arrows. The square turns orange because the plane has been turned over.

## The mathematics

**Matrix times vector.** Each output number is the dot product of one row with the input:

$$
\begin{bmatrix}1&2\\3&4\end{bmatrix}\begin{bmatrix}5\\6\end{bmatrix}=\begin{bmatrix}1\cdot5+2\cdot6\\3\cdot5+4\cdot6\end{bmatrix}=\begin{bmatrix}17\\39\end{bmatrix}
$$

It is also a mixture of the columns: $5$ of the first plus $6$ of the second. Both readings are useful.

**Matrix times matrix.** $AB$ means *do $B$ first, then $A$*. Its columns are $A$ applied to the columns of $B$, which gives the familiar rule: item $(i,j)$ is row $i$ of $A$ dotted with column $j$ of $B$.

$$
(AB)_{ij}=\sum_k A_{ik}B_{kj}
$$

An $m\times n$ matrix times an $n\times p$ one is $m\times p$. Order matters: turning and then stretching is not stretching and then turning.

**Transpose** $A^\top$ swaps rows and columns, and $(AB)^\top = B^\top A^\top$.

**Determinant.** The factor by which areas grow. For a 2 by 2 matrix it is

$$
\det\begin{bmatrix}a&b\\c&d\end{bmatrix}=ad-bc
$$

Negative means the plane was turned over. **Zero means it was flattened**: different inputs give the same output, so no machine can undo it.

**Inverse.** If the [[determinant]] is not zero there is a matrix $A^{-1}$ with $A^{-1}A = I$, where $I$ is the identity, the matrix that does nothing.

**Rank** is the number of dimensions that survive. A table with a “price in rupees” column and a “price in paise” column has a lower rank than it seems, since one column repeats the other.

## A worked example

Two teas and three samosas cost 80. Four teas and one samosa cost 60. In matrix form:

$$
\begin{bmatrix}2&3\\4&1\end{bmatrix}\begin{bmatrix}t\\s\end{bmatrix}=\begin{bmatrix}80\\60\end{bmatrix},\qquad \det = 2\cdot1-3\cdot4=-10
$$

The determinant is not zero, so there is exactly one answer:

$$
\begin{bmatrix}t\\s\end{bmatrix}=\frac{1}{-10}\begin{bmatrix}1&-3\\-4&2\end{bmatrix}\begin{bmatrix}80\\60\end{bmatrix}=\begin{bmatrix}10\\20\end{bmatrix}
$$

Tea is 10, a samosa is 20. If the second order had been 4 teas and 6 samosas for 160, the determinant would be 0: it only repeats the first order and tells you nothing new.

## Build it from scratch

```python Matrix multiplication with loops
def matmul(A, B):
    rows, inner, cols = len(A), len(B), len(B[0])
    assert len(A[0]) == inner, "inner sizes must match"
    out = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        for j in range(cols):
            for k in range(inner):
                out[i][j] += A[i][k] * B[k][j]
    return out

turn = [[0, -1], [1, 0]]        # a quarter turn
stretch = [[2, 0], [0, 1]]      # twice as wide
print("turn, then stretch:", matmul(stretch, turn))
print("stretch, then turn:", matmul(turn, stretch))
```

```output
turn, then stretch: [[0, -2], [1, 0]]
stretch, then turn: [[0, -1], [2, 0]]
```

Three nested loops: multiplying two $n\times n$ matrices this way takes $n^3$ multiplications. Doubling the size means eight times the work, which is why hardware for it is worth so much money.

## The same thing with a library

```python Solve, do not invert
import numpy as np

A = np.array([[2.0, 3.0], [4.0, 1.0]])
b = np.array([80.0, 60.0])
print(np.linalg.solve(A, b))
print(round(np.linalg.det(A), 6), np.linalg.matrix_rank(A))

copy = np.array([[2.0, 3.0], [4.0, 6.0]])
print(np.linalg.matrix_rank(copy))
try:
    np.linalg.solve(copy, b)
except np.linalg.LinAlgError as error:
    print("cannot solve:", error)
```

```output
[10. 20.]
-10.0 2
1
cannot solve: Singular matrix
```

Textbooks write $x = A^{-1}b$. Real code calls `solve`, which is faster and loses less precision than computing the inverse and multiplying.

## Common mistakes

::: mistake Reading AB from left to right
$ABx$ applies $B$ first, because $B$ stands next to $x$. In a network, the first layer’s matrix is the one closest to the input.
:::

- **Expecting $AB = BA$.** It is rarely true, and often only one of them exists.
- **Testing `det == 0`.** Rounding makes it tiny but not zero. Look at the rank or the condition number.
- **Mixing `*` and `@` in NumPy.** `*` multiplies cell by cell.

## Try it yourself

```exercise
{"id":"det","q":"By what factor does $\\begin{bmatrix}3&1\\\\2&2\\end{bmatrix}$ multiply areas?","answer":4,"tolerance":0.001,"slips":[{"value":8,"say":"Subtract, do not add: ad − bc."},{"value":6,"say":"That is only ad. Subtract bc."}],"hints":["The determinant is $ad - bc$.","$3\\cdot2 - 1\\cdot2$"],"solution":["$3\\cdot 2 - 1\\cdot 2 = 4$. The unit square becomes a parallelogram of area 4."]}
```

```exercise
{"id":"params","q":"A network layer turns 784 inputs into 128 outputs with a matrix and one bias per output. How many learned numbers does it have?","answer":100480,"tolerance":0.5,"slips":[{"value":100352,"say":"That is the matrix. Add the 128 biases."},{"value":912,"say":"Multiply the sizes, do not add them."}],"hints":["The matrix has one number for each pair of input and output.","784 × 128, plus 128."],"solution":["$784\\times128 = 100352$ weights and 128 biases, together $100480$."]}
```

## Check your understanding

```quiz
[
 {"id":"q1","q":"A matrix has determinant 0. What follows?","options":[
  {"t":"All its numbers are zero","why":"A row that repeats another is enough."},
  {"t":"It has no inverse","ok":true,"why":"It flattens space, so different inputs share an output and cannot be told apart again."},
  {"t":"It turns the plane over","why":"That is a negative determinant."}]},
 {"id":"q2","q":"What are the columns of a 2 by 2 matrix?","options":[
  {"t":"The images of $[1,0]$ and $[0,1]$","ok":true,"why":"This is the quickest way to read any matrix."},
  {"t":"The directions that do not turn","why":"Those are eigenvectors, the subject of the next lesson."},
  {"t":"The factors by which areas grow","why":"That is one number, the determinant."}]},
 {"id":"q3","q":"$A$ is $5\\times3$ and $B$ is $3\\times2$. Which products exist?","options":[
  {"t":"Both $AB$ and $BA$","why":"For $BA$ the inner sizes would be 2 and 5."},
  {"t":"Neither","why":"For $AB$ the inner sizes are 3 and 3."},
  {"t":"Only $AB$, which is $5\\times2$","ok":true,"why":"The 3s meet and vanish."}]}
]
```

## Summary

- A matrix is a machine for vectors. Its columns say where the unit arrows go.
- $AB$ means $B$ first. Rows meet columns.
- The determinant is the area factor. Zero means information is lost for good.
- Use `solve` instead of the inverse.

## Further reading

- [3Blue1Brown: Linear transformations and matrices](https://www.3blue1brown.com/lessons/linear-transformations).
- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), Gilbert Strang’s complete lectures, free.
