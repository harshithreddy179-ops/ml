## What are we learning?

Which directions a matrix leaves alone, and how to take *any* matrix apart into a turn, a stretch and another turn. These two ideas stand behind PCA, recommender systems and file compression.

After this lesson you can:

- find the directions that a matrix stretches without turning,
- read the singular values of a table, and say how many patterns it holds,
- explain how a picture can be stored with a tenth of its numbers.

## Why does it matter?

Data with 500 columns rarely contains 500 independent facts. Finding the few directions that carry most of the information is an eigenvector problem. You will use it in the lesson on [principal components](#/learn/pca) to flatten many dimensions into two, and it is the reason a photograph can shrink to a tenth of its size and still be recognised.

## The idea in plain words

Most arrows get turned when a matrix acts on them. A few special ones only get longer or shorter. Those are the [[eigenvector|eigenvectors]], and the stretch factor is the [[eigenvalue]].

::: analogy The axis of a globe
Spin a globe. Every point moves except those on the axis. The axis is the direction the rotation leaves alone, and it tells you more about the motion than any other line.
:::

## See it happen

The dashed lines show directions that do not turn. Compare the matrices.

@lab matrix {"start":"mix","eigen":true}

1. On **Symmetric**, the two lines are at right angles and lie along the axes of the ellipse.
2. **Rotate** has no such line at all. Every arrow turns.
3. On **Shear**, only one direction survives.
4. On **Flatten**, one eigenvalue is 0. That direction is destroyed.

## The mathematics

An eigenvector $v$ with eigenvalue $\lambda$ satisfies

$$
Av = \lambda v,\qquad v \ne 0
$$

::: symbols
$A$ | A | the matrix, the movement we are looking at
$v$ | v | an eigenvector: a direction that is not turned
$\lambda$ | lambda | its eigenvalue, a plain number: how many times longer the arrow gets
$v \ne 0$ | v is not zero | the arrow without any length does not count
:::

Rewrite it as $(A-\lambda I)v = 0$. A nonzero $v$ can be sent to zero only by a matrix that flattens space, so $\det(A-\lambda I) = 0$. For 2 by 2 matrices that is a quadratic equation.

**Symmetric matrices are the friendly case.** If $A = A^\top$, all eigenvalues are real and the eigenvectors can be chosen at right angles to each other. Covariance matrices and Hessians are symmetric, so this is the case you will meet most.

::: check Without any formula: which directions does $\begin{bmatrix}3&0\\0&5\end{bmatrix}$ leave alone?
Look at the columns. The arrow $[1, 0]$ lands on $[3, 0]$ and the arrow $[0, 1]$ on $[0, 5]$. So the two axes are the eigenvectors, and the eigenvalues are 3 and 5. When everything beside the diagonal is zero, you can read the answer off.
:::

**[[svd|Singular value decomposition]].** Eigenvectors need a square matrix, and some matrices have none that are real. The SVD exists for *every* matrix, of any shape:

$$
A = U\,\Sigma\,V^\top
$$

::: symbols
$V^\top$ | V transpose | the first turn. It lines up the most important input direction with the first axis
$\Sigma$ | capital sigma | a table that is zero except on its diagonal. The singular values stand there: the stretch
$U$ | U | the second turn
$\sigma_1\ge\sigma_2$ | sigma one is at least sigma two | the singular values are listed from large to small
:::

Read from the right: $V^\top$ turns, $\Sigma$ stretches along the axes, $U$ turns again. The stretch factors $\sigma_1\ge\sigma_2\ge\dots\ge 0$ are the [[singular-value|singular values]]. In the picture, the unit circle becomes an ellipse, and the singular values are the half-lengths of its axes.

**Best approximation.** Keep only the $k$ largest singular values and you get the best possible matrix of rank $k$, measured by squared error. The part lost is exactly the sum of the squares of the values you dropped. This is the Eckart–Young theorem.

## A worked example

$A = \begin{bmatrix}2&1\\1&2\end{bmatrix}$. Solve $\det(A-\lambda I) = (2-\lambda)^2 - 1 = 0$, so $\lambda = 3$ or $\lambda = 1$.

For $\lambda=3$: $\begin{bmatrix}-1&1\\1&-1\end{bmatrix}v=0$ gives $v = [1,1]$. Check: $A[1,1] = [3,3]$. It was tripled and not turned.

For $\lambda=1$: $v = [1,-1]$, and $A[1,-1] = [1,-1]$. Unchanged. The two directions are at right angles, as promised.

## Build it from scratch

To find the strongest direction, apply the matrix again and again. Whatever you start with, the direction with the largest eigenvalue takes over. This is **power iteration**, and the first version of Google’s PageRank was exactly this on an enormous matrix.

```python Power iteration
import math

A = [[2.0, 1.0], [1.0, 2.0]]
v = [1.0, 0.0]

for step in range(1, 9):
    w = [A[0][0]*v[0] + A[0][1]*v[1], A[1][0]*v[0] + A[1][1]*v[1]]
    size = math.hypot(*w)
    v = [x / size for x in w]
    if step in (1, 2, 4, 8):
        print(f"step {step}: v = [{v[0]:.4f}, {v[1]:.4f}], stretch = {size:.4f}")
```

```output
step 1: v = [0.8944, 0.4472], stretch = 2.2361
step 2: v = [0.7809, 0.6247], stretch = 2.8636
step 4: v = [0.7158, 0.6983], stretch = 2.9982
step 8: v = [0.7072, 0.7070], stretch = 3.0000
```

::: lines
A = … v = | The matrix of the worked example, and an arrow to start with
w = | Matrix times vector, written out
size = | The length of the new arrow. `hypot` is Pythagoras
v = [x / size | Shorten the arrow to length 1, otherwise it would grow for ever. Only its direction interests us
if step in | Show four of the eight steps
:::

It settles on $[0.7071, 0.7071]$, which is $[1,1]$ scaled to length 1, with a stretch of 3.

## The same thing with a library

```python Eigenvalues, SVD and compression
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
values, vectors = np.linalg.eigh(A)      # eigh is for symmetric matrices
print(values.round(4))
print(np.allclose(A @ vectors[:, 1], values[1] * vectors[:, 1]))

rng = np.random.default_rng(0)
people, films = rng.normal(size=(100, 2)), rng.normal(size=(2, 40))
ratings = people @ films + rng.normal(0, 0.1, (100, 40))   # two hidden tastes, plus noise

U, s, Vt = np.linalg.svd(ratings, full_matrices=False)
print(s[:4].round(1))
approx = U[:, :2] * s[:2] @ Vt[:2]
error = np.linalg.norm(ratings - approx) / np.linalg.norm(ratings)
print(f"4000 numbers replaced by {100*2 + 2 + 2*40}, relative error {error:.1%}")
```

```output
[1. 3.]
True
[77.6 61.9  1.6  1.5]
4000 numbers replaced by 282, relative error 6.1%
```

::: lines
values, vectors = np.linalg.eigh | The eigenvalues from small to large, and the eigenvectors in the columns
print(np.allclose | Tests $Av = \lambda v$ for the second pair
rng = … ratings = | A hundred invented people rate forty films. Everything comes from only two hidden tastes, plus a little chance
U, s, Vt = np.linalg.svd | Takes the table apart. `s` holds the singular values
print(s[:4] | Two are large, and the rest is noise
approx = | Puts the table together again from the two strongest parts only
error = … print(f"4000 | How large is what we lost, compared with the whole table?
:::

The table has 40 columns, yet only two singular values are large. The SVD found the two hidden tastes without being told they exist.

## Common mistakes

::: mistake Reading eigenvectors from rows
NumPy returns eigenvectors as **columns**: the first is `vectors[:, 0]`. And `eigh` lists eigenvalues from smallest to largest, while `svd` goes from largest to smallest.
:::

- **Worrying about the sign.** If $v$ is an eigenvector, so is $-v$. Two libraries may disagree and both be right.
- **Expecting every matrix to have real eigenvectors.** Rotations do not. The SVD always exists.
- **Mixing up the two.** For a matrix that is not symmetric, singular values and eigenvalues are different numbers.

## Try it yourself

```exercise
{"id":"tripled","level":1,"q":"The matrix $\\begin{bmatrix}5&1\\\\2&4\\end{bmatrix}$ does not turn the arrow $[1, 1]$. What is the eigenvalue that belongs to it?","answer":6,"tolerance":0.001,"slips":[{"value":5,"say":"Multiply the whole first row by the arrow: 5 × 1 + 1 × 1."},{"value":12,"say":"Do not add the two numbers of the result. Ask how many times longer the arrow has become."}],"hints":["Multiply the matrix by [1, 1].","The result is [6, 6]."],"solution":["$A[1,1] = [5 + 1,\\; 2 + 4] = [6, 6]$.","That is 6 times $[1, 1]$, so the eigenvalue is 6."]}
```

```exercise
{"id":"kept","level":2,"q":"The singular values of a matrix are 8, 6, 0 and 0. Keeping only the first, what share of the squared size is lost? Answer as a percentage.","answer":36,"tolerance":0.1,"slips":[{"value":64,"say":"That is the share kept."},{"value":42.86,"say":"Square the singular values first."}],"hints":["The total squared size is $8^2 + 6^2$.","36 out of 100."],"solution":["$8^2 + 6^2 = 100$. Dropping the 6 loses $36$, which is 36%."]}
```

```exercise
{"id":"eig","level":3,"q":"What is the larger eigenvalue of $\\begin{bmatrix}4&2\\\\2&1\\end{bmatrix}$?","answer":5,"tolerance":0.001,"slips":[{"value":4,"say":"The diagonal gives the eigenvalues only when everything else is zero."},{"value":0,"say":"That is the smaller one."}],"hints":["Solve $(4-\\lambda)(1-\\lambda) - 4 = 0$.","It simplifies to $\\lambda^2 - 5\\lambda = 0$."],"solution":["$\\lambda^2 - 5\\lambda = \\lambda(\\lambda-5) = 0$, so the eigenvalues are 5 and 0.","The 0 tells you the matrix flattens the plane. Indeed its rows are multiples of each other."]}
```

**A larger challenge.** Load a grey photo as a matrix, keep the 5, 20 and 50 largest singular values, and look at the results. How many numbers does each version need?

## Check your understanding

```quiz
[
 {"id":"q1","q":"$Av = 0.5v$. What does $A$ do to $v$?","options":[
  {"t":"Turns it halfway round","why":"An eigenvector is not turned."},
  {"t":"Halves its length and keeps its direction","ok":true,"why":"The eigenvalue is the stretch factor."},
  {"t":"Halves all areas","why":"The determinant, the product of all eigenvalues, tells you about areas."}]},
 {"id":"q2","q":"Singular values are 50, 30, 0.2, 0.1. What does that suggest?","options":[
  {"t":"The matrix is close to one of rank 2","ok":true,"why":"Two directions carry nearly everything. The rest is mostly noise."},
  {"t":"The matrix has only 4 rows","why":"It has at least 4 rows and 4 columns, possibly many more."},
  {"t":"Something went wrong","why":"A quick drop is exactly what structured data looks like."}]},
 {"id":"q3","q":"Which matrix always has an SVD?","options":[
  {"t":"Only square ones","why":"That restriction applies to eigenvectors."},
  {"t":"Only symmetric ones","why":"Symmetry gives friendly eigenvectors, but the SVD does not need it."},
  {"t":"Every one","ok":true,"why":"Any shape, any rank."}]}
]
```

## Summary

- Eigenvectors keep their direction. Eigenvalues say by how much they stretch.
- Symmetric matrices have real eigenvalues and perpendicular eigenvectors.
- Every matrix is a turn, a stretch and a turn.
- Keeping the largest singular values gives the best small approximation.

## Further reading

- [3Blue1Brown: Eigenvectors and eigenvalues](https://www.3blue1brown.com/lessons/eigenvalues).
- [Steve Brunton: Singular value decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv), a lecture series with code.
