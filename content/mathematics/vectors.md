## What are we learning?

What a vector is, how to measure its length and direction, and the single operation that nearly every model is made of: the [[dot-product|dot product]].

After this lesson you can:

- read a list of numbers as an arrow, and an arrow as a list of numbers,
- calculate a length, a dot product and a cosine by hand,
- say what a large, a zero and a negative dot product mean.

## Why does it matter?

A student, a photo and a sentence all reach a model in the same form: a list of numbers. Once things are lists of numbers, “how similar are these two?” becomes arithmetic. Search engines, recommenders and language models ask that question billions of times a day.

## The idea in plain words

A [[vector]] is an ordered list of numbers. You can see it two ways:

- **As a record:** `[5, 7, 82]` is hours studied, hours slept and attendance.
- **As an arrow:** `[3, 1]` means go 3 right and 1 up.

Both are the same object. The record is what you have. The arrow is how you think about it.

::: analogy Two walkers and a torch
Two people walk away from the same spot. Shine a torch straight down onto the second person’s road: the first walker casts a shadow on it. The longer the shadow, the more they are going the same way. If they walk at right angles, there is no shadow at all.
:::

The dot product is the length of that shadow times the length of the road walked by the second person. With hundreds of numbers nobody can draw the arrows, but the formula does not care.

## See it happen

Drag `a` and `b`. Keep an eye on the sign of the dot product.

@lab vectors

1. Make the dot product exactly zero in two different ways.
2. Keep the angle and double the length of `a`. Which numbers change?
3. Switch to **Sum** and find `b` so that the sum is `[0, 0]`.

## The mathematics

**Adding and scaling** happen item by item: $[3,1] + [1,3] = [4,4]$ and $2\,[3,1] = [6,2]$. A set of vectors in which you can always do both without leaving is called a **vector space**. All pairs of numbers form one, and so do all lists of 784 pixel values.

**Length**, or [[norm]], is Pythagoras repeated:

$$
\lVert a\rVert = \sqrt{a_1^2 + a_2^2 + \dots + a_n^2}
$$

::: symbols
$a$ | a | the vector, a list of $n$ numbers
$a_1, a_2, \dots, a_n$ | a one, a two, up to a n | the numbers in the list, one by one
$\lVert a\rVert$ | the norm of a | its length, written between double bars
$\sqrt{\;\;}$ | the square root of | the number which, multiplied by itself, gives what stands under the sign
:::

For $a = [3, 4]$ that is $\sqrt{9 + 16} = \sqrt{25} = 5$.

**Dot product.** Multiply matching items and add:

$$
a\cdot b = \sum_{i=1}^{n} a_i b_i = \lVert a\rVert\,\lVert b\rVert\cos\varphi
$$

::: symbols
$a\cdot b$ | a dot b | the dot product: two vectors go in, one number comes out
$\sum_{i=1}^{n} a_i b_i$ | sum over i from 1 to n | multiply the first items, then the second items and so on, and add all the products
$\varphi$ | phi | the angle between the two arrows
$\cos\varphi$ | the cosine of phi | a number between −1 and 1 that depends only on that angle
:::

For $[3, 1]$ and $[1, 3]$ it is $3 \times 1 + 1 \times 3 = 6$.

The left form is how you compute it. The right form says what it means, where $\varphi$ is the angle between the arrows. The cosine is 1 when they point the same way, 0 at right angles and −1 when opposed.

::: check Without calculating: what is the dot product of [2, 0] and [0, 5]?
Zero. The first arrow goes straight to the right and the second straight up, so they stand at right angles. The calculation agrees: $2 \times 0 + 0 \times 5 = 0$. Making one of them longer changes nothing.
:::

Divide by both lengths and only the direction is left. That is [[cosine-similarity|cosine similarity]]:

$$
\cos\varphi = \frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}
$$

**Distance** between two points is the length of their difference, $\lVert a-b\rVert$.

## A worked example

Three people rate three films from 1 to 5: Asha $[5,4,1]$, Ravi $[4,5,1]$, Meena $[1,1,5]$.

- Asha · Ravi $= 20 + 20 + 1 = 41$
- Asha · Meena $= 5 + 4 + 5 = 14$
- Lengths: Asha $\sqrt{42}\approx 6.48$, Ravi $\sqrt{42}\approx 6.48$, Meena $\sqrt{27}\approx 5.20$

Cosines: $41/42 \approx 0.98$ and $14/(6.48\times 5.20) \approx 0.42$. If Ravi loved a new film, recommend it to Asha.

## Build it from scratch

```python Vector operations in plain Python
import math

def dot(a, b):
    assert len(a) == len(b), "different lengths"
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(dot(a, a))

def cosine(a, b):
    return dot(a, b) / (norm(a) * norm(b))

asha, ravi, meena = [5, 4, 1], [4, 5, 1], [1, 1, 5]
print(dot(asha, ravi), dot(asha, meena))
print(round(cosine(asha, ravi), 3), round(cosine(asha, meena), 3))
```

```output
41 14
0.976 0.416
```

::: lines
import math | Needed for the square root
def dot … return sum | `zip` makes pairs, each pair is multiplied, and `sum` adds the products. `assert` stops the program if the lists have different lengths
def norm … return math.sqrt | A vector dotted with itself is the sum of its squares. The root of that is the length
def cosine … return dot | The formula, word for word
asha, ravi, meena = | The three people of the worked example
print(dot(asha … print(round | The same numbers as by hand
:::

A linear model’s prediction is a dot product as well: `dot(weights, features) + bias`.

## The same thing with a library

```python NumPy, and a tiny search engine
import numpy as np

films = ["Space war", "Robot heart", "Farm life", "Star pilots"]
# columns: science fiction, romance, countryside
F = np.array([[0.9, 0.1, 0.0], [0.6, 0.8, 0.0], [0.0, 0.3, 0.9], [0.8, 0.0, 0.1]])
wish = np.array([1.0, 0.0, 0.0])

scores = F @ wish / (np.linalg.norm(F, axis=1) * np.linalg.norm(wish))
for i in np.argsort(-scores):
    print(f"{films[i]:12} {scores[i]:.3f}")
```

```output
Space war    0.994
Star pilots  0.992
Robot heart  0.600
Farm life    0.000
```

::: lines
films = … F = | Four invented films. Each row of `F` says how much science fiction, romance and countryside is in one film
wish = | Somebody who wants science fiction and nothing else
scores = | `F @ wish` is four dot products at once. Divided by the lengths, they become cosines
for i in np.argsort | `argsort` gives the positions in sorted order. The minus sign puts the largest first
:::

Replace the hand-made numbers by ones a neural network has learned and you have [[embedding|embeddings]] and semantic search. The last step does not change.

## Common mistakes

::: mistake Comparing raw dot products of vectors with different lengths
A long document has a large dot product with everything. If you care about direction and not size, divide by the lengths first.
:::

- **Mixing units.** A distance between `[age, income]` vectors is a distance between incomes, because income numbers are thousands of times larger. [[feature-scaling|Scale]] first.
- **Trusting pictures in high dimensions.** With hundreds of random components, almost all pairs of vectors are nearly at right angles. Two dimensions do not prepare you for that.
- **Taking the cosine of a zero vector.** Its length is 0, so the division fails.

## Try it yourself

```exercise
{"id":"dot","level":1,"q":"What is the dot product of $[2, 3, 1]$ and $[4, 0, 5]$?","answer":13,"tolerance":0.001,"slips":[{"value":15,"say":"Multiply matching items and add the products. 3 × 0 is 0."},{"value":16,"say":"3 × 0 is 0, not 3."}],"hints":["Three products: 2 × 4, 3 × 0 and 1 × 5.","Add them."],"solution":["$2 \\times 4 + 3 \\times 0 + 1 \\times 5 = 8 + 0 + 5 = 13$."]}
```

```exercise
{"id":"distance","level":2,"q":"How far apart are the points $[1, 2]$ and $[4, 6]$?","answer":5,"tolerance":0.01,"slips":[{"value":7,"say":"That is the sum of the differences, as if walking along streets. It is called Manhattan distance. Here we want the straight line."},{"value":25,"say":"Take the square root."}],"hints":["Subtract first: [3, 4].","$\\sqrt{3^2 + 4^2}$"],"solution":["$[4,6]-[1,2] = [3,4]$ and $\\sqrt{9+16} = 5$."]}
```

```exercise
{"id":"right","level":3,"q":"For which value of $k$ are $a = [2, k, 1]$ and $b = [3, -1, 4]$ at right angles?","answer":10,"tolerance":0.001,"slips":[{"value":-10,"say":"Check the sign of the middle product. It is −k."},{"value":5,"say":"Add all three products: 6 − k + 4."}],"hints":["Right angles mean a dot product of zero.","$2\\cdot3 - k + 1\\cdot4 = 0$."],"solution":["$a\\cdot b = 6 - k + 4 = 10 - k$.","This is zero when $k = 10$."]}
```

**A larger challenge.** Draw 1,000 pairs of random vectors with 2, 10, 100 and 1,000 components and plot the histogram of their cosines. What happens, and why might it be good news for storing many different meanings in one space?

## Check your understanding

```quiz
[
 {"id":"q1","q":"$a\\cdot b$ is negative. What do you know?","options":[
  {"t":"One of the vectors has a negative length","why":"Lengths are never negative."},
  {"t":"The angle between them is more than 90°","ok":true,"why":"The cosine is negative beyond a right angle."},
  {"t":"They point in exactly opposite directions","why":"That is one possibility. Any angle above 90° gives a negative result."}]},
 {"id":"q2","q":"You multiply $a$ by 3. What happens to its cosine similarity with $b$?","options":[
  {"t":"It triples","why":"The dot product triples, but so does the length you divide by."},
  {"t":"It drops to a third","why":"Both effects cancel exactly."},
  {"t":"Nothing","ok":true,"why":"Cosine similarity looks only at direction."}]},
 {"id":"q3","q":"What is the dot product of a vector with itself?","options":[
  {"t":"The square of its length","ok":true,"why":"$a\\cdot a = \\sum a_i^2 = \\lVert a\\rVert^2$."},
  {"t":"1","why":"Only if its length is 1."},
  {"t":"Its length","why":"You still need the square root."}]}
]
```

## Summary

- A vector is a list of numbers and also an arrow.
- The dot product multiplies matching items and adds. It measures agreement in direction, scaled by both lengths.
- Zero means right angles. Cosine similarity removes the lengths.
- A linear model’s prediction is one dot product plus a constant.

## Further reading

- [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra), the best visual course on this subject.
- [Mathematics for Machine Learning](https://mml-book.github.io/), a free book. Chapters 2 and 3 cover this lesson in full rigour.
