## What are we learning?

How to bundle data with the functions that work on it. You will not write many classes at first, but you will *use* one in every line of scikit-learn or PyTorch, so it helps to know what happens inside.

After this lesson you can:

- read a class and say what each object of it remembers,
- write a small model with `fit` and `predict` in the style of scikit-learn,
- build a new class on top of an existing one.

## An object keeps its own data

```python A class is a plan, an object is a thing built from it
class Student:
    def __init__(self, name):
        self.name = name
        self.marks = []

    def add(self, mark):
        self.marks.append(mark)

    def average(self):
        return sum(self.marks) / len(self.marks)

asha = Student("Asha")
ravi = Student("Ravi")
asha.add(80)
asha.add(74)
ravi.add(55)
print(asha.name, asha.average())
print(ravi.name, ravi.average())
```

```output
Asha 77.0
Ravi 55.0
```

::: lines
class Student: | The plan. Everything indented below belongs to it
def __init__ … self.marks = [] | Runs once for each new student. What is stored on `self` stays with that student: a name and an empty list
def add … self.marks.append | A function inside a class is called a [[method]]. This one adds a mark to *this* student’s list
def average … return sum | Another method. It uses what the object remembers
asha = Student("Asha") … ravi = | Two objects built from the same plan
asha.add(80) … ravi.add(55) | Each object has marks of its own
:::

`__init__` runs when an object is created. `self` is the object itself: `asha.add(80)` is another way of writing `Student.add(asha, 80)`. C++ programmers can read `self` as a visible `this`.

::: check After this program, how many lists of marks exist?
Two. `__init__` ran once for Asha and once for Ravi, and each time `self.marks = []` made a new list. If `marks = []` stood directly under `class Student:`, there would be only one, shared by everybody.
:::

@lab tracer {"name":"objects"}

## The class you will meet most

Every scikit-learn model follows one pattern: settings go into `__init__`, learning happens in `fit`, and answers come from `predict`. Here is a complete model in that style.

```python A model in ten lines
class MeanModel:
    """Predicts the average of what it has seen, whatever you ask."""

    def fit(self, X, y):
        self.mean_ = sum(y) / len(y)
        return self

    def predict(self, X):
        return [self.mean_ for _ in X]

model = MeanModel().fit([[1], [2], [3]], [10, 20, 60])
print(model.mean_)
print(model.predict([[5], [9]]))
```

```output
30.0
[30.0, 30.0]
```

::: lines
class MeanModel: … """Predicts | A model that needs no settings, so it has no `__init__`
def fit … self.mean_ | Learning. Here that means: work out the average of the answers and remember it
return self | Hands the object back, so that a call can follow directly
def predict … return [self.mean_ | One answer per row of `X`, always the same one
model = MeanModel().fit | Build the object and train it in one line. `X` is a list of rows, `y` holds the answers
print(model.mean_) … print(model.predict | What it has learned, and what it says about two new rows
:::

The underscore at the end of `mean_` is scikit-learn’s sign for *this was learned from data*. `return self` is what allows `MeanModel().fit(...)` in one go.

This model is not a joke. It is the baseline any real one has to beat, and the R-squared score measures exactly how much better you are than it.

## Making objects pleasant to use

Methods with double underscores let your objects work with Python’s own syntax.

```python Special methods
class Vector:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __repr__(self):
        return f"Vector({self.x}, {self.y})"

    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)

    def __eq__(self, other):
        return (self.x, self.y) == (other.x, other.y)

print(Vector(1, 2) + Vector(3, 4))
print(Vector(1, 2) == Vector(1, 2))
```

```output
Vector(4, 6)
True
```

::: lines
def __init__ | Stores the two parts of the vector
def __repr__ … return f"Vector | Decides how the object looks when it is printed
def __add__ … return Vector | Called for `+`. It returns a new vector and leaves the two old ones alone
def __eq__ … return (self.x | Called for `==`. Two vectors are equal when both parts are equal
print(Vector(1, 2) + | Now the objects can be used like numbers
:::

This is how `a + b` can mean adding whole arrays in NumPy.

For objects that mostly hold data, a dataclass writes these for you:

```python Dataclasses
from dataclasses import dataclass

@dataclass
class Settings:
    learning_rate: float = 0.1
    epochs: int = 20

print(Settings(epochs=50))
print(Settings() == Settings())
```

```output
Settings(learning_rate=0.1, epochs=50)
True
```

::: lines
@dataclass | An instruction to Python about the class below it: write `__init__`, `__repr__` and `__eq__` for me
learning_rate: … epochs: | Two named values with their types and defaults
print(Settings(epochs=50)) | Only one value given, the other keeps its default
print(Settings() == | Equal contents, so equal objects
:::

## Building on another class

A class can take over everything from another and change one part. PyTorch asks you to do this for every network.

```python Inheritance
class MeanModel:
    def fit(self, X, y):
        self.value_ = sum(y) / len(y)
        return self

    def predict(self, X):
        return [self.value_ for _ in X]

class MedianModel(MeanModel):
    def fit(self, X, y):
        self.value_ = sorted(y)[len(y) // 2]
        return self

X, y = [[1], [2], [3]], [10, 20, 600]
print(MeanModel().fit(X, y).predict([[4]]), MedianModel().fit(X, y).predict([[4]]))
```

```output
[210.0] [20]
```

::: lines
class MeanModel: … return [self.value_ | The model from before
class MedianModel(MeanModel): | The brackets say: take over everything from `MeanModel`
def fit(self, X, y): … return self | And replace only this. Sort the answers and take the one in the middle, the [[median]]
X, y = | Three examples. The last answer is extreme
print(MeanModel() | Both models are used in exactly the same way
:::

`predict` was never written for `MedianModel`. It is inherited. Notice also how one extreme value moves the mean and not the median.

## Common mistakes

::: mistake Forgetting self
Inside a method, `marks.append(mark)` looks for a separate variable called `marks`. The object’s own list is `self.marks`.
:::

- **Putting a list in the class body.** `marks = []` directly under `class Student:` is shared by all students. Create it in `__init__`.
- **Writing a class where a function will do.** If it has `__init__` and one other method, it is probably a function.
- **Calling `predict` before `fit`.** The learned attribute does not exist yet, so you get an `AttributeError`.

## Try it yourself

```exercise
{"id":"own","level":1,"q":"Using the `Student` class of this lesson: `a = Student(\"A\")`, `b = Student(\"B\")`, then `a.add(60)`, `b.add(90)` and `a.add(80)`. What is `a.average()`?","answer":70,"tolerance":0.001,"slips":[{"value":76.67,"say":"The 90 belongs to b. Each object has its own list."},{"value":60,"say":"a has two marks by now."}],"hints":["Which marks were added to a?","60 and 80."],"solution":["The list of `a` is `[60, 80]`, and the 90 is in the list of `b`.","$(60 + 80) / 2 = 70$."]}
```

```exercise
{"id":"counter","level":2,"q":"`class C:` has `__init__(self, n=0): self.n = n` and `up(self): self.n += 2; return self`. What is `C(3).up().up().n`?","answer":7,"tolerance":0.01,"slips":[{"value":4,"say":"The object starts at 3, not 0."},{"value":5,"say":"up is called twice."}],"hints":["What is self.n just after C(3)?","Each up adds 2 and returns the same object."],"solution":["It starts at 3.","Two calls add 2 each: $3 + 2 + 2 = 7$. Returning self is what allows the chain."]}
```

```exercise
{"id":"baseline","level":3,"q":"The `MeanModel` of this lesson is trained with the answers 10, 20 and 60. Then it is tested on two new rows whose true answers are 40 and 24. What is the average size of its error, ignoring signs?","answer":8,"tolerance":0.001,"slips":[{"value":2,"say":"One error is +10 and the other −6, so they partly cancel. Ignore the signs before averaging."},{"value":16,"say":"That is the sum of both errors. Take the average."}],"hints":["It always predicts the mean of its training answers, 30.","The errors are 10 and 6."],"solution":["It learned $(10 + 20 + 60) / 3 = 30$ and predicts 30 for every row.","The errors are $|40 - 30| = 10$ and $|24 - 30| = 6$. Their average is $16 / 2 = 8$.","Any real model has to do better than 8 here, otherwise its features told it nothing."]}
```

**A larger challenge.** In the notebook, write `RangeScaler` with `fit(values)`, which stores the smallest and largest, and `transform(values)`, which maps them to 0 and 1. Fit on training values and transform a test value outside the range. What do you get, and is that a bug?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What is `self`?","options":[
  {"t":"A keyword for the class","why":"It is an ordinary parameter name, and it stands for one object."},
  {"t":"A copy of the object","why":"It is the same object. Changes through self stay."},
  {"t":"The object the method was called on","ok":true,"why":"`asha.add(80)` passes asha in as self."}]},
 {"id":"q2","q":"In `model.coef_`, what does the final underscore tell you?","options":[
  {"t":"It was learned during fit","ok":true,"why":"Before fit it does not exist."},
  {"t":"It is private","why":"A *leading* underscore suggests that."},
  {"t":"It is a mistake","why":"It is a naming rule used throughout scikit-learn."}]},
 {"id":"q3","q":"Why does `MedianModel` have a `predict` method?","options":[
  {"t":"Python writes one automatically for every class","why":"Only a few basics are automatic, and predict is not one of them."},
  {"t":"It inherits it from `MeanModel`","ok":true,"why":"Anything not redefined comes from the parent class."},
  {"t":"`fit` creates it","why":"fit creates the attribute value_, not a method."}]}
]
```

## Summary

- A class is a plan, objects are built from it, and `self` is the current object.
- Models follow `__init__` for settings, `fit` to learn, `predict` to answer.
- Special methods make `+`, `==` and `print` work on your objects.
- Use a class when data and behaviour belong together. Otherwise write a function.

## Further reading

- [The Python tutorial, chapter 9](https://docs.python.org/3/tutorial/classes.html): classes.
- [scikit-learn: developing estimators](https://scikit-learn.org/stable/developers/develop.html), the conventions behind fit and predict.
