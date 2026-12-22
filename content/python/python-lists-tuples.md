## What are we learning?

How to keep many values in order, reach any of them, and avoid the most common surprise in Python: two names for one list.

## Lists

```python Reading a list
marks = [55, 80, 72, 91, 64]

print(marks[0], marks[-1])
print(marks[1:3])        # from position 1 up to, not including, 3
print(marks[:2], marks[3:])
print(marks[::2])        # every second item
print(len(marks), min(marks), max(marks), sum(marks) / len(marks))
print(72 in marks)
```

```output
55 64
[80, 72]
[55, 80] [91, 64]
[55, 72, 64]
5 55 91 72.4
True
```

A [[slice]] is written `start:stop:step`. The start is included and the stop is not, so `marks[:2]` and `marks[2:]` fit together with nothing lost or repeated. NumPy and pandas use the same rule.

```python Changing a list
queue = ["Asha", "Ravi"]
queue.append("Meena")
queue.insert(0, "John")
queue[1] = "Aisha"
last = queue.pop()
print(queue, "removed", last)

queue.extend(["Sara", "Imran"])
queue.remove("Ravi")
print(queue)
```

```output
['John', 'Aisha', 'Ravi'] removed Meena
['John', 'Aisha', 'Sara', 'Imran']
```

## Two names, one list

Here is the surprise. Predict the output of the last line before you reach it.

@lab tracer {"name":"alias"}

`b = a` does not copy anything. It ties a second tag to the same list, so a change through either name is seen through both. `a[:]` or `a.copy()` makes a new list.

::: idea Which types can change?
Lists, dictionaries, sets and NumPy arrays can be changed in place. They are [[mutable]]. Numbers, strings and tuples cannot, so sharing them is always safe.
:::

A copy made with `[:]` is only one level deep. If the list contains other lists, those are still shared:

```python Shallow copies
import copy

grid = [[0, 0], [0, 0]]
shallow = grid.copy()
deep = copy.deepcopy(grid)
grid[0][0] = 9
print(shallow)
print(deep)

row = [0] * 2
wrong = [row] * 3       # the same row three times
wrong[0][0] = 1
print(wrong)
right = [[0] * 2 for _ in range(3)]
right[0][0] = 1
print(right)
```

```output
[[9, 0], [0, 0]]
[[0, 0], [0, 0]]
[[1, 0], [1, 0], [1, 0]]
[[1, 0], [0, 0], [0, 0]]
```

## Sorting

```python Sorting without losing the original
marks = [55, 80, 72]
print(sorted(marks), marks)
print(sorted(marks, reverse=True))

students = [("Asha", 80), ("Ravi", 55), ("Meena", 72)]
print(sorted(students, key=lambda pair: pair[1]))
print(max(students, key=lambda pair: pair[1]))

print(marks.sort())     # sorts in place and returns None
print(marks)
```

```output
[55, 72, 80] [55, 80, 72]
[80, 72, 55]
[('Ravi', 55), ('Meena', 72), ('Asha', 80)]
('Asha', 80)
None
[55, 72, 80]
```

`key` is a function applied to each item to decide its place. `lambda pair: pair[1]` is a small function without a name.

## Tuples

A tuple is an ordered group that cannot be changed. Use a list for *many of the same kind of thing* and a tuple for *one thing with several parts*.

```python Packing and unpacking
point = (3, 4)
x, y = point
print(x, y)

x, y = y, x             # swap, with no temporary variable
print(x, y)

first, *rest = [10, 20, 30, 40]
print(first, rest)

shape = (60000, 28, 28)
count, height, width = shape
print(count, height * width)
```

```output
3 4
4 3
10 [20, 30, 40]
60000 784
```

You will see tuples every day as the *shape* of an array.

## Common mistakes

::: mistake Writing marks = marks.sort()
Methods that change a list in place return `None`. That line sorts the list and then throws it away. Write `marks.sort()` or `marks = sorted(marks)`.
:::

- **Forgetting the comma in a one-item tuple.** `(5)` is the number 5. `(5,)` is a tuple.
- **Asking for an item past the end.** `marks[10]` raises an `IndexError`, while the slice `marks[10:20]` quietly returns an empty list.
- **Using a list as a queue for a million items.** Removing from the front moves everything else. `collections.deque` is made for that.

## Try it yourself

```exercise
{"id":"split","q":"You have a list of 250 examples. `train = data[:int(0.8 * len(data))]` and `test` is the rest. How many items are in `test`?","answer":50,"tolerance":0.1,"slips":[{"value":200,"say":"That is the training part."},{"value":49,"say":"Slices fit together exactly. Nothing is lost between [:200] and [200:]."}],"hints":["What is 0.8 × 250?","The rest starts at position 200 and goes to the end."],"solution":["`int(0.8 * 250)` is 200, so `train` has positions 0 to 199.","`data[200:]` has $250 - 200 = 50$ items."]}
```

In the notebook: given a list of marks, build a new list with each mark minus the average. Check that the new list sums to zero, or very nearly. Why only nearly?

## Check your understanding

```quiz
[
 {"id":"q1","q":"`a = [1, 2]`, `b = a`, `b = b + [3]`. What is `a`?","options":[
  {"t":"`[1, 2]`","ok":true,"why":"`b + [3]` builds a new list, and b is tied to it. The original is untouched. `b.append(3)` would have changed a."},
  {"t":"`[1, 2, 3]`","why":"That would happen with `b.append(3)`. Here + makes a new list."},
  {"t":"`[3]`","why":"Nothing assigns that to a."}]},
 {"id":"q2","q":"Which gives the last three items of `v`?","options":[
  {"t":"`v[3:]`","why":"That skips the first three."},
  {"t":"`v[:-3]`","why":"That is everything except the last three."},
  {"t":"`v[-3:]`","ok":true,"why":"Start three from the end and go to the end."}]},
 {"id":"q3","q":"Why use a tuple for an image size such as (28, 28)?","options":[
  {"t":"It is one thing with two parts, and nothing should change it by accident","ok":true,"why":"That is what tuples say to a reader. It also lets you use the size as a dictionary key."},
  {"t":"Lists cannot hold numbers","why":"They can hold anything."},
  {"t":"Tuples sort faster","why":"Tuples cannot be sorted in place at all."}]}
]
```

## Summary

- Slices include the start and leave out the stop.
- Assignment never copies. Two names can share one list.
- `sorted` returns a new list, `.sort()` changes the old one and returns `None`.
- Tuples are fixed groups, and unpacking gives their parts names.

## Further reading

- [The Python tutorial, chapter 5](https://docs.python.org/3/tutorial/datastructures.html): data structures.
- [Ned Batchelder: facts and myths about Python names and values](https://nedbatchelder.com/text/names.html), the clearest explanation of tags and values in print.
