## What are we learning?

How a program chooses, and how it repeats. Together with names, that is already enough to compute anything a computer can compute.

## Choosing

```python if, elif, else
score = 67

if score >= 80:
    grade = "A"
elif score >= 60:
    grade = "B"
else:
    grade = "C"

print(grade)
```

```output
B
```

Two differences from C++. There are no braces: **the indentation is the block**, four spaces by custom. And Python stops at the *first* condition that is true, so the order of the tests matters.

Conditions combine with words:

```python and, or, not
age = 25
income = 0

print(age > 18 and income > 0)
print(age > 18 or income > 0)
print(18 <= age < 60)          # comparisons can be chained
print(bool(0), bool(""), bool([]), bool("no"))
```

```output
False
True
True
False False False True
```

Zero, empty text and empty lists count as false. Everything else counts as true, including the text `"no"`.

## Repeating over things

A `for` loop walks through a collection. You rarely need an index.

```python for loops
marks = [55, 80, 72]

for m in marks:
    print(m, "pass" if m >= 60 else "fail")

for i, m in enumerate(marks, start=1):
    print(f"student {i}: {m}")

names = ["Asha", "Ravi", "Meena"]
for name, m in zip(names, marks):
    print(name, m)
```

```output
55 fail
80 pass
72 pass
student 1: 55
student 2: 80
student 3: 72
Asha 55
Ravi 80
Meena 72
```

`range(n)` counts from 0 up to **but not including** n:

```python range
print(list(range(5)))
print(list(range(2, 6)))
print(list(range(10, 0, -3)))
```

```output
[0, 1, 2, 3, 4]
[2, 3, 4, 5]
[10, 7, 4, 1]
```

Follow a loop with a decision inside it. `passed` changes only on some rounds.

@lab tracer {"name":"loop"}

## Repeating until something happens

Use `while` when you do not know the number of rounds in advance. Training a model is a loop like this: continue until the loss stops falling.

```python Halving until it is small enough
loss = 100.0
steps = 0
while loss > 1:
    loss = loss / 2
    steps += 1
print(steps, loss)
```

```output
7 0.78125
```

`break` leaves a loop early, and `continue` skips to the next round:

```python break and continue
readings = [4.1, 3.9, None, 4.3, 99.0, 4.0]
total = count = 0
for r in readings:
    if r is None:
        continue        # a gap: skip it
    if r > 50:
        print("sensor fault at", r)
        break           # do not trust anything after this
    total += r
    count += 1
print(count, round(total / count, 2))
```

```output
sensor fault at 99.0
3 4.1
```

## Building a list in one line

Collecting results in a loop is so common that Python has a short form, the [[comprehension]]:

```python List comprehensions
marks = [55, 80, 72, 91]

scaled = [m / 100 for m in marks]
high = [m for m in marks if m >= 75]
print(scaled)
print(high)
print(sum(m >= 75 for m in marks))   # True counts as 1
```

```output
[0.55, 0.8, 0.72, 0.91]
[80, 91]
2
```

Read it aloud from the middle: *for each m in marks, if m is at least 75, keep m*. When it no longer fits comfortably on one line, write the loop.

## Common mistakes

::: mistake Changing a list while walking through it
Removing items from a list inside a `for` loop over that same list skips elements without any error. Build a new list instead.
:::

- **A while loop that never ends.** Something inside must move towards the exit. In a notebook, the stop button rescues you.
- **Expecting `range(5)` to include 5.** It has five numbers, 0 to 4.
- **Checking the wide condition first.** If `score >= 60` comes before `score >= 80`, nobody ever gets an A.

## Try it yourself

```exercise
{"id":"halving","q":"A learning rate starts at 0.8 and is halved after every round. How many rounds until it is below 0.01?","answer":7,"tolerance":0.1,"slips":[{"value":6,"say":"After six halvings it is 0.0125, which is still above 0.01."},{"value":8,"say":"One too many. Check the value after seven."}],"hints":["Write the values: 0.8, 0.4, 0.2, ...","Continue: 0.1, 0.05, 0.025, 0.0125, ..."],"solution":["After 6 halvings: $0.8 / 64 = 0.0125$.","After 7: $0.8/128 = 0.00625$, which is below 0.01. A `while rate >= 0.01` loop runs 7 times."]}
```

In the notebook: print the numbers 1 to 30, but write “fizz” for multiples of 3, “buzz” for multiples of 5, and “fizzbuzz” for both. It is an old interview question because the order of the conditions matters.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does `sum(i for i in range(4))` give?","options":[
  {"t":"10","why":"That would include 4. range(4) stops before it."},
  {"t":"4","why":"That is how many numbers there are, not their sum."},
  {"t":"6","ok":true,"why":"0 + 1 + 2 + 3."}]},
 {"id":"q2","q":"In a loop, which word skips the rest of this round and starts the next one?","options":[
  {"t":"`continue`","ok":true,"why":"The loop itself goes on."},
  {"t":"`break`","why":"That leaves the loop completely."},
  {"t":"`pass`","why":"That does nothing at all. The rest of the round still runs."}]},
 {"id":"q3","q":"What is `[x * x for x in [1, 2, 3] if x != 2]`?","options":[
  {"t":"`[1, 4, 9]`","why":"The condition removes the 2 before squaring."},
  {"t":"`[1, 9]`","ok":true,"why":"1 and 3 pass the test and are then squared."},
  {"t":"`[1, 3]`","why":"The part before `for` squares each item kept."}]}
]
```

## Summary

- Indentation is the block. The first true condition wins.
- `for` walks through collections, with `enumerate` for positions and `zip` for pairs.
- `while` repeats until a condition fails. Make sure it can fail.
- A comprehension builds a list from a loop in one readable line.

## Further reading

- [The Python tutorial, chapter 4](https://docs.python.org/3/tutorial/controlflow.html): control flow tools.
- [PEP 8](https://peps.python.org/pep-0008/), the shared style guide. Knowing it makes other people’s code easier to read.
