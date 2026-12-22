## What are we learning?

How a program chooses, and how it repeats. Together with names, that is already enough to compute anything a computer can compute.

After this lesson you can:

- write a program that decides with `if`, `elif` and `else`,
- repeat work with `for` and `while`, and leave a loop early,
- read and write a list built in one line.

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

::: lines
score = 67 | The value that everything depends on
if score >= 80: … grade = "A" | The colon opens a block. The line below is indented, so it belongs to the `if` and runs only when the condition is true. 67 is not at least 80, so it is skipped
elif score >= 60: … grade = "B" | Short for *else if*. It is asked only because the first test failed. This one is true, so `grade` becomes B
else: … grade = "C" | For everything that is left. Python jumps over it, because a block has already run
print(grade) | Not indented any more, so this line always runs
:::

Two differences from C++. There are no braces: **the indentation is the block**, four spaces by custom. And Python stops at the *first* condition that is true, so the order of the tests matters.

::: check A score of 85 arrives, but the test for 60 stands first. What happens?
The first true condition wins. `score >= 60` is true for 85, so the grade is B, and the test for 80 is never reached. With ranges like these, start with the strictest condition.
:::

Conditions combine with words:

```python and, or, not
age = 25
income = 0

print(age > 18 and income > 0)
print(age > 18 or income > 0)
print(not income > 0)
print(18 <= age < 60)          # comparisons can be chained
print(bool(0), bool(""), bool([]), bool("no"))
```

```output
False
True
True
True
False False False True
```

::: lines
and income | With `and`, both sides must be true
or income | With `or`, one true side is enough
not income | `not` turns true into false and false into true
18 <= age | Written as in mathematics: at least 18 and below 60
print(bool(0) | `bool(...)` shows whether Python counts a value as true or false
:::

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

::: lines
marks = | A list: several values in a fixed order, between square brackets. The next lesson is about lists
for m in marks: … print(m, "pass" | One round for each value. `m` is 55 in the first round, then 80, then 72. The `if` inside the brackets is the short form: this if true, otherwise that
for i, m in enumerate … print(f"student | `enumerate` also counts the rounds. `start=1`, because people count from one
names = … print(name, m) | `zip` walks through two lists side by side, like the two halves of a zip
:::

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

::: lines
range(5) | Five numbers, starting at 0. `list(...)` is only needed to see them all at once
range(2, 6) | From 2 up to, but not including, 6
range(10, 0, -3) | From 10 downwards in steps of 3. It stops before 0
:::

Follow a loop with a decision inside it. `passed` changes only on some rounds.

::: check How many rounds does for i in range(3, 10) make?
Seven: 3, 4, 5, 6, 7, 8, 9. Since the end is left out, the number of rounds is simply the end minus the start, $10 - 3 = 7$.
:::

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

::: lines
loss = … steps = 0 | The starting point. A counter begins at 0
while loss > 1: | Python asks this before *every* round. When the answer is no for the first time, it carries on below the loop
loss = loss / 2 | Take the old value, halve it, and tie the name to the result
steps += 1 | Short for `steps = steps + 1`
print(steps, loss) | After seven halvings, 100 has fallen below 1
:::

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

::: lines
readings = | Six measurements. `None` means that there is no value, and 99.0 cannot be right
total = count = 0 | Two names, both starting at 0
if r is None: … continue | Nothing measured: go straight to the next reading
if r > 50: … break | The sensor is broken: leave the loop for good, so 4.0 is never looked at
total += r … count += 1 | Only good readings get this far
print(count | The average of 4.1, 3.9 and 4.3
:::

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

::: lines
scaled = | For each mark, put the mark divided by 100 into a new list
high = | The `if` at the end is a filter: only marks of at least 75 get in
print(sum( | Each comparison is true or false, and true counts as 1. The sum is the number of high marks
:::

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
{"id":"adding","level":1,"q":"A program sets `total = 0`. Then the loop `for n in range(1, 5):` runs `total += n`. What is `total` at the end?","answer":10,"tolerance":0.001,"slips":[{"value":15,"say":"range(1, 5) stops before 5."},{"value":4,"say":"That is the number of rounds. Each round adds n, not 1."}],"hints":["Which values does n take?","n is 1, 2, 3 and 4."],"solution":["The total goes 0, 1, 3, 6, 10. It ends at 10."]}
```

```exercise
{"id":"halving","level":2,"q":"A learning rate starts at 0.8 and is halved after every round. How many rounds until it is below 0.01?","answer":7,"tolerance":0.1,"slips":[{"value":6,"say":"After six halvings it is 0.0125, which is still above 0.01."},{"value":8,"say":"One too many. Check the value after seven."}],"hints":["Write the values: 0.8, 0.4, 0.2, ...","Continue: 0.1, 0.05, 0.025, 0.0125, ..."],"solution":["After 6 halvings: $0.8 / 64 = 0.0125$.","After 7: $0.8/128 = 0.00625$, which is below 0.01. A `while rate >= 0.01` loop runs 7 times."]}
```

```exercise
{"id":"pairs","level":3,"q":"The loop `for a in range(1, 5):` contains a second loop, `for b in range(a, 5):`, and that one runs `print(a, b)`. How many lines are printed?","answer":10,"tolerance":0.001,"slips":[{"value":16,"say":"The inner loop starts at a, not at 1. It gets shorter in every round of the outer loop."},{"value":15,"say":"A range stops before its end, so neither a nor b ever reaches 5."}],"hints":["For a = 1, b takes the values 1, 2, 3 and 4.","For a = 2, only 2, 3 and 4 are left."],"solution":["The inner loop makes 4, 3, 2 and 1 rounds, so $4 + 3 + 2 + 1 = 10$ lines.","This pattern visits every pair once. You will meet it again when every point is compared with every other point."]}
```

**A larger challenge.** In the notebook, print the numbers 1 to 30, but write “fizz” for multiples of 3, “buzz” for multiples of 5, and “fizzbuzz” for both. It is an old interview question because the order of the conditions matters.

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
