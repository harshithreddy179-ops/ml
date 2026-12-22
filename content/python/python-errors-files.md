## What are we learning?

How to read and write files, and what to do when something goes wrong. Real data is missing, misspelt or in the wrong folder, so this is not a side topic.

After this lesson you can:

- read an error message and find the line that caused it,
- let a program survive bad values without hiding them,
- write a text file, read it back, and read a CSV file safely.

## Reading an error

```text A traceback
Traceback (most recent call last):
  File "scores.py", line 9, in <module>
    print(average([]))
  File "scores.py", line 4, in average
    return sum(values) / len(values)
ZeroDivisionError: division by zero
```

Read it from the bottom. The last line is *what* happened. The lines above are *where*, with the innermost call last. Here `average` divided by zero, and it was line 9 that gave it an empty list. The fault is often in the caller.

::: check The last line says KeyError: 'emial'. What probably happened?
Python looked up the key `'emial'` in a dictionary and did not find it. Look closely at the spelling: it should be `'email'`. Most errors are this small. The message shows the exact text Python tried, so read it letter by letter.
:::

| Error | Usual cause |
|---|---|
| `NameError` | A misspelt name, or a cell you have not run |
| `TypeError` | The wrong kind of value, such as text plus a number |
| `ValueError` | The right kind but an impossible value, such as `int("ten")` |
| `KeyError`, `IndexError` | No such key or position |
| `FileNotFoundError` | The wrong path, or the wrong folder |

## Handling one

```python try and except
def to_number(text):
    try:
        return float(text)
    except ValueError:
        return None

rows = ["23", "31.5", "n/a", ""]
print([to_number(r) for r in rows])
```

```output
[23.0, 31.5, None, None]
```

::: lines
try: … return float(text) | Try to turn the text into a number. If that works, the function is finished
except ValueError: … return None | If it is impossible, come here instead and return `None`, “no value”
rows = | Four pieces of text, two of them unusable
print([to_number(r) | Apply the function to each. The bad ones do not stop the program
:::

When a line inside `try` fails, Python jumps straight to a matching `except`. Watch which lines are skipped:

@lab tracer {"name":"errors"}

Catch the **specific** error you expect. A bare `except:` also swallows your typing mistakes, and you will spend an evening looking for them.

You can raise errors yourself. Failing early with a clear message is a kindness to the next person, who is usually you.

```python Raising, and cleaning up
def mean(values):
    if not values:
        raise ValueError("mean() needs at least one value")
    return sum(values) / len(values)

for data in ([2, 4], []):
    try:
        print(mean(data))
    except ValueError as error:
        print("skipped:", error)
    finally:
        print("done with", data)
```

```output
3.0
done with [2, 4]
skipped: mean() needs at least one value
done with []
```

::: lines
if not values: … raise ValueError | An empty list counts as false. `raise` stops the function here and reports the problem
for data in | Two tests: a normal list and an empty one
try: … print(mean(data)) | May fail
except ValueError as error: … print("skipped:" | Runs only after a failure. `error` holds the message
finally: … print("done with" | Runs in both cases, whatever happened
:::

## Files

```python Writing, then reading
from pathlib import Path

path = Path("marks.txt")
with open(path, "w", encoding="utf-8") as f:
    f.write("Asha,80\n")
    f.write("Ravi,55\n")
    f.write("Meena,absent\n")

with open(path, encoding="utf-8") as f:
    for line in f:
        name, mark = line.strip().split(",")
        print(name, "->", mark)

path.unlink()       # tidy up
```

```output
Asha -> 80
Ravi -> 55
Meena -> absent
```

::: lines
from pathlib import Path … path = | A `Path` describes where a file is
with open(path, "w" … f.write("Meena | Open for writing and write three lines. `\n` is the character that ends a line
with open(path, encoding="utf-8") … print(name, "->", mark) | Open for reading. A file can be walked through line by line, like a list
path.unlink() | Deletes the file again
:::

`with` closes the file even if an error happens half way. The letter says what you intend: `"r"` read, `"w"` write **and erase what was there**, `"a"` add to the end.

`line.strip()` removes the invisible newline at the end of each line. Forgetting it is why comparisons mysteriously fail.

## CSV, done properly

Splitting on commas breaks as soon as a value contains one. Use the `csv` module, or pandas later.

```python A small, robust report
import csv, io

raw = 'name,city,mark\nAsha,"Pune, MH",80\nRavi,Delhi,\nMeena,Pune,72\n'

good, bad = [], []
for number, row in enumerate(csv.DictReader(io.StringIO(raw)), start=2):
    try:
        good.append(float(row["mark"]))
    except ValueError:
        bad.append((number, row["name"]))

print("average", sum(good) / len(good), "from", len(good), "rows")
print("could not read:", bad)
```

```output
average 76.0 from 2 rows
could not read: [(3, 'Ravi')]
```

::: lines
import csv, io | `csv` knows the rules for commas and quotation marks
raw = | A small file as text. The city “Pune, MH” contains a comma, and Ravi has no mark
good, bad = [], [] | Two empty lists, for what worked and for what did not
for number, row in enumerate | `DictReader` uses the first line as names, so each row is a dictionary. Counting starts at 2, because line 1 of the file holds those names
good.append(float | May fail, because `float("")` is impossible
bad.append((number | Remember *where* it went wrong and for whom
print("average" … print("could not read:" | The result, and next to it what it does not include
:::

Notice what the program does with the bad row. It does not crash, and it does not hide it. It counts and reports. `io.StringIO` makes text behave like an open file, which is handy for small tests.

## Common mistakes

::: mistake Opening with "w" to have a look
`open(path, "w")` empties the file immediately, before you have written anything. To read, use `"r"`, or leave the letter out.
:::

- **Catching everything and carrying on.** `except Exception: pass` turns a clear error into a wrong answer.
- **Paths that work only on your machine.** Use paths relative to the project and join them with `Path("data") / "marks.csv"`.
- **Leaving out the encoding.** Names such as “Zoë” or “रवि” may come out scrambled on another computer. Say `encoding="utf-8"`.

## Try it yourself

```exercise
{"id":"flow","level":1,"q":"A list holds `[\"4\", \"x\", \"6\", \"\"]`. For each text, a program tries `total += int(text)`, and on a `ValueError` it runs `bad += 1`. Both start at 0. What is `total * 10 + bad` at the end?","answer":102,"tolerance":0.001,"slips":[{"value":101,"say":"Empty text cannot become a number either."},{"value":40,"say":"The loop goes on after an error, because it was caught."}],"hints":["Which of the four texts can become a whole number?","total is 4 + 6, and two texts fail."],"solution":["\"4\" and \"6\" work, so `total` is 10. \"x\" and \"\" fail, so `bad` is 2.","$10 \\times 10 + 2 = 102$."]}
```

```exercise
{"id":"valid","level":2,"q":"The column holds: \"12\", \" 7 \", \"3.5\", \"4,5\", \"\", \"1e2\". For how many of these does `float(text)` succeed?","answer":4,"tolerance":0.1,"slips":[{"value":3,"say":"Check \"1e2\" again. It is scientific notation for 100. Spaces at the ends are allowed too."},{"value":5,"say":"A decimal comma is not accepted, and neither is empty text."}],"hints":["float ignores spaces at both ends.","\"1e2\" is a valid way to write 100. \"4,5\" is not a Python number."],"solution":["\"12\", \" 7 \", \"3.5\" and \"1e2\" convert, giving 12, 7, 3.5 and 100.","\"4,5\" and \"\" raise a ValueError. The first may be a European decimal, which only a person can tell you."]}
```

```exercise
{"id":"report","level":3,"q":"A file has 200 rows. In 8 of them the mark is missing, and in 2 it says “absent”. The other marks add up to 13,300. Your program skips what it cannot read. By how many points is the average too low if somebody counts the skipped rows as 0 instead?","answer":3.5,"tolerance":0.01,"slips":[{"value":70,"say":"That is the average over the readable rows. How far below it is the other one?"},{"value":66.5,"say":"That is the average with zeros. Compare it with the one over the readable rows."}],"hints":["Readable rows: 200 − 10.","Compare 13300 / 190 with 13300 / 200."],"solution":["Over the readable rows: $13300 / 190 = 70$.","With zeros for the ten others: $13300 / 200 = 66.5$.","The difference is $3.5$ points. A missing value is not a zero, and a program that treats it as one lies quietly."]}
```

**A larger challenge.** In the notebook, write a function that reads a file of one number per line and returns the numbers with a list of the line numbers it could not read.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which part of a traceback should you read first?","options":[
  {"t":"The first line","why":"That is always the same sentence."},
  {"t":"The last line","ok":true,"why":"It names the error and usually says what was wrong with the value."},
  {"t":"The longest line","why":"Length means nothing here."}]},
 {"id":"q2","q":"Why is `with open(...) as f:` preferred?","options":[
  {"t":"It closes the file even when an error interrupts the block","ok":true,"why":"Otherwise text you have written may never reach the disk."},
  {"t":"It reads faster","why":"The speed is the same."},
  {"t":"It creates missing folders","why":"It does not. A missing folder still raises an error."}]},
 {"id":"q3","q":"`int(\"ten\")` raises which error?","options":[
  {"t":"`TypeError`","why":"Text is an acceptable type for int. The value is the trouble."},
  {"t":"`NameError`","why":"ten is in quotes, so Python does not look for a name."},
  {"t":"`ValueError`","ok":true,"why":"Right type, impossible value."}]}
]
```

## Summary

- Read tracebacks from the bottom.
- Catch only the errors you expect, and report what you skipped.
- `with open(...)` closes files for you. `"w"` erases first.
- Let `csv` or pandas split CSV files.

## Further reading

- [The Python tutorial, chapter 8](https://docs.python.org/3/tutorial/errors.html): errors and exceptions.
- [pathlib](https://docs.python.org/3/library/pathlib.html), the modern way to handle paths.
