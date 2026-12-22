## What are we learning?

How to read and write files, and what to do when something goes wrong. Real data is missing, misspelt or in the wrong folder, so this is not a side topic.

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
{"id":"valid","q":"The column holds: \"12\", \" 7 \", \"3.5\", \"4,5\", \"\", \"1e2\". For how many of these does `float(text)` succeed?","answer":4,"tolerance":0.1,"slips":[{"value":3,"say":"Check \"1e2\" again. It is scientific notation for 100. Spaces at the ends are allowed too."},{"value":5,"say":"A decimal comma is not accepted, and neither is empty text."}],"hints":["float ignores spaces at both ends.","\"1e2\" is a valid way to write 100. \"4,5\" is not a Python number."],"solution":["\"12\", \" 7 \", \"3.5\" and \"1e2\" convert, giving 12, 7, 3.5 and 100.","\"4,5\" and \"\" raise a ValueError. The first may be a European decimal, which only a person can tell you."]}
```

In the notebook: write a function that reads a file of one number per line and returns the numbers with a list of the line numbers it could not read.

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
