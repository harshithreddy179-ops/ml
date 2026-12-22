## What are we learning?

Enough Python to store values, do arithmetic, work with text and print the result. If you have written C++, most of this will look familiar with the punctuation removed. If you have never programmed, start here anyway.

## Where to run Python

You do not have to install anything today. The button at the end of this lesson opens a notebook in Google Colab, which runs Python on a borrowed computer free of charge.

To use your own machine, install Python from [python.org](https://www.python.org/downloads/) and then the tools for this course:

```text In a terminal
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyterlab
jupyter lab
```

A [[notebook]] is a page made of cells. You run one cell, look, change it, and run it again. Machine learning work is mostly that loop.

## Names and values

```python Values have types
hours = 5
score = 72.5
name = "Asha"
passed = True

print(hours, score, name, passed)
print(type(hours), type(score), type(name), type(passed))
```

```output
5 72.5 Asha True
<class 'int'> <class 'float'> <class 'str'> <class 'bool'>
```

`=` does not state a fact. It gives a value a name. There is no need to declare a type, and the same name can later point to something else.

::: idea A name is a tag, not a box
In C++ a variable is a box with a fixed shape. In Python a value lives somewhere in memory and a name is a tag tied to it. Two tags can be tied to the same value. This matters as soon as you meet lists.
:::

Step through this program. Watch which tag moves when `a` gets a new value.

@lab tracer {"name":"names"}

## Arithmetic

```python Seven operators
print(7 + 2, 7 - 2, 7 * 2)
print(7 / 2)     # division always gives a decimal number
print(7 // 2)    # floor division: round down
print(7 % 2)     # remainder
print(7 ** 2)    # power

print(2 + 3 * 4, (2 + 3) * 4)
print(-7 // 2, -7 % 2)
```

```output
9 5 14
3.5
3
1
49
14 20
-4 1
```

The last line surprises C++ programmers. Python rounds *down*, towards minus infinity, so `-7 // 2` is −4 and the remainder is positive.

Whole numbers, `int`, can be as large as you like. Decimal numbers, `float`, are stored in 64 bits and are slightly rounded:

```python Decimals are approximate
print(2 ** 100)
print(0.1 + 0.2)
print(0.1 + 0.2 == 0.3)
print(abs((0.1 + 0.2) - 0.3) < 1e-9)
```

```output
1267650600228229401496703205376
0.30000000000000004
False
True
```

This is not a fault in Python. The number 0.1 has no exact form in binary, just as one third has none in decimal. Compare decimals by asking whether they are close, never whether they are equal.

## Text

```python Strings and f-strings
city = "Pune"
temperature = 31.4567

print(f"It is {temperature:.1f} degrees in {city}.")
print(city.upper(), city.lower(), len(city))
print(city[0], city[-1], city[1:3])
print("ma" + "ngo", "-" * 10)
print("un" in city, "Pu" in city)
```

```output
It is 31.5 degrees in Pune.
PUNE pune 4
P e un
mango ----------
True True
```

An [[f-string]] puts values into text. The part after the colon is a format: `.1f` means one decimal place. Counting positions starts at 0, and −1 means the last one.

Strings cannot be changed in place. `city.upper()` returns a *new* string and leaves the old one alone.

## Converting, and reading input

Text that looks like a number is still text:

```python Text is not a number until you convert it
a = "5"
print(a * 3)
print(int(a) * 3)
print(float("2.5") + 1)
print(str(42) + "!")
```

```output
555
15
3.5
42!
```

`input()` waits for someone to type and **always returns text**, so convert it:

```text Asking the user (try it in the notebook)
hours = float(input("Hours studied: "))
print(f"Predicted score: {8 * hours + 20:.0f}")
```

Those two lines are already a model with a weight of 8 and a bias of 20.

## Common mistakes

::: mistake Using = when you mean ==
`=` gives a name to a value. `==` asks whether two values are equal. Python stops with an error if you write `if x = 5`, which C++ would silently accept.
:::

- **Joining text and numbers with +.** `"Score: " + 72` raises a `TypeError`. Use an f-string.
- **Reading errors from the top.** The *last* line of a Python error says what went wrong. The line above it says where.
- **Naming a variable `list`, `sum` or `max`.** You lose the built-in function until you restart.

## Try it yourself

```exercise
{"id":"seconds","q":"A model trains for 10,000 seconds. In whole hours, minutes and seconds, how many minutes are left over after the whole hours? Use // and %.","answer":46,"tolerance":0.1,"slips":[{"value":166,"say":"That is all the minutes. Take the whole hours out first."},{"value":40,"say":"That is the number of seconds left over."}],"hints":["10000 // 3600 gives the whole hours. What does 10000 % 3600 give?","The remainder is 2800 seconds. Now 2800 // 60."],"solution":["`10000 // 3600` is 2 hours and `10000 % 3600` is 2800 seconds.","`2800 // 60` is 46 minutes, and `2800 % 60` is 40 seconds."]}
```

In the notebook, ask for a price and a discount in percent, and print the final price with two decimals. What does your program do if someone types “ten”? Lesson 6 will deal with that.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does `print(\"3\" * 2 + \"1\")` print?","options":[
  {"t":"`7`","why":"The 3 is in quotes, so it is text. Nothing is multiplied as a number."},
  {"t":"`331`","ok":true,"why":"`\"3\" * 2` repeats the text, and + joins the 1 to the end."},
  {"t":"An error","why":"Repeating text with a whole number and joining text with text are both allowed."}]},
 {"id":"q2","q":"After `a = 5`, `b = a`, `a = a + 1`, what is `b`?","options":[
  {"t":"5","ok":true,"why":"The third line ties the tag a to a new value, 6. The tag b stays where it was."},
  {"t":"6","why":"b is not linked to a. It was tied to the value 5."},
  {"t":"Undefined","why":"b has had a value since the second line."}]},
 {"id":"q3","q":"What type does `10 / 5` produce?","options":[
  {"t":"int, because it divides evenly","why":"The operator decides, not the numbers. Use `//` for a whole number."},
  {"t":"str","why":"Division gives numbers, never text."},
  {"t":"float","ok":true,"why":"A single slash always gives a float, here 2.0."}]}
]
```

## Summary

- Names are tags tied to values. Values have types: `int`, `float`, `str`, `bool`.
- `/` gives a decimal, `//` rounds down, `%` gives the remainder.
- Decimals are approximate. Test for closeness.
- `input()` returns text. Convert before calculating.

## Further reading

- [The Python tutorial, chapter 3](https://docs.python.org/3/tutorial/introduction.html), from the authors of the language.
- [Floating point arithmetic: issues and limitations](https://docs.python.org/3/tutorial/floatingpoint.html), the full story of 0.1.
