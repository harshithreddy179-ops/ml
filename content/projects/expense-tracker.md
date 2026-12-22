## The problem

Build a program that records what you spend, keeps it in a file, and answers one question at the end of the month: where did the money go? It must survive typing mistakes, because its user is a person.

## What you need

Dictionaries, functions, files and exceptions.

## The data

You make it yourself. Each entry has a date, a category and an amount. For testing, use this file with two bad lines in it:

```text expenses.csv
date,category,amount
2024-03-01,food,120
2024-03-01,travel,40
2024-03-02,Food ,85.5
2024-03-04,books,ten
2024-03-09,travel,60
2024-03-31,food,-20
```

## What you will have at the end

Three functions that each do one job, and a report that names the lines it could not use.

## Step by step

1. `parse_line(line)` turns one line into a dictionary, or raises `ValueError` with a helpful message.
2. `load(lines)` returns the good entries **and** a list of problems with their line numbers.
3. `totals(entries)` adds up each category.
4. Print a report, largest first, with percentages.
5. Add a menu with `input()` and save new entries by opening the file with `"a"`.

## The mathematics

Only shares: a category’s total divided by the grand total. Decide what happens when the grand total is zero.

## Starter code

```starter
def parse_line(line):
    """'2024-03-01,food,120' -> {'date': ..., 'category': 'food', 'amount': 120.0}"""
    ...

def load(lines):
    """Return (entries, problems). problems is a list of (line number, message)."""
    ...

def totals(entries):
    """Return {category: total}, largest total first."""
    ...
```

```tests
raw = """date,category,amount
2024-03-01,food,120
2024-03-01,travel,40
2024-03-02,Food ,85.5
2024-03-04,books,ten
2024-03-09,travel,60
2024-03-31,food,-20
""".splitlines()

assert parse_line("2024-03-01, Food ,120")["category"] == "food"
entries, problems = load(raw)
assert len(entries) == 4
assert [n for n, message in problems] == [5, 7], "line 1 is the header"
assert all(message for n, message in problems), "say what was wrong"
assert totals(entries) == {"food": 205.5, "travel": 100.0}
assert list(totals(entries)) == ["food", "travel"], "largest first"
assert totals([]) == {}
print("All tests passed")
```

## Hints

::: hint How do I get “Food ” and “food” to match?
Clean on the way in: `.strip().lower()`. If you wait until the report, you will have to remember it everywhere.
:::
::: hint How do I carry on after a bad line?
Put `parse_line` inside `try` in the loop, and add to the problem list in `except ValueError as error`. `str(error)` is the message.
:::
::: hint How do I sort a dictionary by value?
`dict(sorted(d.items(), key=lambda pair: -pair[1]))`
:::
::: solution One solution, once you have tried
```python One solution
def parse_line(line):
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 3:
        raise ValueError(f"expected 3 values, found {len(parts)}")
    date, category, amount = parts
    try:
        amount = float(amount)
    except ValueError:
        raise ValueError(f"'{amount}' is not a number") from None
    if amount <= 0:
        raise ValueError("the amount must be above zero")
    return {"date": date, "category": category.lower(), "amount": amount}

def load(lines):
    entries, problems = [], []
    for number, line in enumerate(lines, start=1):
        if number == 1 or not line.strip():
            continue
        try:
            entries.append(parse_line(line))
        except ValueError as error:
            problems.append((number, str(error)))
    return entries, problems

def totals(entries):
    sums = {}
    for e in entries:
        sums[e["category"]] = sums.get(e["category"], 0) + e["amount"]
    return dict(sorted(sums.items(), key=lambda pair: -pair[1]))

entries, problems = load(["date,category,amount", "2024-03-01,food,120", "2024-03-02,travel,40", "2024-03-04,books,ten"])
grand = sum(totals(entries).values())
for category, amount in totals(entries).items():
    print(f"{category:8}{amount:8.2f}{amount / grand:7.0%}")
print(problems)
```

```output
food      120.00    75%
travel     40.00    25%
[(4, "'ten' is not a number")]
```
:::

## Common mistakes

- Catching every exception, which also hides your own typing errors.
- Skipping bad lines silently. A report that leaves out 30% of the data without saying so is worse than none.
- Opening the file with `"w"` to add an entry. That erases it.

## Take it further

- Reject dates that do not exist, with `datetime.date.fromisoformat`.
- Compare months, and flag a category that grew by more than half.
- Rewrite `totals` with pandas in one line, and check that both agree.
