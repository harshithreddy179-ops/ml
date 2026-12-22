## What are we learning?

How to look something up by name instead of by position, and how to ask “have I seen this before?” without searching. Dictionaries hold most of the settings, records and counts in ML code.

## Dictionaries

```python Keys and values
student = {"name": "Asha", "hours": 5, "score": 74}

print(student["score"])
student["city"] = "Pune"         # add
student["hours"] = 6             # replace
print(student)
print("email" in student)
print(student.get("email", "not given"))
```

```output
74
{'name': 'Asha', 'hours': 6, 'score': 74, 'city': 'Pune'}
False
not given
```

A [[dictionary]] connects keys to values. `student["email"]` would stop with a `KeyError`, while `.get` lets you say what to use instead.

```python Walking through
prices = {"rice": 60, "salt": 20, "oil": 150}

for item, price in prices.items():
    print(f"{item:5} {price:4}")

print(list(prices), sum(prices.values()))
print(max(prices, key=prices.get))
print({item: price * 2 for item, price in prices.items() if price < 100})
```

```output
rice    60
salt    20
oil    150
['rice', 'salt', 'oil'] 230
oil
{'rice': 120, 'salt': 40}
```

## Counting

This pattern is the beginning of text processing. Step through it and watch the dictionary grow.

@lab tracer {"name":"counting"}

`counts.get(word, 0)` means *the count so far, or zero*. The standard library has a ready-made version:

```python Counter and defaultdict
from collections import Counter, defaultdict

text = "to be or not to be"
counts = Counter(text.split())
print(counts.most_common(2))
print(counts["to"], counts["question"])

by_length = defaultdict(list)
for word in set(text.split()):
    by_length[len(word)].append(word)
print({k: sorted(v) for k, v in by_length.items()})
```

```output
[('to', 2), ('be', 2)]
2 0
{2: ['be', 'or', 'to'], 3: ['not']}
```

## Why lookups are fast

A list is searched from the front, so a list twice as long takes twice as long to search. A dictionary turns the key into a number, called a hash, and goes almost straight to the right place, however many entries there are.

```python Steps needed to find something
data = list(range(1, 1_000_001))
wanted = 1_000_000

steps = 0
for v in data:
    steps += 1
    if v == wanted:
        break
print("list:", steps, "comparisons")

table = set(data)
print("set: found with one lookup:", wanted in table)
```

```output
list: 1000000 comparisons
set: found with one lookup: True
```

The price is that keys must not change. Strings, numbers and tuples can be keys. Lists cannot.

## Sets

A set holds each value once and has no order. It answers questions about membership and overlap.

```python Sets
train = {"asha", "ravi", "meena", "john"}
test = {"sara", "john", "imran"}

print(train & test)              # in both
print(sorted(train | test))      # in either
print(sorted(train - test))      # only in train
print(len({3, 3, 3, 1}))
```

```output
{'john'}
['asha', 'imran', 'john', 'meena', 'ravi', 'sara']
['asha', 'meena', 'ravi']
2
```

That first line is a real check. A person in both the training and the test data is a leak, and one `&` finds it.

## Nested data and JSON

Real records are dictionaries inside lists inside dictionaries. JSON, the format most web services use, has exactly this shape.

```python From Python to JSON and back
import json

order = {"id": 17, "items": [{"name": "rice", "kg": 2}, {"name": "oil", "kg": 1}], "paid": True}
print(order["items"][0]["name"])

text = json.dumps(order)
print(text)
print(json.loads(text) == order)
```

```output
rice
{"id": 17, "items": [{"name": "rice", "kg": 2}, {"name": "oil", "kg": 1}], "paid": true}
True
```

## Common mistakes

::: mistake Writing {} for an empty set
`{}` is an empty *dictionary*. An empty set is `set()`.
:::

- **Adding or removing keys while looping over the dictionary.** Python raises a `RuntimeError`. Loop over `list(d)` instead.
- **Expecting a set to keep its order.** Sort it when order matters. Dictionaries do remember the order of insertion.
- **Repeating a key.** `{"a": 1, "a": 2}` silently keeps only the last value.

## Try it yourself

```exercise
{"id":"vocab","q":"The text is “the cat sat on the mat the end”. How many different words does it have, meaning `len(set(text.split()))`?","answer":6,"tolerance":0.1,"slips":[{"value":8,"say":"That counts every word. A set keeps repeated words once."},{"value":5,"say":"“the” still counts once."}],"hints":["Write the words down, crossing out repeats.","the, cat, sat, on, mat, end."],"solution":["There are 8 words in all, and “the” appears 3 times.","The different ones are the, cat, sat, on, mat, end: 6. In language processing this set is called the vocabulary."]}
```

In the notebook: write `invert(d)`, which turns `{"a": 1, "b": 2}` into `{1: "a", 2: "b"}`. What goes wrong when two keys share a value, and what would you return instead?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does `d.get(\"x\", 0) + 1` give when `d` is empty?","options":[
  {"t":"A KeyError","why":"`d[\"x\"]` would raise one. `.get` returns the default."},
  {"t":"1","ok":true,"why":"The key is missing, so get returns 0."},
  {"t":"None","why":"Only when no default is given does get return None."}]},
 {"id":"q2","q":"Which can be a dictionary key?","options":[
  {"t":"`[28, 28]`","why":"Lists can change, so they have no fixed hash."},
  {"t":"`{\"a\": 1}`","why":"Dictionaries can change too."},
  {"t":"`(28, 28)`","ok":true,"why":"A tuple of numbers cannot change."}]},
 {"id":"q3","q":"You must check a million times whether an ID is in a collection of 100,000. Which is best?","options":[
  {"t":"A set","ok":true,"why":"Each check takes about the same short time, whatever the size."},
  {"t":"A sorted list with `in`","why":"`in` on a list still walks from the front, sorted or not."},
  {"t":"A string joined with commas","why":"That is slow, and “12” would be found inside “4123”."}]}
]
```

## Summary

- Dictionaries map keys to values. `.get` supplies a fallback.
- Lookup by key takes about the same time for ten entries or ten million.
- Sets remove repeats and answer questions about overlap.
- JSON is nested lists and dictionaries written as text.

## Further reading

- [The Python tutorial: dictionaries](https://docs.python.org/3/tutorial/datastructures.html#dictionaries).
- [The collections module](https://docs.python.org/3/library/collections.html): Counter, defaultdict, deque.
