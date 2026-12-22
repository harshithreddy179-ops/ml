## What are we learning?

How to look something up by name instead of by position, and how to ask “have I seen this before?” without searching. Dictionaries hold most of the settings, records and counts in ML code.

After this lesson you can:

- store and look up values by name in a dictionary,
- count things, and group them, in one pass,
- use a set to remove repeats and to find what two groups share.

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

::: lines
student = | Curly brackets, and pairs of *key: value*. The key is how you ask, the value is what you get
print(student["score"]) | Ask with the key, in square brackets
student["city"] = … student["hours"] = | A new key is added, an existing one gets a new value. The writing is the same
print("email" in student) | Is there such a *key*?
print(student.get | Look it up, or use this answer if it is missing
:::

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

::: lines
prices = | Three goods and what they cost
for item, price … print(f"{item:5} | `.items()` gives the pairs, one per round. `{item:5}` pads the text to five characters, so the columns line up
print(list(prices) | A dictionary on its own means its keys. `.values()` gives the other side
print(max(prices | The key whose value is largest: compare the keys by what `prices.get` returns for them
print({item: | A comprehension with curly brackets builds a new dictionary
:::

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
for word in sorted(set(text.split())):
    by_length[len(word)].append(word)
print(dict(by_length))
```

```output
[('to', 2), ('be', 2)]
2 0
{2: ['be', 'or', 'to'], 3: ['not']}
```

::: lines
from collections import | Take two ready-made tools from Python’s library
counts = Counter | `split()` cuts the text into words at the spaces. `Counter` counts them
print(counts.most_common(2)) | The two most frequent words with their counts
print(counts["to"] | A word that never appeared counts 0, without an error
by_length = … append(word) | `defaultdict(list)` supplies an empty list for every new key. Here words are grouped by their length. `set` drops the repeats, and `sorted` puts the words in alphabetical order
print(dict(by_length)) | An ordinary dictionary prints more neatly
:::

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

::: lines
data = | The numbers from 1 to a million. The underscores only make it easier to read
for v in data: … break | Look at one item after another until the wanted one appears. It is the last, the worst case
table = set(data) | A set stores its values by their hash, like the keys of a dictionary
wanted in table | One calculation, one look
:::

The price is that keys must not change. Strings, numbers and tuples can be keys. Lists cannot.

::: check You have to check 10,000 names against a guest list of 5,000. List or set?
A set. Searching a list takes up to 5,000 comparisons per name, so up to 50 million in all. With `guests = set(names)` it is about one step per name, 10,000 in all. The change in the program is one word.
:::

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

::: lines
train = … test = | Curly brackets with single values, no pairs
print(train & test) | Who is in both? `&` stands for *and*
sorted(train | Three questions that need no loop: `|` is *or*, `-` means *without*. `sorted` gives them a fixed order, because a set has none
print(len({3 | Repeats disappear, so only 3 and 1 are left
:::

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

::: lines
order = | A dictionary with a list inside, and dictionaries inside that list
print(order["items"][0]["name"]) | Read it from left to right: the items, the first of them, its name
text = json.dumps(order) | Turns the whole thing into one piece of text, ready to be saved or sent. Notice that `True` became `true`
json.loads(text) == order | Turns the text back into Python. Nothing was lost
:::

## Common mistakes

::: mistake Writing {} for an empty set
`{}` is an empty *dictionary*. An empty set is `set()`.
:::

- **Adding or removing keys while looping over the dictionary.** Python raises a `RuntimeError`. Loop over `list(d)` instead.
- **Expecting a set to keep its order.** Sort it when order matters. Dictionaries do remember the order of insertion.
- **Repeating a key.** `{"a": 1, "a": 2}` silently keeps only the last value.

## Try it yourself

```exercise
{"id":"lookup","level":1,"q":"Given `stock = {\"rice\": 3, \"oil\": 2}`, the lines `stock[\"rice\"] += 4` and `stock[\"salt\"] = 1` are run. What is `sum(stock.values()) + stock.get(\"tea\", 0)`?","answer":10,"tolerance":0.001,"slips":[{"value":7,"say":"`+= 4` adds to the 3 that is there already."},{"value":9,"say":"Salt is a new key, and it counts too."},{"value":5,"say":"Those two lines changed the dictionary."}],"hints":["After the two lines: rice 7, oil 2, salt 1.","There is no tea, so `get` gives 0."],"solution":["The dictionary is now `{\"rice\": 7, \"oil\": 2, \"salt\": 1}`.","$7 + 2 + 1 + 0 = 10$."]}
```

```exercise
{"id":"vocab","level":2,"q":"The text is “the cat sat on the mat the end”. How many different words does it have, meaning `len(set(text.split()))`?","answer":6,"tolerance":0.1,"slips":[{"value":8,"say":"That counts every word. A set keeps repeated words once."},{"value":5,"say":"“the” still counts once."}],"hints":["Write the words down, crossing out repeats.","the, cat, sat, on, mat, end."],"solution":["There are 8 words in all, and “the” appears 3 times.","The different ones are the, cat, sat, on, mat, end: 6. In language processing this set is called the vocabulary."]}
```

```exercise
{"id":"jaccard","level":3,"q":"One customer bought {rice, oil, salt, tea}, another {oil, tea, milk}. The similarity of two sets is the size of what they share, divided by the size of both together: `len(a & b) / len(a | b)`. What is it here?","answer":0.4,"tolerance":0.001,"slips":[{"value":0.2857,"say":"Both together has no repeats. Oil and tea count once."},{"value":2,"say":"That is how many they share. Divide by the number of different items in both baskets."},{"value":0.5,"say":"Divide by the items of *both* customers together, not of the first one."}],"hints":["They share oil and tea.","Together: rice, oil, salt, tea, milk."],"solution":["Shared: oil and tea, so 2.","Together: rice, oil, salt, tea and milk, so 5.","$2 / 5 = 0.4$. This number is called the Jaccard similarity, and shops use it to find customers with similar tastes."]}
```

**A larger challenge.** In the notebook, write `invert(d)`, which turns `{"a": 1, "b": 2}` into `{1: "a", 2: "b"}`. What goes wrong when two keys share a value, and what would you return instead?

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
