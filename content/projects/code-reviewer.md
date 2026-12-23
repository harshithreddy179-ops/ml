## The problem

Somebody has typed `<=` instead of `<`. The program still starts, and with most inputs it even works. Nothing in it is misspelled, so no tool complains. Such mistakes are the hardest to find, because you have to know what *should* stand there.

In this project you build a reviewer that points at such places. It has never been taught what `<` means. But it has read about 700,000 words of good Python: the library that came with your own Python. From this it knows what usually stands where. It is a small language model, and it reviews code without ever running it.

## What you need

[One task: guess the next token](#/learn/next-token-prediction), [dictionaries](#/learn/python-dicts-sets), and the idea of [three piles of data](#/learn/ml-workflow). About three hours. There is nothing to download, and learning takes five seconds.

## The data

The data is already on your computer. `sysconfig.get_paths()["stdlib"]` names the folder with Python’s standard library, written and checked by experienced people over thirty years. We take 274 files from it, in three piles:

- 194 files to **learn** from,
- 40 files to find out what is **usual**, so that you do not raise an alarm too often,
- 40 **unseen** files, in which you plant mistakes on purpose.

Planting is a trick worth knowing. Nobody has to search for real mistakes, and you know exactly where each one is. With another version of Python, your numbers will differ a little from ours.

## What you will have at the end

A program that reads any Python file and answers like this, and a table that says honestly how often it is right:

```text What it says about a short program
line 1: This default is shared by all calls. Use None.
line 3: “1” is unusual here. Did you mean “0”?
line 8: “<=” is unusual here. Did you mean “<”?
```

## Step by step

1. **Cut the code into words.** Python has a module for this, `tokenize`. Keep the line number of each word. Leave out comments. Replace every text by `(text)` and every number except 0 and 1 by `(number)`.
2. **Count.** Go through all files and count each run of one, two, three and four words. Rare names such as `customer_list` become `(name)`, otherwise nothing would ever repeat.
3. **Turn counts into chances.** Start with the longest run. If it is rare, lean on the shorter one. The formula is below.
4. **Try to repair.** For each sign that is often confused, such as `<`, `and`, `+`, `0`, put in the other possibilities. How much less surprising does the line become? This is how a spelling checker works.
5. **Plant mistakes** in the unseen files. How often is the best suggestion exactly the repair?
6. **Look at the false alarms.** Run the reviewer over code without planted mistakes. You will be shocked.
7. **Compare with the usual.** A change from `+=` to `=` nearly always looks good, because `=` is so frequent. So collect, on the second pile, how large the gain normally is for each pair of signs. Report only what is odd in comparison.
8. **Add rules.** Some mistakes need no statistics, for example `except:` without a name. `ast.parse` turns code into a tree that you can search. It does not run the code.

::: check Your reviewer finds half of all planted mistakes, and it also complains about half of all functions that are fine. Would you use it?
Probably not for long. After ten useless alarms, nobody reads the eleventh. For every tool that warns people, the number of false alarms decides whether it is used. That is why step 7 matters more than a better language model.
:::

## The mathematics

A run of words is long and exact, but rare. A short one is frequent, but says little. This formula, found by Witten and Bell, mixes both:

$$
P_n = \frac{c + k \cdot P_{n-1}}{t + k}
$$

::: symbols
$P_n$ | P n | the chance of a word, given the $n - 1$ words before it
$c$ | c | how often this word has followed those words
$t$ | t | how often those words were seen at all
$k$ | k | how many *different* words have followed them
$P_{n-1}$ | P n minus one | the same chance, looking back one word less
:::

If the words before were seen 100 times, always followed by the same word, then $k = 1$ and the counts decide. If they were seen 5 times with 5 different followers, half of the answer comes from the shorter run.

**The gain of a repair** is how much surprise disappears. A changed word also stands in front of the next three, so we add up four places:

$$
\text{gain} = \sum_{i=j}^{j+3} \left( \ln P_{\text{new}}(w_i) - \ln P_{\text{old}}(w_i) \right)
$$

::: symbols
$j$ | j | the place of the sign that we change
$P_{\text{old}}, P_{\text{new}}$ | P old, P new | the chances before and after the change
$\ln$ | natural logarithm | a gain of 3 means that the line has become $e^3 \approx 20$ times as likely
:::

## Starter code

`functions` and `plant` are finished. You need them for your measurements.

```starter
import ast
import io
import math
import random
import sysconfig
import textwrap
import tokenize
from bisect import bisect_left
from collections import Counter
from pathlib import Path

LIBRARY = Path(sysconfig.get_paths()["stdlib"])
FOLDERS = [".", "json", "email", "http", "logging", "asyncio", "importlib", "urllib",
           "unittest", "collections", "concurrent/futures", "multiprocessing"]
SWAPS = {"<": ["<=", ">"], "<=": ["<", ">="], ">": [">=", "<"], ">=": [">", "<="],
         "==": ["!="], "!=": ["=="], "and": ["or"], "or": ["and"], "+": ["-"], "-": ["+"],
         "0": ["1"], "1": ["0"], "True": ["False"], "False": ["True"], "+=": ["=", "-="]}
SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}
SPECIAL = {tokenize.NEWLINE: "(line)", tokenize.INDENT: "(in)", tokenize.DEDENT: "(out)",
           tokenize.STRING: "(text)"}

def tokens(code):
    """A list of (word, line), without comments. Numbers other than 0 and 1 become "(number)"."""
    # your code: tokenize.generate_tokens gives objects with .type, .string and .start
    return [(word, 1) for word in code.split()]

class Model:
    def __init__(self, texts):
        self.common = {w for w, n in Counter(w for t in texts for w, _ in t).items() if n >= 40}
        self.seen, self.before, self.kinds = Counter(), Counter(), Counter()
        # your code: count all runs of 1, 2, 3 and 4 words

    def row(self, text):
        """Three empty places in front, and rare names replaced by one word."""
        words = [w if w in self.common or not w.isidentifier() else "(name)" for w, _ in text]
        return ("(line)",) * 3 + tuple(words)

    def chance(self, run):
        """The probability of the last word of a run of four, given the three before it."""
        # your code
        return 1 / (len(self.common) + 500)

def suggestions(model, code):
    """A dictionary for each possible swap: line, old, new, gain. The largest gain comes first."""
    # your code
    return []

def usual_gains(model, codes):
    """For each pair (old, new), the sorted gains in code that is probably fine."""
    # your code
    return {}

def oddness(s, usual):
    """Which part of the usual gains for this pair is smaller than this one?"""
    # your code
    return 0

def rules(code):
    """A list of (line, sentence) for mistakes that need no statistics."""
    # your code: ast.walk(ast.parse(code)) visits every part of the program
    return []

def review(model, usual, code, limit=0.97):
    """Everything together, sorted by line."""
    # your code
    return []

def functions(code):
    lines, found = code.split("\n"), []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef) and 6 <= node.end_lineno - node.lineno < 30:
            found.append(textwrap.dedent("\n".join(lines[node.lineno - 1:node.end_lineno])))
    return found

def plant(code, rng):
    spots = [t for t in tokenize.generate_tokens(io.StringIO(code).readline)
             if t.string in SWAPS and t.type != tokenize.STRING]
    if len(spots) < 3:
        return None
    spot = rng.choice(spots)
    (line, at), new = spot.start, rng.choice(SWAPS[spot.string])
    lines = code.split("\n")
    lines[line - 1] = lines[line - 1][:at] + new + lines[line - 1][at + len(spot.string):]
    return "\n".join(lines), {"line": line, "old": new, "new": spot.string}
```

```tests
files = sorted(path for f in FOLDERS for path in (LIBRARY / f).glob("*.py"))
random.Random(0).shuffle(files)
codes = [path.read_text() for path in files]
unseen, middle, learn = codes[:40], codes[40:80], codes[80:]

words = tokens("total = 512  # a note\nif total > 0:\n    print('done')\n")
assert ("total", 2) in words and ("0", 2) in words, "each word comes with its line"
assert ("(number)", 1) in words, "512 becomes (number)"
assert not any("note" in word for word, _ in words), "comments are left out"
model = Model([tokens(code) for code in learn])
for old in [("(line)", "(line)", "if"), ("(name)", "is", "not"), ("for", "(name)", "in")]:
    total = sum(model.chance(old + (word,)) for word in model.common | {"(name)", "(number)"})
    assert 0.85 < total < 1.001, f"after {old} the chances add up to {total:.2f}"
likely, odd = (model.chance(("if", "(name)", "is", word)) for word in ("not", "in"))
assert likely > 20 * odd, "after “if (name) is”, the word “not” is much more likely than “in”"

rng = random.Random(1)
planted = [p for code in unseen for f in functions(code) if (p := plant(f, rng))]
hits = []
for code, truth in planted:
    found = suggestions(model, code)
    assert all(a["gain"] >= b["gain"] for a, b in zip(found, found[1:])), "the largest gain first"
    hits.append([all(s[k] == truth[k] for k in truth) for s in found])
first, three = (sum(any(h[:n]) for h in hits) / len(hits) for n in (1, 3))
assert first > 0.4 and three > 0.7, f"only {first:.0%} are first and {three:.0%} among three"

usual = usual_gains(model, middle)
assert oddness({"old": "+", "new": "-", "gain": 99}, usual) > 0.99, "99 is an extreme gain"
assert oddness({"old": "+", "new": "-", "gain": -99}, usual) < 0.01, "-99 is a small one"
fine = [f for code in unseen for f in functions(code) if plant(f, rng)]
odd = [any("Did you mean" in say for _, say in review(model, usual, f)) for f in fine]
assert sum(odd) / len(odd) < 0.2, f"false alarms in {sum(odd) / len(odd):.0%} of the functions"

bad = """def add(item, items=[]):
    try:
        items.append(eval(item))
    except:
        pass
    if items == None:
        return []
    return items
"""
assert {line for line, _ in rules(bad)} == {1, 3, 4, 6}, "four mistakes, in lines 1, 3, 4 and 6"
Path("proof.txt").unlink(missing_ok=True)
review(model, usual, "open('proof.txt', 'w').write('this code was run')\n")
assert not Path("proof.txt").exists(), "the reviewer must never run the code"
broken = review(model, usual, "def f(x:\n    return x\n")
assert len(broken) == 1 and broken[0][0] == 1, "code with a syntax error gets one friendly note"
print(f"All tests passed. {first:.0%} of the planted mistakes are repaired by the first suggestion,")
print(f"{three:.0%} by the first three. False alarms: {sum(odd) / len(odd):.0%} of the functions")
```

## Hints

::: hint How do I count all runs in one loop?
Turn each file into one long row with `self.row(text)`. For each place `i` from 3 on, and each `n` from 0 to 3, the run is `row[i - n:i + 1]`. The words before are `run[:-1]`. Add 1 to `seen[run]` and to `before[run[:-1]]`. If `seen[run]` was still 0, this follower is new, so add 1 to `kinds[run[:-1]]`.
:::
::: hint How do I mix the four lengths?
Begin with a tiny chance for everything, 1 divided by the number of words. Then go from the shortest run to the longest, and use the formula each time with the result of the last round. Stop as soon as the words before have never been seen.
:::
::: hint How large is the gain?
Write a small function that adds up `-log(chance)` for the places `i` to `i + 3`. Call it once with the old row and once with the changed one. The gain is the difference.
:::
::: hint How do I measure whether a gain is odd?
Sort the usual gains for the same pair of signs. `bisect_left(gains, gain)` says how many of them are smaller. Divide by their number, plus one.
:::
::: hint Which parts of the tree do I need for the rules?
Print `ast.dump(ast.parse("x == None"), indent=2)`. You will see a `Compare` with `ops` and `comparators`. For the others, look at `FunctionDef.args.defaults`, at `ExceptHandler.type` and at `Call.func`.
:::
::: solution One solution, once you have tried
```python One solution
import ast
import io
import math
import random
import sysconfig
import textwrap
import tokenize
from bisect import bisect_left
from collections import Counter
from pathlib import Path

LIBRARY = Path(sysconfig.get_paths()["stdlib"])
FOLDERS = [".", "json", "email", "http", "logging", "asyncio", "importlib", "urllib",
           "unittest", "collections", "concurrent/futures", "multiprocessing"]
SWAPS = {"<": ["<=", ">"], "<=": ["<", ">="], ">": [">=", "<"], ">=": [">", "<="],
         "==": ["!="], "!=": ["=="], "and": ["or"], "or": ["and"], "+": ["-"], "-": ["+"],
         "0": ["1"], "1": ["0"], "True": ["False"], "False": ["True"], "+=": ["=", "-="]}
SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}
SPECIAL = {tokenize.NEWLINE: "(line)", tokenize.INDENT: "(in)", tokenize.DEDENT: "(out)",
           tokenize.STRING: "(text)"}

def tokens(code):
    found = []
    for t in tokenize.generate_tokens(io.StringIO(code).readline):
        if t.type in SKIP:
            continue
        word = SPECIAL.get(t.type, t.string)
        if t.type == tokenize.NUMBER and word not in ("0", "1"):
            word = "(number)"
        found.append((word, t.start[0]))
    return found

class Model:
    def __init__(self, texts):
        self.common = {w for w, n in Counter(w for t in texts for w, _ in t).items() if n >= 40}
        self.seen, self.before, self.kinds = Counter(), Counter(), Counter()
        for text in texts:
            row = self.row(text)
            for i in range(3, len(row)):
                for n in range(4):
                    run = row[i - n:i + 1]
                    self.kinds[run[:-1]] += run not in self.seen
                    self.seen[run] += 1
                    self.before[run[:-1]] += 1

    def row(self, text):
        words = [w if w in self.common or not w.isidentifier() else "(name)" for w, _ in text]
        return ("(line)",) * 3 + tuple(words)

    def chance(self, run):
        p = 1 / (len(self.common) + 500)
        for n in range(4):
            old = run[3 - n:3]
            times, kinds = self.before[old], self.kinds[old]
            if not times:
                break
            p = (self.seen[run[3 - n:]] + kinds * p) / (times + kinds)
        return p

def suggestions(model, code):
    text = tokens(code)
    row, found = model.row(text), []
    def surprise(row, i):
        places = range(i, min(i + 4, len(row)))
        return sum(-math.log(model.chance(row[k - 3:k + 1])) for k in places)
    for i, (word, line) in enumerate(text, start=3):
        for new in SWAPS.get(word, []):
            changed = row[:i] + (new,) + row[i + 1:]
            gain = surprise(row, i) - surprise(changed, i)
            found.append({"line": line, "old": word, "new": new, "gain": gain})
    return sorted(found, key=lambda s: -s["gain"])

def rules(code):
    found = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef):
            for value in node.args.defaults:
                if isinstance(value, (ast.List, ast.Dict, ast.Set)):
                    found.append((value.lineno, "This default is shared by all calls. Use None."))
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            found.append((node.lineno, "This hides every mistake. Name the error you expect."))
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            if any(isinstance(c, ast.Constant) and c.value is None for c in node.comparators):
                found.append((node.lineno, "Compare with None by “is” or “is not”."))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("eval", "exec"):
            found.append((node.lineno, "This runs any text as a program. Avoid it."))
    return found

def usual_gains(model, codes):
    usual = {}
    for code in codes:
        for s in suggestions(model, code):
            usual.setdefault((s["old"], s["new"]), []).append(s["gain"])
    return {pair: sorted(gains) for pair, gains in usual.items()}

def oddness(s, usual):
    gains = usual.get((s["old"], s["new"]), [])
    return bisect_left(gains, s["gain"]) / (len(gains) + 1)

def review(model, usual, code, limit=0.97):
    try:
        found = rules(code)
    except SyntaxError as problem:
        return [(problem.lineno, f"Python cannot read this line: {problem.msg}.")]
    odd = {}
    for s in suggestions(model, code):
        if oddness(s, usual) > limit:
            odd.setdefault(s["line"], s)  # only the strongest suggestion for each line
    found += [(line, f"“{s['old']}” is unusual here. Did you mean “{s['new']}”?")
              for line, s in odd.items()]
    return sorted(found)

def functions(code):
    lines, found = code.split("\n"), []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef) and 6 <= node.end_lineno - node.lineno < 30:
            found.append(textwrap.dedent("\n".join(lines[node.lineno - 1:node.end_lineno])))
    return found

def plant(code, rng):
    spots = [t for t in tokenize.generate_tokens(io.StringIO(code).readline)
             if t.string in SWAPS and t.type != tokenize.STRING]
    if len(spots) < 3:
        return None
    spot = rng.choice(spots)
    (line, at), new = spot.start, rng.choice(SWAPS[spot.string])
    lines = code.split("\n")
    lines[line - 1] = lines[line - 1][:at] + new + lines[line - 1][at + len(spot.string):]
    return "\n".join(lines), {"line": line, "old": new, "new": spot.string}

files = sorted(path for f in FOLDERS for path in (LIBRARY / f).glob("*.py"))
random.Random(0).shuffle(files)
codes = [path.read_text() for path in files]
unseen, middle, learn = codes[:40], codes[40:80], codes[80:]
model = Model([tokens(code) for code in learn])
usual = usual_gains(model, middle)
print(f"{len(learn)} files with {sum(len(tokens(c)) for c in learn):,} tokens")

rng = random.Random(1)
planted = [p for code in unseen for f in functions(code) if (p := plant(f, rng))]
fine = [f for code in unseen for f in functions(code) if plant(f, rng)]
found = [(suggestions(model, code), truth) for code, truth in planted]
right = lambda s, truth: all(s[k] == truth[k] for k in truth)
print(f"{len(planted)} planted mistakes in files that it has never seen. The repair is")
for most in (1, 3):
    hits = [any(right(s, truth) for s in row[:most]) for row, truth in found]
    print(f"  among the first {most}: {sum(hits) / len(hits):.0%}")

print("\nreported when  mistakes found  false alarms")
ways = {"gain": lambda s: s["gain"], "odd": lambda s: oddness(s, usual)}
for way, limit in [("gain", 1), ("gain", 3), ("odd", 0.90), ("odd", 0.97), ("odd", 0.99)]:
    big = lambda s: ways[way](s) > limit
    hits = sum(any(big(s) and right(s, truth) for s in row) for row, truth in found)
    wrong = sum(any(map(big, suggestions(model, f))) for f in fine)
    print(f"{way:4} > {limit:<4}{hits / len(planted):17.0%}{wrong / len(fine):14.0%}")
print()
example = """def count(words, result={}):
    for word in words:
        result[word] = result.get(word, 1) + 1
    return result

def find(items, wanted):
    i = 0
    while i <= len(items):
        if items[i] == wanted:
            return i
        i += 1
    return None

def even(numbers):
    return [n for n in numbers if n % 2 != 0]
"""
for line, say in review(model, usual, example):
    print(f"line {line}: {say}")
```

```output
194 files with 710,211 tokens
141 planted mistakes in files that it has never seen. The repair is
  among the first 1: 49%
  among the first 3: 83%

reported when  mistakes found  false alarms
gain > 1                 50%           50%
gain > 3                 33%           30%
odd  > 0.9               39%           39%
odd  > 0.97              28%            9%
odd  > 0.99              24%            4%

line 1: This default is shared by all calls. Use None.
line 3: “1” is unusual here. Did you mean “0”?
line 8: “<=” is unusual here. Did you mean “<”?
```
:::

It repairs half of the planted mistakes at the first try, without understanding a single line. And look at the example: starting to count at 1 instead of 0, and running one step beyond the end of a list, are two of the most common mistakes of all. The last function is called `even` and collects the odd numbers. The reviewer says nothing about that. To see it, you have to understand the name, and this is where large language models come in.

## Common mistakes

- **Testing on files that you learned from.** Then the reviewer knows the right version by heart, and finds nearly everything. Keep the 40 unseen files away.
- **Counting only the hits.** A reviewer that marks every line finds 100% of all mistakes. Always look at both columns of the table.
- **Running the code to see what is wrong with it.** Code from strangers can delete files. `ast.parse` and `tokenize` only read it.
- **Taking a suggestion as a fact.** “Unusual” does not mean “wrong”. Good code is sometimes unusual. That is why the reviewer asks a question.

## Take it further

- Let it look for wrong names too: a line that uses `total` where `count` was meant. Try all names that occur in the same function.
- Add your own rules: a function with more than 50 lines, a file that is opened without `with`, a name that is never used.
- Let it learn from your own programs, or from a library that you like. Does it get better at your style?
- Do you have access to a large language model? Give it the function and ask for its opinion about each reported line. Then check its answer with code: does every line number that it names exist, and can its repair be read by `ast.parse`? The lesson [Prompts and answers in a fixed form](#/learn/prompting) shows how.
- Large systems are built in the same way: they plant mistakes on purpose and learn to repair them. Read [Self-Supervised Bug Detection and Repair](https://arxiv.org/abs/2105.12787) (Allamanis and others, 2021).
