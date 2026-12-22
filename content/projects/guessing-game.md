## The problem

You think of a number from 1 to 100. The computer guesses, and you answer *higher*, *lower* or *correct*. Write the program so that it never needs more than seven guesses, and then show why seven is the best anyone can promise.

## What you need

Functions, `while` loops and `if`. Nothing to install and no dataset.

## What you will have at the end

A function that finds any number in any range, a small experiment comparing two strategies, and a game a friend can play.

## Step by step

1. Write `find(secret, low, high)`, which guesses 1, 2, 3 and so on, and returns how many guesses it needed. Check that it works.
2. Replace the strategy: always guess the middle of what is left.
3. Run both for every secret from 1 to 100. Compare the average and the worst case.
4. Try a range of a million. Predict the worst case before you run it.
5. Add `input()` so that a person can play.

## The mathematics

Each answer rules out about half of the numbers. After $k$ guesses in the middle, you can tell apart at most $2^k - 1$ numbers. So you need the smallest $k$ with

$$
2^k - 1 \ge n \quad\Longleftrightarrow\quad k \ge \log_2(n+1)
$$

For $n = 100$ that gives $k = 7$. This is called **binary search**. Decision trees use the same idea: ask the question that splits the possibilities most evenly.

## Starter code

```starter
def find(secret, low=1, high=100):
    """Return how many guesses it takes to find secret between low and high."""
    guesses = 0
    # your code: guess, compare with secret, narrow the range, repeat
    return guesses
```

```tests
counts = [find(s) for s in range(1, 101)]
assert min(counts) >= 1, "even a lucky find takes one guess"
assert max(counts) <= 7, f"worst case is {max(counts)}, it should be 7"
assert find(777_777, 1, 1_000_000) <= 20
assert find(5, 5, 5) == 1
print("All tests passed. Average:", sum(counts) / 100)
```

## Hints

::: hint What do I need to remember between guesses?
Two numbers: the lowest and the highest value that are still possible.
:::
::: hint How do I find the middle?
`(low + high) // 2`. Use `//`, because a guess must be a whole number.
:::
::: hint My loop never ends
After a wrong guess, the guess itself must be excluded: `low = guess + 1` or `high = guess - 1`.
:::
::: solution One solution, once you have tried
```python One solution
def find(secret, low=1, high=100):
    guesses = 0
    while low <= high:
        guess = (low + high) // 2
        guesses += 1
        if guess == secret:
            return guesses
        if guess < secret:
            low = guess + 1
        else:
            high = guess - 1
    raise ValueError("the answers contradict each other")

counts = [find(s) for s in range(1, 101)]
print("worst", max(counts), "average", sum(counts) / 100)
```

```output
worst 7 average 5.8
```
:::

## Common mistakes

- Setting `low = guess` instead of `guess + 1`. With two numbers left, the middle never moves.
- Counting the last guess twice, or not at all.
- Trusting the player. If the answers contradict each other, `low` passes `high`. Say so politely.

## Take it further

- Plot the number of guesses against the secret. The shape is a tree turned on its side.
- Suppose the player prefers numbers near 50. Is the middle still the best first guess for the *average*?
- Allow the player one lie. How many guesses do you need now?
