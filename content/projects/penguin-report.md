## The problem

A field worker sends you measurements of a penguin with no name attached. Which species is it? Before building any model, find out from the data whether the question can be answered, and with which two measurements. Then write a report of one page that somebody else can check.

## What you need

pandas and Matplotlib. No machine learning: at the end you will have invented some.

## The data

344 penguins of three species, measured near Palmer Station, Antarctica, by Dr Kristen Gorman, and published by Horst, Hill and Gorman as `palmerpenguins` (CC0). [Explore it here](#/playground/explorer) first.

## What you will have at the end

A clean table, two charts, a rule made of two `if` statements, its honest score, and one paragraph of advice.

## Step by step

1. Load it. How many rows, what types, what is missing, and in which rows?
2. Decide what to do about the gaps and write the reason down.
3. For each measurement, compare the three species with `groupby`. Which measurement separates Gentoo best?
4. Draw that measurement as a histogram, coloured by species.
5. Find a second measurement that separates the other two. Draw a scatter plot of both.
6. Turn what you see into a function `guess(row)`.
7. **Before** choosing the exact limits, set aside every fourth bird. Report the score on those only.

## The mathematics

How well does a measurement separate two groups? Compare the distance between their means with their spread:

$$
d = \frac{|\bar x_1 - \bar x_2|}{\sqrt{(s_1^2+s_2^2)/2}}
$$

It is called Cohen’s $d$. Above about 3 the groups hardly overlap. It also lets you compare grams with millimetres, because the units cancel.

## Starter code

```starter
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

def separation(a, b):
    """Cohen's d for two Series, ignoring missing values."""
    ...

def guess(row):
    """Return 'Adelie', 'Chinstrap' or 'Gentoo' from row['bill_length_mm'], row['flipper_length_mm'] and so on."""
    ...
```

```tests
a, b = pd.Series([1.0, 2.0, 3.0]), pd.Series([5.0, 6.0, 7.0])
assert abs(separation(a, b) - 4) < 1e-9
clean = df.dropna(subset=["bill_length_mm", "flipper_length_mm"])
held_out = clean.iloc[::4]
score = (held_out.apply(guess, axis=1) == held_out["species"]).mean()
assert score > 0.9, f"only {score:.0%} right"
print(f"All tests passed. {score:.1%} right on {len(held_out)} birds you did not look at")
```

## Hints

::: hint Where do I start with Gentoo?
Look at flipper length. Then check the birds between 200 and 210 mm, where the groups meet.
:::
::: hint Adelie and Chinstrap have the same flippers and the same mass
Try the bill. One species has a much longer one.
:::
::: hint How do I choose the limit fairly?
Try every whole number on the birds you may look at, and keep the one with the fewest mistakes. You did the same with mangoes in the first lesson.
:::
::: solution One solution, once you have tried
```python One solution
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)
clean = df.dropna(subset=["bill_length_mm", "flipper_length_mm"])      # 2 birds have no measurements at all
train = clean[[i % 4 != 0 for i in range(len(clean))]]

def separation(a, b):
    return abs(a.mean() - b.mean()) / ((a.var() + b.var()) / 2) ** 0.5

by = {name: part for name, part in train.groupby("species")}
for column in ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]:
    print(f"{column:18} Gentoo/Adelie {separation(by['Gentoo'][column], by['Adelie'][column]):4.1f}"
          f"   Adelie/Chinstrap {separation(by['Adelie'][column], by['Chinstrap'][column]):4.1f}")

def best_limit(column, low, high):
    pair = train[train["species"].isin([low, high])]
    wrong = lambda c: ((pair[column] > c) != (pair["species"] == high)).sum()
    return min(range(int(pair[column].min()), int(pair[column].max()) + 1), key=wrong)

flipper = best_limit("flipper_length_mm", "Adelie", "Gentoo")
bill = best_limit("bill_length_mm", "Adelie", "Chinstrap")
print("flipper limit", flipper, "bill limit", bill)

def guess(row):
    if row["flipper_length_mm"] > flipper:
        return "Gentoo"
    return "Chinstrap" if row["bill_length_mm"] > bill else "Adelie"
```

```output
bill_length_mm     Gentoo/Adelie  3.2   Adelie/Chinstrap  3.7
bill_depth_mm      Gentoo/Adelie  3.2   Adelie/Chinstrap  0.5
flipper_length_mm  Gentoo/Adelie  4.4   Adelie/Chinstrap  1.1
body_mass_g        Gentoo/Adelie  3.0   Adelie/Chinstrap  0.6
flipper limit 202 bill limit 45
```
:::

## Common mistakes

- Reporting the score on the same birds you used to choose the limits.
- Dropping every row with any gap. Eleven birds lack only their sex, which you do not need here.
- Hiding the birds you got wrong. Put them in the report: they are the interesting part.

## Take it further

- Which birds does the rule miss, and would a person have managed?
- Does the rule work equally well on every island and for both sexes?
- You have just grown a decision tree of depth two by hand. In the lesson on [decision trees](#/learn/decision-trees) a program does it for you. Keep your score and compare.
