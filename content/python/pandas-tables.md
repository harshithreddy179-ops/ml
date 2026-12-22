## What are we learning?

How to load a table, look at it, and pick out the rows and columns you want. [[pandas]] puts names on NumPy’s rows and columns, and most working days with data start with it.

The table is real: 344 penguins measured near Palmer Station in Antarctica, collected by Dr Kristen Gorman and published by Horst, Hill and Gorman.

After this lesson you can:

- check a new table for size, types and gaps in a minute,
- choose rows by a condition and columns by name,
- add, change and sort columns without a loop.

## Look before you touch

```python First minutes with a new table
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

print(df.shape)
print(df.head(3).T)      # .T lays the table on its side
print(df.dtypes)
```

```output
(344, 8)
                           0          1          2
species               Adelie     Adelie     Adelie
island             Torgersen  Torgersen  Torgersen
bill_length_mm          39.1       39.5       40.3
bill_depth_mm           18.7       17.4       18.0
flipper_length_mm      181.0      186.0      195.0
body_mass_g           3750.0     3800.0     3250.0
sex                     male     female     female
year                    2007       2007       2007
species                  str
island                   str
bill_length_mm       float64
bill_depth_mm        float64
flipper_length_mm    float64
body_mass_g          float64
sex                      str
year                   int64
dtype: object
```

::: lines
import pandas as pd | Load pandas. Its usual short name is `pd`
URL = | The address of a [[csv|CSV]] file: a table as plain text, with commas between the values
df = pd.read_csv(URL) | Read it into a table. `df` is short for DataFrame
print(df.shape) | 344 rows and 8 columns
print(df.head(3).T) | The first three penguins. Without `.T` each penguin is a row, which is how the table really looks, but eight columns do not fit on a phone
print(df.dtypes) | The type of each column: `str` is text, `float64` a decimal number, `int64` a whole number
:::

```python What is in it, and what is missing
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

print(df["body_mass_g"].describe().round(1))
print(df["species"].value_counts())
print(df.isna().sum())
```

```output
count     342.0
mean     4201.8
std       802.0
min      2700.0
25%      3550.0
50%      4050.0
75%      4750.0
max      6300.0
Name: body_mass_g, dtype: float64
species
Adelie       152
Gentoo       124
Chinstrap     68
Name: count, dtype: int64
species               0
island                0
bill_length_mm        2
bill_depth_mm         2
flipper_length_mm     2
body_mass_g           2
sex                  11
year                  0
dtype: int64
```

::: lines
describe() | How many values, their mean, their spread (`std`), the smallest and the largest. The line 25% says: a quarter of the penguins are lighter than this
value_counts() | How often each value occurs, most frequent first
df.isna().sum() | `isna` marks every empty cell, and `sum` counts the marks in each column
:::

Do this every time: size, a few rows, types, ranges, gaps. Five minutes here save hours later.

::: check The table has 344 rows, but the count for body mass is 342. What does its mean of 4,201.8 describe?
The 342 penguins that were weighed. pandas leaves gaps out of the calculation without saying so. With two gaps in 344 that changes nothing. With 200 gaps it would matter a lot *which* penguins were not weighed.
:::

## Series and DataFrame

A column is a **Series**: values with labels. A **DataFrame** is a set of Series sharing the same row labels, called the **index**.

```python Building them by hand
import pandas as pd

marks = pd.Series([80, 55, 72], index=["Asha", "Ravi", "Meena"])
print(marks["Ravi"], marks.max(), marks.idxmax())
print(marks[marks > 60])

df = pd.DataFrame({"name": ["Asha", "Ravi"], "hours": [5, 2]})
df["predicted"] = 8 * df["hours"] + 20
print(df)
```

```output
55 80 Asha
Asha     80
Meena    72
dtype: int64
   name  hours  predicted
0  Asha      5         60
1  Ravi      2         36
```

::: lines
marks = pd.Series | Three marks with a name for each
print(marks["Ravi"] | Ask by label. `idxmax` gives the label of the largest value
print(marks[marks > 60]) | The mask works as in NumPy, and the labels come along
df = pd.DataFrame | A table from a dictionary: the keys become column names
df["predicted"] = | A new column, calculated from another one for all rows at once
:::

Arithmetic between two Series matches **labels**, not positions. That prevents many silent mistakes, and it produces `NaN`, “not a number”, where a label is missing on one side.

## Choosing rows and columns

| You want | Write |
|---|---|
| One column | `df["species"]` |
| Several columns | `df[["species", "year"]]` |
| Rows by condition | `df[df["year"] == 2009]` |
| By label | `df.loc[rows, columns]` |
| By position | `df.iloc[rows, columns]` |

```python loc, iloc and conditions
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

heavy = df[(df["species"] == "Gentoo") & (df["body_mass_g"] > 6000)]
print(heavy[["species", "sex", "body_mass_g"]])

print(df.loc[0:2, "species":"bill_length_mm"])
print(df.iloc[0:2, 0:2])
print(df[df["island"].isin(["Dream", "Biscoe"])].shape)
```

```output
    species   sex  body_mass_g
169  Gentoo  male       6300.0
185  Gentoo  male       6050.0
  species     island  bill_length_mm
0  Adelie  Torgersen            39.1
1  Adelie  Torgersen            39.5
2  Adelie  Torgersen            40.3
  species     island
0  Adelie  Torgersen
1  Adelie  Torgersen
(292, 8)
```

::: lines
heavy = | Two conditions joined with `&`: the species is Gentoo, and the bird weighs more than 6 kg
print(heavy[["species" | Two pairs of brackets: the outer ones select, the inner ones are a list of column names
print(df.loc[0:2 | By label. Rows 0 to 2 and the columns from species to bill length, ends included
print(df.iloc[0:2 | By position. The first two rows and the first two columns
isin( | Penguins from one of these two islands
:::

Watch the ends. `loc` slices by label and **includes** the end. `iloc` slices by position and leaves it out, like everything else in Python.

## Adding, changing, sorting

```python New columns and order
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

df["mass_kg"] = df["body_mass_g"] / 1000
df["long_bill"] = df["bill_length_mm"] > 50
print(df.sort_values("mass_kg", ascending=False)[["species", "mass_kg"]].head(3))

df = df.rename(columns={"bill_length_mm": "bill"}).drop(columns=["year"])
print(list(df.columns))

df.loc[df["island"] == "Torgersen", "island"] = "Torgersen Island"
print(list(df["island"].unique()))
```

```output
    species  mass_kg
169  Gentoo     6.30
185  Gentoo     6.05
269  Gentoo     6.00
['species', 'island', 'bill', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g', 'sex', 'mass_kg', 'long_bill']
['Torgersen Island', 'Biscoe', 'Dream']
```

::: lines
df["mass_kg"] = … df["long_bill"] = | Two new columns: one with numbers, one with true or false
sort_values | Heaviest first. Then only two columns, and only three rows
df = df.rename | Change the name of one column and leave another one out. The result has to be stored again
df.loc[df["island"] | Choose the rows, choose the column, and set a new value: all in one step
print(list(df["island"].unique())) | Every value that occurs, once
:::

To change some cells, use **one** `df.loc[rows, column] = value`. Since pandas 3, the older habit `df[rows][column] = value` changes a temporary copy and your table stays as it was.

## Common mistakes

::: mistake Using and instead of &
`df[(a) and (b)]` raises an error about truth values being ambiguous. Use `&`, `|` and `~`, with brackets around every condition.
:::

- **Trusting `count` without looking.** `describe` ignores missing values, so a count of 342 out of 344 is a quiet warning.
- **Looping over rows.** `df["a"] * df["b"]` is shorter and far faster than a loop with `iterrows`.
- **Confusing index labels with positions.** After filtering, row label 7 may be the third row. `reset_index(drop=True)` numbers them again.

## Try it yourself

```exercise
{"id":"gaps","level":1,"q":"A table has 344 rows. `df[\"sex\"].count()` gives 333. How many values are missing in that column?","answer":11,"tolerance":0.001,"slips":[{"value":333,"say":"That is how many are there."}],"hints":["`count` counts the values that are not missing."],"solution":["$344 - 333 = 11$ penguins have no recorded sex."]}
```

```exercise
{"id":"iloc","level":2,"q":"A DataFrame has index labels 10, 20, 30, 40, 50. How many rows does `df.loc[20:40]` return?","answer":3,"tolerance":0.1,"slips":[{"value":2,"say":"With loc the end label is included."},{"value":20,"say":"These are labels, not a count."}],"hints":["loc works with labels.","Labels 20, 30 and 40."],"solution":["`loc` includes both ends: labels 20, 30 and 40, so 3 rows. `df.iloc[1:3]` would give 2."]}
```

```exercise
{"id":"align","level":3,"q":"Given `a = pd.Series([1, 2, 3], index=[\"x\", \"y\", \"z\"])` and `b = pd.Series([10, 20, 30], index=[\"y\", \"z\", \"w\"])`, what is `(a + b).sum()`? Gaps are left out of the sum.","answer":35,"tolerance":0.001,"slips":[{"value":66,"say":"That adds by position. pandas matches the labels."},{"value":45,"say":"Look at the labels again: a has 2 at y, and b has 10 at y."}],"hints":["Only y and z occur in both.","x and w find no partner and become NaN."],"solution":["At y: $2 + 10 = 12$. At z: $3 + 20 = 23$. At x and w there is a gap.","$12 + 23 = 35$."]}
```

**A larger challenge.** In the notebook, find out which island has the most female Adelie penguins, and what the lightest penguin of each species weighs.

Then try the [penguin laboratory](#/playground/explorer) and look for a surprise.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does `df[\"age\"] > 30` return?","options":[
  {"t":"The rows where age is above 30","why":"That is `df[df[\"age\"] > 30]`."},
  {"t":"A Series of True and False","ok":true,"why":"One answer per row, which can then be used to select."},
  {"t":"The number of rows above 30","why":"That is `(df[\"age\"] > 30).sum()`."}]},
 {"id":"q2","q":"Which one changes the table?","options":[
  {"t":"`df[df.age > 90][\"age\"] = 90`","why":"The first bracket makes a new table, which is changed and thrown away."},
  {"t":"`df.sort_values(\"age\")`","why":"It returns a sorted copy. Assign it to keep it."},
  {"t":"`df.loc[df.age > 90, \"age\"] = 90`","ok":true,"why":"Rows and column in one step act on the table itself."}]},
 {"id":"q3","q":"Two Series are added. One has a label the other lacks. The result there is","options":[
  {"t":"`NaN`","ok":true,"why":"pandas matches labels and marks what it cannot match."},
  {"t":"the value from the one that has it","why":"Only if you ask, with `a.add(b, fill_value=0)`."},
  {"t":"an error","why":"It is allowed, which is why you should check for new gaps."}]}
]
```

## Summary

- Start with `shape`, `head`, `dtypes`, `describe` and `isna().sum()`.
- Conditions make masks, and masks select rows.
- `loc` uses labels and includes the end. `iloc` uses positions.
- Change cells with a single `df.loc[rows, column] = value`.

## Further reading

- [pandas: 10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html).
- [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/), the home of the dataset, with drawings of how a bill is measured.
