## What are we learning?

How to load a table, look at it, and pick out the rows and columns you want. [[pandas]] puts names on NumPy’s rows and columns, and most working days with data start with it.

The table is real: 344 penguins measured near Palmer Station in Antarctica, collected by Dr Kristen Gorman and published by Horst, Hill and Gorman.

## Look before you touch

```python First minutes with a new table
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

print(df.shape)
print(df.head(3).to_string())
print(df.dtypes)
```

```output
(344, 8)
  species     island  bill_length_mm  bill_depth_mm  flipper_length_mm  body_mass_g     sex  year
0  Adelie  Torgersen            39.1           18.7              181.0       3750.0    male  2007
1  Adelie  Torgersen            39.5           17.4              186.0       3800.0  female  2007
2  Adelie  Torgersen            40.3           18.0              195.0       3250.0  female  2007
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

Do this every time: size, a few rows, types, ranges, gaps. Five minutes here save hours later.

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
print(df["island"].unique())
```

```output
    species  mass_kg
169  Gentoo     6.30
185  Gentoo     6.05
269  Gentoo     6.00
['species', 'island', 'bill', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g', 'sex', 'mass_kg', 'long_bill']
<StringArray>
['Torgersen Island', 'Biscoe', 'Dream']
Length: 3, dtype: str
```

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
{"id":"iloc","q":"A DataFrame has index labels 10, 20, 30, 40, 50. How many rows does `df.loc[20:40]` return?","answer":3,"tolerance":0.1,"slips":[{"value":2,"say":"With loc the end label is included."},{"value":20,"say":"These are labels, not a count."}],"hints":["loc works with labels.","Labels 20, 30 and 40."],"solution":["`loc` includes both ends: labels 20, 30 and 40, so 3 rows. `df.iloc[1:3]` would give 2."]}
```

In the notebook: which island has the most female Adelie penguins, and what is the lightest penguin of each species?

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
