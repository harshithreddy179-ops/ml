## What are we learning?

How to answer questions of the form “what is the average *per* something”, how to join two tables, and how to work with dates. With these you can answer most everyday questions about data without any model.

## Split, apply, combine

`groupby` splits the rows into piles, applies a calculation to each pile, and combines the answers into a new table.

::: analogy Counting votes
Sort the ballot papers into piles by candidate, count each pile, write the counts on one sheet.
:::

```python One question per line
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

print(df.groupby("species")["body_mass_g"].mean().round(0))
print(df.groupby("species").agg(
    birds=("species", "size"),
    weighed=("body_mass_g", "count"),
    mean_mass=("body_mass_g", "mean"),
    longest_bill=("bill_length_mm", "max"),
).round(1))
print(df.groupby(["species", "sex"])["body_mass_g"].mean().round(0).unstack())
```

```output
species
Adelie       3701.0
Chinstrap    3733.0
Gentoo       5076.0
Name: body_mass_g, dtype: float64
           birds  weighed  mean_mass  longest_bill
species                                           
Adelie       152      151     3700.7          46.0
Chinstrap     68       68     3733.1          58.0
Gentoo       124      123     5076.0          59.6
sex        female    male
species                  
Adelie     3369.0  4043.0
Chinstrap  3527.0  3939.0
Gentoo     4680.0  5485.0
```

`size` counts rows, `count` counts values that are not missing. They differ here, and the difference tells you about gaps.

## One answer per group, or one per row?

`agg` gives one row per group. `transform` gives the group’s answer back to **every original row**, which is what you need to compare each item with its own group.

```python Compare each bird with its species
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL).dropna(subset=["body_mass_g"])

group = df.groupby("species")["body_mass_g"]
df["above_own_species"] = df["body_mass_g"] - group.transform("mean")
print(df.nlargest(3, "above_own_species")[["species", "body_mass_g", "above_own_species"]].round(0))
```

```output
       species  body_mass_g  above_own_species
169     Gentoo       6300.0             1224.0
109     Adelie       4775.0             1074.0
313  Chinstrap       4800.0             1067.0
```

A 4,800 g Chinstrap is remarkable. A 4,800 g Gentoo is a little light. The raw number alone cannot tell you that.

## Joining two tables

```python merge
import pandas as pd

orders = pd.DataFrame({"order": [1, 2, 3, 4], "customer": ["a", "b", "a", "z"], "amount": [100, 250, 80, 60]})
people = pd.DataFrame({"customer": ["a", "b", "c"], "city": ["Pune", "Delhi", "Pune"]})

print(orders.merge(people, on="customer", how="left"))
print(orders.merge(people, on="customer", how="inner").shape)
print(people.merge(orders, on="customer", how="left").shape)
```

```output
   order customer  amount   city
0      1        a     100   Pune
1      2        b     250  Delhi
2      3        a      80   Pune
3      4        z      60    NaN
(3, 4)
(4, 4)
```

`how="left"` keeps every row of the left table and leaves gaps where nothing matches. `inner` keeps only matches, so order 4 disappears without a word. Compare the number of rows before and after every merge, and say what you expect:

```python Let pandas check your assumption
import pandas as pd

orders = pd.DataFrame({"customer": ["a", "b"], "amount": [100, 250]})
people = pd.DataFrame({"customer": ["a", "a", "b"], "city": ["Pune", "Delhi", "Delhi"]})
print(orders["amount"].sum(), orders.merge(people, on="customer")["amount"].sum())
try:
    orders.merge(people, on="customer", validate="many_to_one")
except pd.errors.MergeError as error:
    print("stopped:", str(error).split(";")[0])
```

```output
350 450
stopped: Merge keys are not unique in right dataset
```

Customer “a” was listed twice, so their order was counted twice. This is one of the most expensive small mistakes in business reporting.

## Wide and long

The same facts can be laid out in two ways. Wide is easy for people to read, long is easy to group and plot.

```python pivot and melt
import pandas as pd

wide = pd.DataFrame({"name": ["Asha", "Ravi"], "maths": [80, 55], "physics": [74, 61]})
long = wide.melt(id_vars="name", var_name="subject", value_name="mark")
print(long)
print(long.pivot(index="name", columns="subject", values="mark"))
print(pd.crosstab(["x", "x", "y"], ["p", "q", "p"], rownames=["row"], colnames=["col"]))
```

```output
   name  subject  mark
0  Asha    maths    80
1  Ravi    maths    55
2  Asha  physics    74
3  Ravi  physics    61
subject  maths  physics
name                   
Asha        80       74
Ravi        55       61
col  p  q
row      
x    1  1
y    1  0
```

## Dates

```python A first look at time series
import numpy as np
import pandas as pd

days = pd.date_range("2024-01-01", periods=60, freq="D")
rng = np.random.default_rng(0)
sales = pd.Series(100 + 20 * (days.dayofweek >= 5) + rng.normal(0, 5, 60), index=days)

print(sales.resample("MS").mean().round(1))
print(sales.groupby(sales.index.dayofweek >= 5).mean().round(1))
print(sales.rolling(7).mean().dropna().head(2).round(1))
print((sales - sales.shift(1)).iloc[1:3].round(1))
```

```output
2024-01-01    104.4
2024-02-01    107.1
Freq: MS, dtype: float64
False    100.3
True     120.7
dtype: float64
2024-01-07    107.0
2024-01-08    107.6
Freq: D, dtype: float64
2024-01-02   -1.3
2024-01-03    3.9
Freq: D, dtype: float64
```

`resample` groups by calendar period, `rolling` averages over a moving window, and `shift` slides the values so you can compare with yesterday. `shift(1)` looks back. `shift(-1)` looks into the **future**, and using it as an input to a forecast is cheating.

## Common mistakes

::: mistake Averaging averages
The mean of group means is not the overall mean unless the groups are the same size. Go back to the rows, or weight by group size.
:::

- **Forgetting that `groupby` drops missing keys.** Rows with no species vanish. Use `dropna=False` to keep them visible.
- **Merging on text that has not been tidied.** “Pune” and “pune” do not match, and an inner join hides it.
- **Comparing groups without their sizes.** The best average often belongs to a group of three.

## Try it yourself

```exercise
{"id":"weighted","q":"Class A has 10 students averaging 60. Class B has 30 students averaging 80. What is the average over all 40 students?","answer":75,"tolerance":0.01,"slips":[{"value":70,"say":"That is the average of the averages. Class B has three times as many students."}],"hints":["Find the total marks in each class.","600 + 2400, over 40 students."],"solution":["Total: $10 \\times 60 + 30 \\times 80 = 3000$.","$3000 / 40 = 75$, not 70."]}
```

In the notebook: for each species and island, find the number of birds and the share that are female. Which combinations never occur?

## Check your understanding

```quiz
[
 {"id":"q1","q":"You want a column with each student’s mark minus their class average. Which tool?","options":[
  {"t":"`groupby(...).mean()`","why":"That gives one row per class, which no longer lines up with students."},
  {"t":"`pivot`","why":"That changes the layout and computes no average."},
  {"t":"`groupby(...).transform(\"mean\")`","ok":true,"why":"It returns one value per original row, ready to subtract."}]},
 {"id":"q2","q":"After an inner merge the table has fewer rows. What happened?","options":[
  {"t":"Rows without a match on the other side were dropped","ok":true,"why":"Use how=\"left\" and look at the gaps to see which."},
  {"t":"Duplicates were removed","why":"Merging never removes duplicates. It can multiply them."},
  {"t":"Rows with missing amounts were dropped","why":"Only the key matters."}]},
 {"id":"q3","q":"For predicting tomorrow’s sales, which input is allowed?","options":[
  {"t":"`sales.shift(-1)`","why":"That is tomorrow’s value, the thing you want to predict."},
  {"t":"`sales.shift(1)`","ok":true,"why":"It is yesterday’s value, known in time."},
  {"t":"The average of the whole year","why":"It contains days that have not happened yet."}]}
]
```

## Summary

- `groupby` splits, applies and combines. `transform` returns one value per row.
- Check row counts around every merge, and use `validate`.
- `melt` makes tables long, `pivot` makes them wide.
- With dates, look backwards only.

## Further reading

- [pandas: group by](https://pandas.pydata.org/docs/user_guide/groupby.html).
- [pandas: merge, join and compare](https://pandas.pydata.org/docs/user_guide/merging.html).
