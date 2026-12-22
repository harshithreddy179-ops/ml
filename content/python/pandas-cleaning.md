## What are we learning?

How to turn a table people typed by hand into one a model can use, without inventing facts on the way.

After this lesson you can:

- find the faults that hide in a table typed by hand,
- repair text, numbers and dates, and count what could not be read,
- decide what to do about a gap, and leave a trace of your decision.

## Why does it matter?

A model believes everything you give it. An age of 290 pulls the average up, “pune” and “Pune ” become two cities, and a duplicated customer counts twice. None of these raises an error.

## Repair one yourself

Seven rows, every common fault. Try the steps in different orders and see which ones refuse, and which quietly do less than you hoped.

@lab cleaner

The order that works: **tidy text, fix types, blank out the impossible, drop duplicates, then deal with gaps.** Two rows that differ only by a space are not duplicates until the space is gone.

## The same steps in pandas

```python A messy table
import io
import pandas as pd

raw = """name,city,age,joined,spend
Asha, pune,23,2024-01-05,410
Ravi,Delhi,31,2024-02-11,520
Ravi,delhi ,31,2024-02-11,520
Meena,Pune,n/a,2024-02-30,390
John,PUNE,27,2024-03-02,
Sara,Delhi,290,2024-03-09,"1,610"
"""
df = pd.read_csv(io.StringIO(raw), keep_default_na=False)
print(df.dtypes.astype(str).to_dict())

df["city"] = df["city"].str.strip().str.title()
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["spend"] = pd.to_numeric(df["spend"].str.replace(",", ""), errors="coerce")
df["joined"] = pd.to_datetime(df["joined"], errors="coerce")
df = df.drop_duplicates()
print(df.to_string())
```

```output
{'name': 'str', 'city': 'str', 'age': 'str', 'joined': 'str', 'spend': 'str'}
    name   city    age     joined   spend
0   Asha   Pune   23.0 2024-01-05   410.0
1   Ravi  Delhi   31.0 2024-02-11   520.0
3  Meena   Pune    NaN        NaT   390.0
4   John   Pune   27.0 2024-03-02     NaN
5   Sara  Delhi  290.0 2024-03-09  1610.0
```

::: lines
raw = … """ | The file as text, so that you can see the faults: spaces, three spellings of Pune, a 30th of February, a comma inside a number
df = pd.read_csv | `keep_default_na=False` leaves texts such as “n/a” as they are, so that we can watch the repair. Normally you leave it out
print(df.dtypes | All five columns are text
df["city"] = | Cut the spaces at both ends, then give every name a capital first letter
df["age"] = … df["spend"] = | Turn text into numbers. In `spend` the comma of “1,610” has to go first
df["joined"] = | Turn text into real dates, so that Python can calculate with them
df = df.drop_duplicates() | Only now are the two rows of Ravi identical, and one of them goes
print(df.to_string()) | `NaN` marks a missing number, `NaT` a missing date (*not a time*)
:::

`errors="coerce"` means *turn what you cannot read into a gap*. That is useful and dangerous. Always count the gaps before and after, because a column that suddenly has 400 of them was read with the wrong format.

::: check Before the conversion a date column had 3 gaps, afterwards 412. What do you do?
Look at the texts that failed, for example with `df.loc[converted.isna(), "joined"].unique()`. Very often a second format turns up, such as `05/01/2024` next to `2024-01-05`. The values are fine. The instruction for reading them was not.
:::

Notice the date “2024-02-30”. It looked fine as text. Only the conversion revealed that it does not exist.

## Impossible, or only unusual?

An age of 290 is impossible: make it a gap. A purchase of 1,610 when others spend about 450 is unusual, and it may be your best customer. **Do not delete an [[outlier]] just because it is one.** Find out what it is.

```python Ranges first, then judgement
import numpy as np
import pandas as pd

df = pd.DataFrame({"age": [23, 31, 45, 27, 290], "spend": [410, 520, 390, 480, 1610]})
df.loc[~df["age"].between(0, 120), "age"] = np.nan

q1, q3 = df["spend"].quantile([0.25, 0.75])
limit = q3 + 1.5 * (q3 - q1)
df["check_spend"] = df["spend"] > limit
print(df, "\nlimit", limit)
```

```output
    age  spend  check_spend
0  23.0    410        False
1  31.0    520        False
2  45.0    390        False
3  27.0    480        False
4   NaN   1610         True 
limit 685.0
```

::: lines
df = pd.DataFrame | Five customers with one impossible age and one unusual purchase
df.loc[~df["age"].between | `~` means *not*. Where the age is not between 0 and 120, write a gap
q1, q3 = | A quarter of the values lie below `q1`, and three quarters below `q3`
limit = | A common rule of thumb: go one and a half times that distance beyond `q3`
df["check_spend"] = | Mark the row for a person to look at. Nothing is deleted
:::

## Gaps

First ask **why** a value is missing. If rich people leave “income” empty more often, the gap itself is information, and filling it with the average hides that.

| Choice | Reasonable when |
|---|---|
| Drop the row | Few rows are affected and the reason is accidental |
| Drop the column | Most of it is empty |
| Fill with the median, or most common value | A model needs numbers and the gaps are few |
| Fill **and** add a column “was missing” | The gap may mean something |
| Ask the owner of the data | Always, if you can |

```python Filling, and remembering that you did
import numpy as np
import pandas as pd

df = pd.DataFrame({"age": [23, np.nan, 31, 27], "city": ["Pune", "Delhi", None, "Delhi"]})
df["age_missing"] = df["age"].isna()
df["age"] = df["age"].fillna(df["age"].median())
df["city"] = df["city"].fillna("unknown")
print(df)

s = pd.Series([10, np.nan, np.nan, 16])
print(s.ffill().tolist(), s.interpolate().tolist())
```

```output
    age     city  age_missing
0  23.0     Pune        False
1  27.0    Delhi         True
2  31.0  unknown        False
3  27.0    Delhi        False
[10.0, 10.0, 10.0, 16.0] [10.0, 12.0, 14.0, 16.0]
```

::: lines
df = pd.DataFrame | One age is missing, and one city
df["age_missing"] = | First note where the gap was. Afterwards nobody could tell
df["age"] = | Fill it with the median of the known ages
df["city"] = | For text, an honest word of its own
s = … print(s.ffill() | Two gaps in a row, filled in two ways
:::

`ffill` repeats the last known value and `interpolate` draws a straight line between known ones. Both make sense only when the rows are in time order.

## Check your work with code

Write down what must be true and let Python check it. If next month’s file breaks a rule, you hear about it at once.

```python Assertions as a safety net
import pandas as pd

df = pd.DataFrame({"id": [1, 2, 3], "age": [23, 27, 31], "city": ["Pune", "Delhi", "Pune"]})
assert df["id"].is_unique
assert df["age"].between(0, 120).all()
assert set(df["city"]) <= {"Pune", "Delhi"}
assert df.notna().all().all()
print("all checks passed")
```

```output
all checks passed
```

::: lines
assert df["id"].is_unique | `assert` means: this has to be true, otherwise stop with an error
between(0, 120).all() | `.all()` is true only if every row passes
assert set(df["city"]) | Between sets, `<=` means *is contained in*. An unknown city would fail here
df.notna().all().all() | The first `.all()` gives one answer per column, the second one for the whole table
:::

## Common mistakes

::: mistake Filling gaps before splitting the data
If the median is computed from all rows, the test rows have influenced the training rows. That is a small leak. Compute it on the training part and apply it to both. The lesson [Getting columns ready](#/learn/preparing-features) shows how to do this safely.
:::

- **Overwriting the raw file.** Keep the original untouched, and keep the cleaning in a script that can be run again.
- **Replacing gaps with 0.** Zero is a value. An unknown age is not a newborn.
- **Cleaning by hand in a spreadsheet.** Nobody can check it, and next month you do it all again.

## Try it yourself

```exercise
{"id":"coerce","level":1,"q":"A column holds the texts \"410\", \"1,610\", \"n/a\", \"\" and \"520\". You run `pd.to_numeric(column, errors=\"coerce\")` without touching the commas. How many gaps does the result have?","answer":3,"tolerance":0.001,"slips":[{"value":2,"say":"The comma makes \"1,610\" unreadable as well."},{"value":1,"say":"Empty text and \"n/a\" both become gaps."}],"hints":["Which of these texts would `float` accept?","Only \"410\" and \"520\"."],"solution":["\"410\" and \"520\" are read.","\"1,610\", \"n/a\" and \"\" are not, so there are 3 gaps. One of them was a perfectly good number."]}
```

```exercise
{"id":"median","level":2,"q":"The ages are 23, 31, gap, 27, 290, 35. You blank the 290 and then fill both gaps with the median of the rest. What value do you fill in?","answer":29,"tolerance":0.01,"slips":[{"value":31,"say":"That is the median with 290 still included. Blank it first."},{"value":27,"say":"With four values, the median is halfway between the middle two."}],"hints":["Four ages are left: 23, 27, 31, 35.","The middle two are 27 and 31."],"solution":["After blanking, the known ages are 23, 27, 31, 35.","The median is $(27+31)/2 = 29$. In the other order you would have filled in 31."]}
```

```exercise
{"id":"why","level":3,"q":"Of 200 customers, 160 tell you their income, and the average is 50 (thousand). You fill the 40 gaps with that average. In truth, those 40 earn 90 on average. By how much is the average of your repaired column too low?","answer":8,"tolerance":0.01,"slips":[{"value":40,"say":"That is the difference between the two groups. Only 40 of the 200 are in the second one."},{"value":58,"say":"That is the true average. How far is it from the average of your column?"}],"hints":["After filling, the average is still 50.","The true total is 160 × 50 + 40 × 90."],"solution":["True average: $(160 \\times 50 + 40 \\times 90) / 200 = 11600 / 200 = 58$.","Your column says 50, so it is $58 - 50 = 8$ too low. No formula can see this from the table. You have to ask why the values are missing."]}
```

**A larger challenge.** In the notebook: the penguin table has 11 birds with no recorded sex. Look at their other measurements. Would you drop, fill, or keep them as “unknown”? Write one sentence defending your choice.

## Check your understanding

```quiz
[
 {"id":"q1","q":"`drop_duplicates()` leaves “Pune” and “pune ” as two rows. Why?","options":[
  {"t":"It compares exact values, and these differ","ok":true,"why":"Tidy the text first and they become identical."},
  {"t":"It only works on numbers","why":"It works on any column."},
  {"t":"It needs the table to be sorted","why":"Order makes no difference."}]},
 {"id":"q2","q":"After `pd.to_numeric(..., errors=\"coerce\")` a column has 60% missing values. What now?","options":[
  {"t":"Fill them with the median","why":"You would be inventing most of the column."},
  {"t":"Look at the original text of the rows that failed","ok":true,"why":"Probably one format, such as “1,200” or “₹500”, that you can handle properly."},
  {"t":"Drop those rows","why":"You would lose most of the data over a formatting problem."}]},
 {"id":"q3","q":"One customer spent 40 times the median. What is the right first step?","options":[
  {"t":"Delete the row","why":"It may be true, and it may matter more than all the others."},
  {"t":"Replace it with the mean","why":"That invents a fact."},
  {"t":"Find out whether it is real","ok":true,"why":"A typing error and a wholesale buyer need opposite treatment."}]}
]
```

## Summary

- Text, types, ranges, duplicates, gaps, in that order.
- `coerce` turns surprises into gaps. Count them.
- Record what you filled. A gap can be information.
- Keep the raw data and write the cleaning as code.

## Further reading

- [pandas: working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html).
- [Hadley Wickham: Tidy data](https://www.jstatsoft.org/article/view/v059i10), the paper that gave the field its idea of a well-shaped table.
