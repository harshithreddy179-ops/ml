## What are we learning?

How to draw a chart that answers a question, with [[matplotlib]] and its friendlier companion, seaborn. And how a chart can mislead, including one you made yourself.

After this lesson you can:

- choose a chart by the question it should answer,
- draw a chart with units, a legend, and a title that says what to see,
- spot a chart that misleads.

## Why does it matter?

Averages hide things. In this dataset of 344 penguins, the overall trend says that longer bills are *shallower*. Colour the birds by species.

@lab explorer {"x":"bill_length_mm","y":"bill_depth_mm","by":"none"}

Within every single species, longer bills are *deeper*. The overall trend was produced by mixing three groups. This is called [[simpsons-paradox|Simpson’s paradox]], and no summary number would have warned you.

::: check How can the trend turn around when the groups are put together?
Gentoo penguins have long and shallow bills, Adelie penguins short and deep ones. Next to each other, the two clouds lie like two steps leading *down*, although each step slopes *up*. The overall line follows the steps and never sees the slope inside them.
:::

## Choose the chart by the question

| Question | Chart |
|---|---|
| How are the values of one column spread? | [[histogram\|Histogram]] |
| Do two numbers move together? | Scatter plot |
| How does something change over time? | Line |
| How do a few categories compare? | Bars, starting at zero |
| How does a spread differ between groups? | Box plot |

If a question needs no picture, write the number.

## Figure and axes

Matplotlib has two parts to know: the **figure** is the sheet of paper, and an **axes** is one chart on it. Make both with `plt.subplots` and call methods on the axes.

```python A complete, honest chart
import matplotlib.pyplot as plt
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

fig, ax = plt.subplots(figsize=(7, 4.5))
for species, marker in [("Adelie", "o"), ("Chinstrap", "x"), ("Gentoo", "s")]:
    part = df[df["species"] == species]
    ax.scatter(part["bill_length_mm"], part["bill_depth_mm"], marker=marker, label=species, alpha=0.7)

ax.set_xlabel("Bill length (mm)")
ax.set_ylabel("Bill depth (mm)")
ax.set_title("Within each species, longer bills are deeper")
ax.legend()
fig.tight_layout()
fig.savefig("bills.png", dpi=150)
print([t.get_text() for t in ax.get_legend().get_texts()])
```

```output
['Adelie', 'Chinstrap', 'Gentoo']
```

::: lines
fig, ax = plt.subplots | A sheet of paper of 7 by 4.5 inches with one chart on it
for species, marker … ax.scatter | One round for each species: pick its rows, draw them with their own shape. `alpha=0.7` makes the points a little transparent, so that you can see overlaps
ax.set_xlabel … ax.set_title | What the axes show, with units, and what the reader should notice
ax.legend() | Explains the shapes. The names come from `label`
fig.tight_layout() … fig.savefig | Make room for the labels, then save the sheet as a picture
print([t.get_text() | Only a check that all three species are in the legend
:::

In a notebook the chart appears below the cell. Notice the title: it says what the reader should see, not “Scatter plot of bill length and depth”. Different marker shapes keep the groups apart for readers who cannot tell the colours apart.

## Several charts on one sheet

```python A grid of axes
import matplotlib.pyplot as plt
import numpy as np

epochs = np.arange(1, 31)
train = 2.0 * np.exp(-epochs / 8) + 0.10
valid = 2.0 * np.exp(-epochs / 8) + 0.25 + 0.012 * np.maximum(0, epochs - 12)

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
left.plot(epochs, train)
left.set(title="Training loss", xlabel="Epoch", ylabel="Loss")
right.plot(epochs, valid, color="tab:orange")
best = epochs[valid.argmin()]
right.axvline(best, linestyle="--", color="grey")
right.annotate(f"best at {best}", (best, valid.min()), xytext=(best + 3, 1.0), arrowprops={"arrowstyle": "->"})
right.set(title="Validation loss", xlabel="Epoch")
fig.tight_layout()
print("stop at epoch", best)
```

```output
stop at epoch 24
```

::: lines
epochs = | The numbers 1 to 30. An [[epoch]] is one pass through the training data
train = … valid = | Two invented curves. Both fall, but the second gets a slow rise added after epoch 12
fig, (left, right) = | One row with two charts
left.plot … left.set | A line, then title and labels in one call
right.plot | The second curve in another colour
best = | `argmin` finds the position of the lowest value
right.axvline … right.annotate | A dashed vertical line at that epoch, and a note with an arrow
:::

These invented curves show the picture you will look at most often in deep learning. `sharey=True` puts both on the same scale, so they can be compared.

## Seaborn: statistics in one line

[Seaborn](https://seaborn.pydata.org/) reads DataFrames directly and handles grouping, colours and legends.

```python The same data, less code
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv"
df = pd.read_csv(URL)

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
sns.histplot(df, x="flipper_length_mm", hue="species", bins=20, ax=ax[0])
sns.boxplot(df, x="species", y="body_mass_g", ax=ax[1])
corr = df.select_dtypes("number").drop(columns="year").corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[2])
fig.tight_layout()
print(corr.loc["flipper_length_mm", "body_mass_g"].round(2))
```

```output
0.87
```

::: lines
fig, ax = plt.subplots(1, 3 | Three charts in one row: `ax[0]`, `ax[1]` and `ax[2]`
sns.histplot | How are the flipper lengths spread? `hue` gives each species its own colour
sns.boxplot | The box holds the middle half of the birds, and the line inside it is the median
corr = | Keep the columns with numbers, leave out the year, and compare each pair
sns.heatmap | `annot` writes the numbers into the cells. `vmin` and `vmax` fix the colour scale
print(corr.loc | Flipper length and body mass go together closely
:::

A heat map of [[correlation|correlations]] needs a colour scale fixed from −1 to 1, with a neutral middle. Otherwise the same colour means different things in different charts.

## Common mistakes

::: mistake Cutting the axis of a bar chart
Bars are compared by length. If the axis starts at 90, a difference between 91 and 93 looks like a factor of three. Bars start at zero. Lines and points need not.
:::

- **Too many colours.** Beyond about six, nobody can match them to the legend. Highlight one group and turn the rest grey.
- **No units.** “Mass” in what?
- **Overplotting.** Ten thousand dots make a blob. Lower `alpha`, or use a two-dimensional histogram.
- **Drawing only the average.** Show the spread, or the number of cases, beside it.

## Try it yourself

```exercise
{"id":"bins","level":1,"q":"A histogram covers 170 to 230 mm with 12 equal bins. How wide is each bin, in mm?","answer":5,"tolerance":0.01,"slips":[{"value":19.17,"say":"Subtract the start of the range first."}],"hints":["What is the length of the whole range?","60 mm divided among 12 bins."],"solution":["$(230 - 170)/12 = 5$ mm. Try 3 bins and then 100 on the same data: too few hides the groups, too many shows only noise."]}
```

```exercise
{"id":"cut","level":2,"q":"The axis of a bar chart starts at 90. Two bars show 91 and 93. How many times as tall as the first bar is the second one *drawn*?","answer":3,"tolerance":0.01,"slips":[{"value":1.02,"say":"That is the true ratio of the numbers. What does the eye see when the first 90 are cut off?"},{"value":2,"say":"That is the difference. Compare the two heights that remain."}],"hints":["How tall is each bar above 90?","1 and 3."],"solution":["Above 90 the bars are $91 - 90 = 1$ and $93 - 90 = 3$ units tall.","$3 / 1 = 3$ times as tall, although the number is only about 2% larger."]}
```

```exercise
{"id":"stones","level":3,"q":"A famous study compared two treatments for kidney stones. For small stones, A cured 81 of 87 patients and B cured 234 of 270. For large stones, A cured 192 of 263 and B cured 55 of 80. A is better in both groups. By how many percentage points is B ahead when the groups are put together?","answer":4.57,"tolerance":0.06,"slips":[{"value":-4.57,"say":"Look again who is ahead overall."},{"value":5.9,"say":"That is the lead of A for small stones. Add up the patients of both groups first."}],"hints":["A cured 81 + 192 of 87 + 263 patients.","273 of 350, and for B 289 of 350."],"solution":["A: $273 / 350 = 78.0\\%$. B: $289 / 350 = 82.57\\%$. B seems ahead by 4.57 points.","The doctors gave A mostly to patients with *large* stones, the harder cases. The mix differs, not the quality. (Charig and colleagues, British Medical Journal, 1986.)"]}
```

**A larger challenge.** In the notebook, draw one chart that would let a stranger tell the three species apart from two measurements. Then remove everything from it that can be removed without losing the message.

## Check your understanding

```quiz
[
 {"id":"q1","q":"In all the data together, y falls as x grows. In each of the three groups it rises. What do you report?","options":[
  {"t":"The overall trend, since it uses the most data","why":"It describes the mixture of groups, not what happens inside any of them."},
  {"t":"There is no relationship","why":"There is a clear one inside each group."},
  {"t":"Both, explaining that the groups differ","ok":true,"why":"The reader needs to know that mixing the groups reverses the pattern."}]},
 {"id":"q2","q":"Which chart suits the question “how did loss change over 200 epochs”?","options":[
  {"t":"A pie chart","why":"Pies show parts of one whole, and badly even then."},
  {"t":"A line","ok":true,"why":"The order of the epochs matters, and a line shows it."},
  {"t":"A box plot","why":"That throws away the order."}]},
 {"id":"q3","q":"What is `ax` in `fig, ax = plt.subplots()`?","options":[
  {"t":"One chart on the figure, with its own scales and labels","ok":true,"why":"Almost every drawing command is a method of ax."},
  {"t":"The x axis","why":"The name is confusing. An Axes contains both axes."},
  {"t":"The saved file","why":"That is made by `fig.savefig`."}]}
]
```

## Summary

- Choose a chart by the question. Let the title give the answer.
- Use `fig, ax = plt.subplots()` and methods on `ax`.
- Label units, start bars at zero, use shape as well as colour.
- Split by group before you trust a trend.

## Further reading

- [Matplotlib quick start](https://matplotlib.org/stable/users/explain/quick_start.html).
- [Claus Wilke: Fundamentals of Data Visualization](https://clauswilke.com/dataviz/), a free book on why some charts work.
