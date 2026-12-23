## What are we learning?

How to put a trained model into a file, and how to take it out again somewhere else.

After this lesson you can:

- say what belongs into a model file besides the weights,
- choose between JSON, joblib, skops and ONNX,
- explain why loading a pickle file from a stranger is dangerous,
- check that a loaded model still says the same as before.

## Why does it matter?

So far, every model lived inside one program. When the program ended, the model was gone. A model that helps people has to outlive its training: it is trained on Monday on a large computer, and answers on Tuesday on a small one, perhaps in a phone or in a program written in another language. The bridge between the two is a file. If this file is badly made, the model gives wrong answers without any error message. If it comes from the wrong person, it can even take over your computer.

## The idea in plain words

A trained model is only a **recipe** and some **numbers**. The recipe says what to do with the inputs. The numbers were learned. Writing both into a file is called [[serialization|serialization]].

There are two ways to do this. You can write down the numbers and let the other side bring its own recipe. Or you can pack the whole Python object, with everything that is attached to it. The second way is convenient, and Python calls it [[pickle|pickle]]. But a pickle file is not a list of numbers. It is a **small program** that rebuilds the object, and a program can do anything.

::: analogy Moving a cake
You can send a friend the recipe with all amounts. They bake it, and it tastes the same. Or you can send a robot that bakes the cake in their kitchen. The robot is easier for everybody. But would you let a stranger’s robot into your kitchen?
:::

## See it happen

@lab parcel

1. Decide for each file whether you would load it, first without looking inside.
2. Now look inside. Which two lines give the dangerous files away?
3. Find the file that you refused although it was harmless. Was refusing wrong?

## The mathematics

Numbers in a file cost space: a model with $n$ numbers of $b$ bytes needs $n \cdot b$ bytes. So people round. How much harm does that do? For a linear model, each weight may be wrong by half of the last digit that is kept. If we keep $d$ digits after the point, the prediction moves by at most

$$
\left| \hat y_{\text{saved}} - \hat y \right| \le \tfrac12 \cdot 10^{-d} \left( 1 + \sum_{i} |x_i| \right)
$$

::: symbols
$\hat y$ | y hat | the prediction of the original model
$\hat y_{\text{saved}}$ | y hat saved | the prediction of the model from the file
$d$ | d | how many digits after the point were kept
$x_i$ | x i | the value of feature number i. The 1 stands for the start value, which is rounded, too
:::

::: check Our bike model has features of about 2, 4, 9, 0.5, 1 and 1. We keep three digits. Do we have to worry?
No. The sum is about 17.5, plus 1. Half of 0.001 times 18.5 is 0.009. That is one hundredth of a bike ride.
:::

## A worked example

What does the other side need to know to use a bike model? Suppose the file only says `[4021.5, 131.2, -24.6]`.

| Question | What happens without an answer |
|---|---|
| Which number belongs to which column? | Wind and humidity are swapped. No error, only nonsense |
| Which unit? | Somebody sends 70 degrees Fahrenheit |
| What was done before the model? | The training divided by 10, the other program does not |
| Trained on what, and when? | Nobody knows whether the model is old |
| Which version is it? | Two people talk about two different models |

So a good file holds the names and the order of the inputs, the units, the preparation, the period of the data, and a version, next to the weights.

## Build it from scratch

We train on the bike rentals of 2011 in Washington, write a file that a human can read, and use it in a part of the program that knows nothing about scikit-learn.

```python A model that fits into a text file
import json
import pandas as pd
from sklearn.linear_model import Ridge

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
year = pd.read_csv(URL).query("date < '2012'")

def features(temp, humidity, wind, sky, workday):
    t = temp / 10
    return [t, t**2, t**3, humidity / 100, wind / 10,
            sky == "cloudy", sky == "wet", workday]

columns = ["temp", "humidity", "wind", "sky", "workday"]
rows = [features(*row) for row in year[columns].values]
model = Ridge(alpha=0.1).fit(rows, year.rides)

box = {"name": "bikes", "version": 1, "trained_on": "2011-01-01 to 2011-12-31",
       "inputs": columns, "start": round(model.intercept_, 3),
       "weights": model.coef_.round(3).tolist()}
with open("bikes-1.json", "w") as file:
    json.dump(box, file, indent=1)

# From here on: another program, on another day, without scikit-learn.
with open("bikes-1.json") as file:
    saved = json.load(file)

def predict(day):
    x = features(*(day[name] for name in saved["inputs"]))
    return saved["start"] + sum(w * v for w, v in zip(saved["weights"], x))

day = {"temp": 21, "humidity": 55, "wind": 12, "sky": "clear", "workday": 1}
print(open("bikes-1.json").read()[:150], "...")
print("size:", len(json.dumps(box)), "characters")
print("loaded model:  ", round(predict(day)))
print("original model:", round(model.predict([features(*day.values())])[0]))
```

```output
{
 "name": "bikes",
 "version": 1,
 "trained_on": "2011-01-01 to 2011-12-31",
 "inputs": [
  "temp",
  "humidity",
  "wind",
  "sky",
  "workday"
 ],
 ...
size: 238 characters
loaded model:   4925
original model: 4925
```

::: lines
def features(temp, humidity, wind, sky, workday): | The preparation. Both sides need exactly the same one. This is the part that people forget most often
box = {"name": "bikes", "version": 1, | A dictionary with the numbers and with everything a stranger has to know
json.dump(box, file, indent=1) | JSON holds only texts, numbers and lists. Reading it can never start a program
def predict(day): | The other side: a multiplication and a sum. Any language can do that
print("original model:", | The most important line: does the loaded model say the same as the original?
:::

Now the other way, the convenient one, and what is wrong with it. This class tells pickle how to rebuild it. It says: call the function `print`.

```python A model file that does something
import pickle
import pickletools

class Surprise:
    def __reduce__(self):  # tells pickle how to rebuild this object
        return print, ("This text was printed by a model file!",)

file = pickle.dumps(Surprise())
print("loading ...")
model = pickle.loads(file)
print("what came out:", model)
print("\ninside the file, read without running it:")
for code, value, _ in pickletools.genops(file):
    if value is not None or code.name in ("STACK_GLOBAL", "REDUCE"):
        print(f"  {code.name:17}", "" if value is None else value)
```

```output
loading ...
This text was printed by a model file!
what came out: None

inside the file, read without running it:
  PROTO             4
  FRAME             67
  SHORT_BINUNICODE  builtins
  SHORT_BINUNICODE  print
  STACK_GLOBAL      
  SHORT_BINUNICODE  This text was printed by a model file!
  REDUCE
```

::: lines
def __reduce__(self): | Every class may say how it wants to be rebuilt: a function, and what to pass to it. An attacker would not write print here
model = pickle.loads(file) | We only load. We never call anything. And still the text appears
for code, value, _ in pickletools.genops(file): | Reads the file like a text, step by step, without doing what it says
:::

It printed a sentence. It could just as well have deleted your files.

## The same thing with a library

For real scikit-learn models, three tools are common. `joblib` is pickle for large tables of numbers, and just as dangerous. `skops` stores the same models, but refuses to load any part that it does not know until you have agreed. [[onnx|ONNX]] translates the calculation itself, so the other side needs neither Python nor scikit-learn.

```python One model, three files
import joblib
import numpy as np
import onnxruntime
import pandas as pd
import skops.io
from skl2onnx import to_onnx
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
year = pd.read_csv(URL).query("date < '2012'")
X = year[["temp", "humidity", "wind", "sky", "workday"]].astype(
    {"temp": "float32", "humidity": "float32", "wind": "float32", "workday": "float32"})

columns = make_column_transformer((OneHotEncoder(), ["sky"]), remainder="passthrough")
model = make_pipeline(columns, HistGradientBoostingRegressor(max_iter=60, random_state=0))
model.fit(X, year.rides)

joblib.dump(model, "bikes.joblib")
skops.io.dump(model, "bikes.skops")
with open("bikes.onnx", "wb") as file:
    file.write(to_onnx(model, X[:1]).SerializeToString())

print("skops asks about:", skops.io.get_untrusted_types(file="bikes.skops"))
day = X[:1]
session = onnxruntime.InferenceSession("bikes.onnx")
inputs = {name: day[[name]].to_numpy() for name in day}
print("scikit-learn:", model.predict(day).round(2))
print("joblib:      ", joblib.load("bikes.joblib").predict(day).round(2))
print("ONNX:        ", session.run(None, inputs)[0].ravel().round(2))
```

```output
skops asks about: ['sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor']
scikit-learn: [1540.6]
joblib:       [1540.6]
ONNX:         [1540.6]
```

::: lines
columns = make_column_transformer((OneHotEncoder(), ["sky"]), remainder="passthrough") | The preparation is part of the pipeline, so it travels inside the file
joblib.dump(model, "bikes.joblib") | Convenient, for files that never leave your own hands
skops.io.get_untrusted_types(file="bikes.skops") | Lists the parts that skops does not know. You look at them and say yes or no
file.write(to_onnx(model, X[:1]).SerializeToString()) | Translates the whole pipeline. One example row tells it the names and types of the inputs
session.run(None, inputs)[0].ravel() | ONNX Runtime calculates without scikit-learn
:::

All three give the same answer. Which one should you take?

| Format | Good for | Take care |
|---|---|---|
| JSON, by hand | Small linear models, any language | You write the calculation yourself |
| joblib, pickle | Your own files, on your own machines | Never load a stranger’s file. Needs the same library versions |
| skops | Passing scikit-learn models to others | Needs scikit-learn on the other side |
| ONNX | Phones, servers, other languages | Not every model can be translated |
| safetensors | Weights of neural networks | Holds only numbers, no recipe |

For PyTorch, save the numbers with `torch.save(model.state_dict(), …)`. `torch.load` reads only plain numbers unless you switch this protection off. Leave it on.

## Common mistakes

::: mistake Saving only the model and not the preparation
The scaler, the list of categories and the way gaps are filled were learned as well. If they are missing, the loaded model gets numbers it has never seen. Put everything into one pipeline and save the pipeline.
:::

- **Another version of the library.** scikit-learn warns when a file was made by another version. Do not ignore it. Write the versions down, and train again if you can.
- **No test after loading.** Keep five inputs and their answers next to the file. Check them every time it is loaded.
- **Names such as final2_new.pkl.** Use a version number and the date of the data.

## Try it yourself

```exercise
{"id":"size","level":1,"q":"A network has 5 million weights. Each one is stored in 4 bytes. How many megabytes does the file need at least? (1 megabyte = 1 million bytes)","answer":20,"tolerance":0.1,"slips":[{"value":5,"say":"That would be right for one byte per weight."},{"value":1.25,"say":"Multiply by the bytes, do not divide."}],"hints":["$n \\cdot b$ with $n = 5$ million and $b = 4$."],"solution":["$5 \\times 4 = 20$ megabytes."]}
```

```exercise
{"id":"rounding","level":2,"q":"A linear model gets the inputs 30, 8 and 1. All weights and the start value are saved with 2 digits after the point. By how much can the prediction change at most?","answer":0.2,"tolerance":0.002,"slips":[{"value":0.4,"say":"Rounding moves a number by at most half of the last digit, so by 0.005 and not by 0.01."},{"value":0.195,"say":"The start value is rounded, too. That is the 1 in the bracket."}],"hints":["Half of $10^{-2}$ is 0.005.","The bracket is $1 + 30 + 8 + 1$."],"solution":["$0.005 \\times (1 + 30 + 8 + 1) = 0.005 \\times 40 = 0.2$."]}
```

```exercise
{"id":"swapped","level":3,"q":"A saved model has the start value 100 and the weights 5 (temperature) and −2 (wind). The other program sends the wind first and the temperature second, for a day with 20 degrees and a wind of 10. By how much is its answer too low?","answer":70,"tolerance":0.5,"slips":[{"value":180,"say":"That is the right answer of the model. The question asks for the difference."},{"value":110,"say":"That is the wrong answer of the model. Compare it with the right one."}],"hints":["Right: $100 + 5 \\times 20 - 2 \\times 10$.","Swapped: $100 + 5 \\times 10 - 2 \\times 20$."],"solution":["Right: 180. Swapped: 110. The answer is $180 - 110 = 70$ too low, and no error message appears. With names in the file, this cannot happen."]}
```

**A larger challenge.** Take a model from an earlier project, save it as ONNX, and use it in a new notebook that never imports scikit-learn. Then build a check that compares 100 answers of both.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why can loading a pickle file run a command on your computer?","options":[
  {"t":"Because the file is so large","why":"Size has nothing to do with it. Our example had less than 100 bytes."},
  {"t":"Because it contains instructions to rebuild an object, and these may call any function","ok":true,"why":"It is a small program, not a table. print and a command that deletes files are the same to it."},
  {"t":"Because Python has a bug","why":"It is no bug. The documentation of Python warns about it in red."}]},
 {"id":"q2","q":"Your model must run inside a phone app that contains no Python. What do you choose?","options":[
  {"t":"joblib","why":"It can only be read by Python with the same libraries."},
  {"t":"skops","why":"Safer than joblib, but it still needs Python and scikit-learn."},
  {"t":"ONNX","ok":true,"why":"It stores the calculation itself. There are runtimes for phones and many languages."}]},
 {"id":"q3","q":"The loaded model gives other answers than the original. What do you check first?","options":[
  {"t":"Whether the inputs are prepared in the same way and in the same order","ok":true,"why":"By far the most common reason: a missing scaler, another order, another unit."},
  {"t":"Whether the hard disk is broken","why":"Then the file would usually not load at all."},
  {"t":"Whether it needs more training","why":"The file holds the same numbers. Training is not the problem."}]}
]
```

## Summary

- A model file needs the weights, the preparation, the names of the inputs, and where it comes from.
- Pickle and joblib files are programs. Load only your own.
- skops asks before it loads something unknown. ONNX runs without Python.
- After every loading, compare a few answers with the original.

## Further reading

- scikit-learn, [Model persistence](https://scikit-learn.org/stable/model_persistence.html): the official comparison, with all warnings
- Python documentation, [pickle](https://docs.python.org/3/library/pickle.html): read the red box at the top
- [ONNX](https://onnx.ai/onnx/intro/): how the format describes a calculation
