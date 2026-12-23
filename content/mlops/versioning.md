## What are we learning?

How to go back to any earlier state of your code, your data and your models.

After this lesson you can:

- explain why Git alone is not enough for machine learning,
- use fingerprints to tell whether two files are the same,
- store many versions of a dataset without storing everything twice,
- switch between two versions of a model in one second.

## Why does it matter?

On Friday evening, a new model goes live. On Saturday morning, the predictions are absurd. Now everything depends on one question: can you go back to Thursday, completely, within a minute? For the code, programmers have solved this long ago, with Git. But a model is code **plus** data **plus** learned numbers. If one of the three cannot be brought back, you are stuck with Saturday.

## The idea in plain words

Git remembers every state of your text files. It is excellent at that, and bad at large files: a dataset with ten gigabytes does not belong in it.

The trick is to separate the **name** from the **content**. The content goes into a large storeroom. It is stored under its own fingerprint, a short code that is calculated from the content, called a [[hash|hash]]. Git only keeps a tiny note: “here belongs the file with the fingerprint e433e2…”. If you go back to an old note, you get back the old file. This is [[data-versioning|data versioning]].

For trained models there is a [[model-registry|model registry]]: a numbered list of all models, with where they come from, and a sign that says which one is in use. Changing the model means moving the sign.

::: analogy The cloakroom of a theatre
You hand in your coat and get a small number. The number fits into every pocket, the coat does not. Whoever has the number gets exactly this coat back. Git carries the numbers, the cloakroom keeps the coats. And here is the clever part: two people with exactly the same coat would share one hook.
:::

## See it happen

@lab versions

1. Change one single digit in the file. How many of the 64 signs of the fingerprint stay the same? Is that more than chance?
2. Change it back. Do you get back the old fingerprint?
3. Save three versions, two of them with the same content. How many files does the storeroom hold?

## The mathematics

SHA-256 turns any file into 256 bits, written as 64 signs from 0 to f. How likely is it that two different files get the same fingerprint? With $n$ files and $b$ bits, the chance is at most about

$$
P(\text{two are equal by chance}) \approx \frac{n^2}{2^{\,b + 1}}
$$

::: symbols
$n$ | n | how many different files there are
$b$ | b | the number of bits of the fingerprint. One sign has 4 bits
$2^{b+1}$ | two to the power of b plus one | an enormous number, even for a small b
:::

With $b = 256$ and a billion billion files ($n = 10^{18}$), this is about $10^{36} / 10^{77}$. You would win the lottery every week of your life first. So we may say: same fingerprint, same file.

::: check In the logbook, we kept only the first 8 signs. Is that enough for a thousand files?
8 signs are 32 bits. The chance is about $1000^2 / 2^{33}$, roughly 1 in 8,600. Enough for a project. Not enough for a storeroom with millions of files.
:::

## A worked example

A dataset consists of 12 files, one for each month, 100 MB each. Every month, a new file is added, and nothing else changes. After a year with 12 more months, there are 13 versions.

- **Copying the folder each time**: $12 + 13 + \dots + 24 = 234$ files, 23.4 GB.
- **Storing by fingerprint**: 24 different files, 2.4 GB. All 13 versions can still be brought back exactly.

The more the versions have in common, the greater the gain. But if somebody writes all the data into **one** large file, every new line makes a new large file. How you cut your data decides how well this works.

## Build it from scratch

A storeroom, a function that saves, and one that brings back. Git and DVC work in the same way inside.

```python Version control in thirty lines
import hashlib
import json
import pathlib
import shutil

STORE = pathlib.Path("store")
STORE.mkdir(exist_ok=True)

def mark(data: bytes):
    """The fingerprint of some bytes. One changed letter gives a completely different one."""
    return hashlib.sha256(data).hexdigest()

def save(folder, note):
    """Remembers all files of a folder. Equal files are stored only once."""
    files = {}
    for path in sorted(pathlib.Path(folder).iterdir()):
        data = path.read_bytes()
        files[path.name] = mark(data)
        (STORE / files[path.name]).write_bytes(data)
    text = json.dumps({"note": note, "files": files}, sort_keys=True).encode()
    (STORE / mark(text)).write_bytes(text)
    return mark(text)

def load(version, folder):
    """Brings back a folder exactly as it was."""
    shutil.rmtree(folder, ignore_errors=True)
    pathlib.Path(folder).mkdir()
    for name, file in json.loads((STORE / version).read_bytes())["files"].items():
        data = (STORE / file).read_bytes()
        assert mark(data) == file, f"{name} was changed in the store"
        (pathlib.Path(folder) / name).write_bytes(data)

box = pathlib.Path("data")
box.mkdir(exist_ok=True)
(box / "2011.csv").write_text("date,rides\n2011-01-01,985\n2011-01-02,801\n")
(box / "2012.csv").write_text("date,rides\n2012-01-01,2294\n")
first = save("data", "as downloaded")
(box / "2012.csv").write_text("date,rides\n2012-01-01,2294\n2012-01-02,1951\n")
second = save("data", "one more day")

print("version 1:", first[:12], "\nversion 2:", second[:12])
print("files in the store:", len(list(STORE.iterdir())), "for 2 versions of 2 files")
load(first, "data")
print("back to version 1:", repr((box / "2012.csv").read_text()))
print(mark(b"2011-01-01,985")[:16], "\n" + mark(b"2011-01-01,986")[:16])
```

```output
version 1: f6409ba02594 
version 2: 89ac96a75475
files in the store: 5 for 2 versions of 2 files
back to version 1: 'date,rides\n2012-01-01,2294\n'
c1eb8d987b3b2c16 
2d9977fe47d6212a
```

::: lines
return hashlib.sha256(data).hexdigest() | The fingerprint of the content. The name of the file plays no part in it
(STORE / files[path.name]).write_bytes(data) | The file is stored under its fingerprint. If it is already there, the same bytes are written once more, and nothing grows
text = json.dumps({"note": note, "files": files}, sort_keys=True).encode() | The version itself is only a small note: which name belongs to which fingerprint
return mark(text) | The note gets a fingerprint, too. It is the name of the version
assert mark(data) == file, f"{name} was changed in the store" | When reading, we calculate again. So nobody can change an old file secretly
:::

There are 5 files in the store: 2011.csv once, 2012.csv twice, and the two notes. Two versions with two files each, and the unchanged file was not stored again.

## The same thing with a library

With DVC, it looks like this. The commands were run in this order for this lesson.

```text Data under control
git init && dvc init
dvc add days.csv                # puts the file into the storeroom
cat days.csv.dvc                # this small note goes into Git
    outs:
    - md5: e433e2e80b3860e813b2a37dd65a5733
      size: 26811
      hash: md5
      path: days.csv
git add days.csv.dvc .gitignore && git commit -m "bike data, 2011 and 2012"

git checkout HEAD~1 -- days.csv.dvc     # the note from one version earlier
dvc checkout                            # ... and the data that belongs to it
```

For models, MLflow has a registry. The program that answers asks for the **champion**, and never for a number. So you can exchange the model without touching the program.

```python A registry with a champion
import logging

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.linear_model import Ridge

logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("alembic").setLevel(logging.ERROR)

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
days = pd.read_csv(URL)
names = ["temp", "humidity", "wind"]
mlflow.set_tracking_uri("sqlite:///runs.db")
client = MlflowClient()

for until in ("2012-01-01", "2012-07-01"):
    past = days[days.date < until].tail(60)
    with mlflow.start_run():
        model = Ridge().fit(past[names], past.rides)
        saved = mlflow.sklearn.log_model(model, name="model", registered_model_name="bikes",
                                         input_example=past[names][:1])
    client.set_model_version_tag("bikes", saved.registered_model_version, "data_until", until)

day = pd.DataFrame([{"temp": 20.0, "humidity": 50, "wind": 10.0}])
for chosen in ("1", "2", "1"):
    client.set_registered_model_alias("bikes", "champion", chosen)
    model = mlflow.pyfunc.load_model("models:/bikes@champion")
    print(f"champion is version {chosen}:", round(model.predict(day)[0]), "rides")
```

```output
champion is version 1: 5528 rides
champion is version 2: 7544 rides
champion is version 1: 5528 rides
```

::: lines
saved = mlflow.sklearn.log_model(model, name="model", registered_model_name="bikes", | Stores the model and enters it in the list. The registry counts by itself: version 1, version 2
client.set_model_version_tag("bikes", saved.registered_model_version, "data_until", until) | A note on the version: with which data was it made?
client.set_registered_model_alias("bikes", "champion", chosen) | Moves the sign “champion” to this version
model = mlflow.pyfunc.load_model("models:/bikes@champion") | “Give me whoever is the champion now”
:::

The last line of the output is the most valuable one: with one command, we are back at version 1. This is called a [[rollback|rollback]].

## Common mistakes

::: mistake Overwriting the raw data
“I have just corrected the three wrong rows in the file.” Now nobody can find out what was there, and all earlier results cannot be explained. Raw data is only read. Corrections happen in a step of the pipeline, where everybody can see them.
:::

- **Passwords in Git.** Git never forgets. If a password was in it once, it stays in the history. Change the password at once. Use environment variables from the start.
- **A version without its origin.** Version 7 is worth little if nobody knows which code, data and settings made it. Put the number of the Git commit into the registry.
- **Never trying the way back.** Do a rollback on a quiet day, on purpose. Then it will also work on the bad one.

## Try it yourself

```exercise
{"id":"signs","level":1,"q":"A fingerprint consists of 64 signs from 0 to f (16 possibilities). Two fingerprints have nothing to do with each other. At how many places do you expect the same sign by chance?","answer":4,"tolerance":0.01,"slips":[{"value":0,"say":"By chance, one in 16 places agrees."},{"value":16,"say":"16 is the number of possible signs. The chance for each place is 1 / 16."}],"hints":["$64 \\times \\frac{1}{16}$"],"solution":["$64 / 16 = 4$ places. If you count about four in the laboratory, the two fingerprints have nothing in common."]}
```

```exercise
{"id":"store","level":2,"q":"A dataset has 20 files of 50 MB each. In each of 10 later versions, exactly 2 files change. How many megabytes does a storeroom need that works with fingerprints?","answer":2000,"tolerance":1,"slips":[{"value":11000,"say":"That is 11 full copies. Unchanged files are kept only once."},{"value":1000,"say":"That is only the new files. The first version is needed as well."}],"hints":["First version: $20 \\times 50$ MB.","Each later version: $2 \\times 50$ MB."],"solution":["$1000 + 10 \\times 100 = 2000$ MB. Full copies would need 11,000."]}
```

```exercise
{"id":"collision","level":3,"q":"You shorten the fingerprints to 6 signs (24 bits) and have 2,000 files. How likely is it, in percent, that two different files get the same one? Use the formula.","answer":11.9,"tolerance":0.2,"slips":[{"value":0.119,"say":"As a share this is right. The question asks for percent."},{"value":23.8,"say":"Below the line stands 2 to the power of 25, not 24."}],"hints":["$n^2 = 4{,}000{,}000$","$2^{25} = 33{,}554{,}432$"],"solution":["$4{,}000{,}000 / 33{,}554{,}432 = 0.119$, that is $11.9$%. Far too much. A few signs more cost nothing."]}
```

**A larger challenge.** Give the small program a function `compare(a, b)` that says which files were added, removed or changed between two versions. You need only the two notes for this, not the data.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Two files with different names have the same SHA-256 fingerprint. What do you conclude?","options":[
  {"t":"Their contents are the same","ok":true,"why":"The name is not part of the calculation, and a coincidence is practically impossible."},
  {"t":"One of them is damaged","why":"Damage would change the fingerprint."},
  {"t":"Nothing, that happens all the time","why":"With 256 bits it has never been seen by chance."}]},
 {"id":"q2","q":"What does Git store when you use DVC?","options":[
  {"t":"The whole dataset, but compressed","why":"Then Git would be just as slow as without DVC."},
  {"t":"A small note with the fingerprint of the data","ok":true,"why":"The data itself lies in the storeroom of DVC, on your disk or in the cloud."},
  {"t":"Nothing","why":"Without the note, nobody would know which data belongs to which code."}]},
 {"id":"q3","q":"Why does the program ask for the “champion” and not for “version 12”?","options":[
  {"t":"Because it sounds nicer","why":"There is a real reason behind it."},
  {"t":"Because the numbers can change","why":"The number of a version never changes."},
  {"t":"Because then the model can be exchanged without changing the program","ok":true,"why":"You move the sign, forwards or back. The program does not notice it."}]}
]
```

## Summary

- Machine learning needs versions of three things: code, data and models.
- The content is stored under its fingerprint. Git keeps only the small note.
- Equal content is stored once, however many versions use it.
- A registry with a champion makes the way back as short as one command.

## Further reading

- [Pro Git](https://git-scm.com/book/en/v2): the free book. Chapters 1 to 3 are enough for the start
- DVC, [Get started: data versioning](https://doc.dvc.org/start): with all commands
- MLflow, [Model registry](https://mlflow.org/docs/latest/ml/model-registry/): versions, tags and aliases
