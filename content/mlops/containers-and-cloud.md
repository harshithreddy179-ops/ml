## What are we learning?

How to pack a program so that it runs the same everywhere, and what it means to rent a computer in the cloud.

After this lesson you can:

- explain what an image and a container are,
- read and write a simple Dockerfile,
- arrange its lines so that building takes seconds and not minutes,
- choose between a rented computer, a container service and a function that only runs on demand.

## Why does it matter?

“But it works on my computer!” Yours has Python 3.13, the right library and the font for the diagrams. The server has none of it. Every program stands on a tower of other programs, and if one stone is different, it falls over. A container solves this in a simple way: you ship the whole tower. This is how nearly all models get from the desk into the world today.

## The idea in plain words

An [[container-image|image]] is a frozen, complete little computer: a small Linux, Python, your packages, your code, your model. A [[container|container]] is such an image, switched on. You can start one, or a hundred of the same, on your laptop or on a server on the other side of the world. They all begin in exactly the same state.

The recipe for an image is a text file, the **Dockerfile**. Each line adds a layer on top. Docker remembers all layers. If a line and everything above it are unchanged, it takes the finished layer. But as soon as one line has changed, everything **below** it is built again. You know this from the [pipelines](#/learn/ml-pipelines).

::: analogy The shipping container
In the past, every ship was loaded by hand: sacks, barrels, boxes, for days. Then came the steel box with one fixed size. Nobody in the harbour has to know what is inside. Crane, ship, train and truck all fit. That is exactly what Docker did for programs. It even borrowed the name.
:::

## See it happen

@lab layers

1. Build once, change app.py, and build again. How long do you wait because of one changed line?
2. Move the installation of the packages above the line that copies the code. What does the second build cost now?
3. Where would you put a model file that changes every day?

## The mathematics

How much does it cost to rent a computer? Not the work counts, but the time during which it is switched on. If a computer costs $c$ per hour and is busy for the share $\rho$ of the time, an hour of real work costs

$$
\text{price of one busy hour} = \frac{c}{\rho}
$$

::: symbols
$c$ | c | the price of the computer for one hour
$\rho$ | rho | the share of the time in which it works, between 0 and 1
:::

A machine for 2 dollars an hour that works for 5% of the time costs 40 dollars for each hour of work. This is why there are services that switch the container off when nobody asks. In return, the first person after a break has to wait until it has started again. This is called a cold start.

::: check Your service answers 200 questions a day, each in half a second. How busy is it?
100 seconds of 86,400, that is 0.1%. A computer that runs day and night would be a waste of money here.
:::

## A worked example

Read this Dockerfile line by line. It packs the bike service of an [earlier lesson](#/learn/model-apis).

```text Dockerfile
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model.onnx .
COPY app.py .
CMD ["fastapi", "run", "app.py", "--port", "8000"]
```

1. `FROM`: start with a small Linux that already contains Python 3.13.
2. `WORKDIR`: work in this folder from now on.
3. `COPY` the list of the packages, only the list, and install them with `RUN`. This is the slow part, and it changes rarely, so it stands at the top.
4. `COPY` the model, and then the code. They change often, so they stand at the bottom.
5. `CMD`: this happens when somebody switches the container on.

```text Build it, start it, ask it
docker build -t bikes:1 .
docker run -p 8000:8000 bikes:1          # port 8000 outside is port 8000 inside
curl -X POST localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"temp": 21, "humidity": 50, "wind": 10, "sky": "clear", "workday": true}'
```

We could not run these three commands where we check the programs of this website, because Docker is not available there. Try them on your own computer.

## Build it from scratch

The memory for layers is only a few lines long. We compare a careless and a careful Dockerfile. The seconds are round numbers of our own.

```python Why the order of the lines matters
import hashlib

# seconds that each instruction needs when it has to run (our own round numbers)
SECONDS = {"FROM": 20, "RUN pip install": 90, "COPY requirements.txt": 1, "COPY . .": 1,
           "COPY model": 5, "CMD": 0}

def build(lines, files, cache):
    """Rebuilds an image. A layer is reused only if it and everything above it are unchanged."""
    mark, total, log = "", 0, []
    for line in lines:
        used = "".join(files.values()) if line == "COPY . ." else files.get(line.split()[-1], "")
        mark = hashlib.sha256((mark + line + used).encode()).hexdigest()
        kept = mark in cache
        cache.add(mark)
        seconds = 0 if kept else next(s for name, s in SECONDS.items() if line.startswith(name))
        total += seconds
        log.append(f"      {'kept ' if kept else 'built'} {seconds:3} s  {line}")
    return total, log

careless = ["FROM python:3.13-slim", "COPY . .", "RUN pip install -r requirements.txt",
            "CMD fastapi run app.py"]
careful = ["FROM python:3.13-slim", "COPY requirements.txt",
           "RUN pip install -r requirements.txt", "COPY . .", "CMD fastapi run app.py"]

for name, lines in (("careless", careless), ("careful", careful)):
    files, cache = {"requirements.txt": "fastapi", "app.py": "version 1"}, set()
    first, _ = build(lines, files, cache)
    files["app.py"] = "version 2"
    second, log = build(lines, files, cache)
    print(f"{name}: first build {first} s, after one changed line in app.py {second} s")
    print("\n".join(log))
```

```output
careless: first build 111 s, after one changed line in app.py 91 s
      kept    0 s  FROM python:3.13-slim
      built   1 s  COPY . .
      built  90 s  RUN pip install -r requirements.txt
      built   0 s  CMD fastapi run app.py
careful: first build 112 s, after one changed line in app.py 1 s
      kept    0 s  FROM python:3.13-slim
      kept    0 s  COPY requirements.txt
      kept    0 s  RUN pip install -r requirements.txt
      built   1 s  COPY . .
      built   0 s  CMD fastapi run app.py
```

::: lines
mark = hashlib.sha256((mark + line + used).encode()).hexdigest() | The fingerprint of a layer contains the one above it. So every change travels down
used = "".join(files.values()) if line == "COPY . ." | “COPY . .” copies everything. So it depends on every single file
kept = mark in cache | Built before in exactly this way? Then it costs nothing
careful = ["FROM python:3.13-slim", "COPY requirements.txt", | First what changes rarely, then what changes often
:::

One line in another place turns 91 seconds into 1. With twenty changes a day, that is half an hour.

## The same thing with a library

Who starts your container, watches it and starts it again when it falls over? You have a choice, from much work to little work:

| Way | You take care of | Good for |
|---|---|---|
| A rented computer (virtual machine) | Everything | Training, experiments, full control |
| A container service (such as Google Cloud Run, AWS Fargate, Azure Container Apps) | Only the image | Most model APIs |
| A function on demand (such as AWS Lambda) | Only the code | Small models, few questions |
| A platform for ML (such as SageMaker, Vertex AI, Azure Machine Learning) | Data and models | Teams that want everything in one place |
| Your own [[kubernetes\|Kubernetes]] | A lot | Companies with many services |

Kubernetes is a program that spreads hundreds of containers over many computers and replaces those that fail. You should know what it is. For one model, you do not need it.

There are free ways to show a small model to others, for example Hugging Face Spaces, or a page that calculates in the browser of the visitor, as the laboratories of this website do. The offers change often, so read the current conditions before you decide.

## Common mistakes

::: mistake The forgotten computer
A rented machine with a graphics card runs through the weekend, because nobody switched it off. The invoice arrives on Monday. Set a budget alarm on the very first day, **before** you start anything, and let machines switch themselves off after an hour without work.
:::

- **Secrets in the image.** A password that was copied into a layer stays in it, even if a later line deletes it. Hand it over when starting the container.
- **`pip install` without version numbers.** Then the same Dockerfile builds something else in half a year. Write `fastapi==…` with a fixed number.
- **Images with ten gigabytes.** The training data does not belong in them. Take a “slim” image, and list in `.dockerignore` what should stay outside.

## Try it yourself

```exercise
{"id":"day","level":1,"q":"You change your code 25 times a day. With the careless order a build takes 91 seconds, with the careful one 1 second. How many minutes a day do you save?","answer":37.5,"tolerance":0.2,"slips":[{"value":2250,"say":"These are seconds."},{"value":90,"say":"That is the saving in seconds for one build."}],"hints":["$25 \\times 90$ seconds"],"solution":["$25 \\times 90 = 2250$ seconds, that is $37.5$ minutes."]}
```

```exercise
{"id":"idle","level":2,"q":"A computer costs 0.60 dollars an hour and runs day and night for 30 days. It really works for 36 hours in that month. How many dollars does one hour of real work cost?","answer":12,"tolerance":0.1,"slips":[{"value":0.6,"say":"That would be true if it only ran while it works."},{"value":432,"say":"That is the price for the whole month. Divide it by the hours of work."}],"hints":["30 days are 720 hours.","It is busy for the share 36 / 720."],"solution":["$36 / 720 = 0.05$ and $0.60 / 0.05 = 12$ dollars."]}
```

```exercise
{"id":"even","level":3,"q":"A computer that is always on costs 0.60 dollars an hour. A service that is paid by use costs 3 dollars for each hour of real work, and nothing in between. From how many hours of work a day is the computer cheaper?","answer":4.8,"tolerance":0.05,"slips":[{"value":14.4,"say":"That is the price of the computer for one day. How many hours of the service do you get for it?"},{"value":5,"say":"3 / 0.6 is 5, but that is the ratio of the prices, not the hours."}],"hints":["The computer costs $24 \\times 0.60$ dollars a day.","Divide by 3 dollars."],"solution":["$14.40 / 3 = 4.8$ hours a day. Below that, pay by use. Above it, take the computer."]}
```

**A larger challenge.** Install Docker, pack the service of the lesson on model APIs, and start it. Then change one word in `app.py` and look at the output of the second build: which layers say “CACHED”?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What is the difference between an image and a container?","options":[
  {"t":"None, two words for the same thing","why":"One is the frozen template, the other is running."},
  {"t":"The image is the frozen template, a container is one that is switched on","ok":true,"why":"From one image you can start as many containers as you like."},
  {"t":"An image contains pictures","why":"The word is misleading. It contains a complete system of files."}]},
 {"id":"q2","q":"Why is the list of packages copied alone, before the rest of the code?","options":[
  {"t":"So that a change in the code does not force a new installation","ok":true,"why":"The layer with the packages lies above the code and stays as it is."},
  {"t":"Because pip needs an empty folder","why":"It does not care about other files."},
  {"t":"To save space","why":"The size stays the same. It is about time."}]},
 {"id":"q3","q":"Your model gets 50 questions a day. What fits best?","options":[
  {"t":"A Kubernetes cluster with three machines","why":"That is a freight train for one letter."},
  {"t":"A machine with a graphics card, day and night","why":"It would do nothing for more than 99% of the time, and cost money all the while."},
  {"t":"A service that only runs when somebody asks","ok":true,"why":"You pay for seconds. In return, the first question after a break takes longer."}]}
]
```

## Summary

- An image is a complete frozen system. A container is one that is running.
- A changed line in the Dockerfile rebuilds everything below it. What changes rarely belongs at the top.
- In the cloud you pay for the time that something is switched on. Idle machines are the most expensive ones.
- Take the simplest service that does the job, and set a budget alarm first.

## Further reading

- Docker, [Get started](https://docs.docker.com/get-started/): the official introduction
- FastAPI, [FastAPI in containers](https://fastapi.tiangolo.com/deployment/docker/): the same Dockerfile, explained by its makers
- Google Cloud, [MLOps: continuous delivery and automation pipelines in machine learning](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning): three levels of maturity, from by hand to fully automatic
