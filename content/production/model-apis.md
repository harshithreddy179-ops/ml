## What are we learning?

How other programs ask a model a question over the network, and how the model protects itself against bad questions.

After this lesson you can:

- explain what an API is, and read a request and its answer,
- check every input before it reaches the model,
- choose the right status code for success, a bad request and a broken service,
- build a small service with FastAPI and test it without starting a server.

## Why does it matter?

The people who need a prediction do not have your notebook open. The app on the phone, the website and the program of the accounting department are all written by others, in other languages. They need one simple agreement: send this, and you will get that. Such an agreement between programs is called an [[api|API]]. It is the point where your model meets the real world, and the real world sends words in place of numbers, Fahrenheit in place of Celsius, and sometimes nothing at all.

## The idea in plain words

A program sends a **request** to an address: a small text, usually in the format JSON, such as `{"temp": 21, "sky": "clear"}`. The service reads it, asks the model, and sends back an **answer** with a number in front, the status code:

- **200**: fine, here is the result.
- **422**: I understand your text, but I cannot work with it. You have to change something. (Many services use 400 for this.)
- **500**: something broke on my side. It is not your fault.

The most important part is the check between the two. A model never complains. Give it 210 degrees, and it calculates happily. So the service has to complain for it.

::: analogy The counter at the pharmacy
You do not walk into the storeroom yourself. You hand in a prescription at the counter. The pharmacist checks it: is it readable, is the dose possible? If not, you get it back with a note that says exactly what is wrong. A pharmacist who hands out *something* in every case would be a danger.
:::

## See it happen

@lab service

1. Send all six prepared requests to the careful service. Which status does each one get?
2. Switch the checks off, and send the day in Fahrenheit again. What is so dangerous about the answer?
3. Find a request that passes all checks and is nonsense all the same.

## The mathematics

No service works all the time. If it answers a share $p$ of all requests, then a chain of $k$ services, each of which needs the next, only works if all of them do. And if a request fails by chance, you can try again:

$$
P(\text{chain works}) = p^{\,k} \qquad\quad P(\text{one of } r \text{ tries works}) = 1 - (1 - p)^{r}
$$

::: symbols
$p$ | p | the share of requests that one service answers, for example 0.99
$k$ | k | how many services stand in a row
$r$ | r | how often you try
:::

Trying again helps only against bad luck. If the service refuses your request because it is wrong, it will refuse it a hundred times.

::: check A service is available for 99.9% of the time. How long may it be silent in a month of 30 days?
0.1% of $30 \times 24 \times 60 = 43{,}200$ minutes, that is about 43 minutes.
:::

## A worked example

One request, step by step. The sender writes `{"temp": 210, "sky": "sunny"}`.

1. Is it JSON at all? Yes.
2. Is `temp` there, and is it a number? Yes, 210.
3. Is it between −30 and 50? No. Write down the first problem.
4. Is `sky` one of clear, cloudy, wet? No. Write down the second problem.
5. The list is not empty. Do **not** ask the model. Answer 422, with both problems.

It is kind to name all problems at once. Otherwise the sender repairs one, sends it again, and gets the next complaint.

## Build it from scratch

Python can do all of this without any extra package. The model here is a rule with three numbers, so that you can look at everything else.

```python A service with nothing but Python
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MODEL = {"version": 1, "start": 1500, "per_degree": 130, "wet": -1600}
LIMITS = {"temp": (-30, 50)}
SKIES = ["clear", "cloudy", "wet"]

def problems(day):
    """Everything that is wrong with a request. An empty list means: fine."""
    if not isinstance(day, dict):
        return ["send an object such as {\"temp\": 21, \"sky\": \"clear\"}"]
    found = []
    temp = day.get("temp")
    if type(temp) not in (int, float):
        found.append("temp: a number is missing")
    elif not LIMITS["temp"][0] <= temp <= LIMITS["temp"][1]:
        found.append(f"temp: {temp} is not between -30 and 50 degrees")
    if day.get("sky") not in SKIES:
        found.append(f"sky: choose one of {', '.join(SKIES)}")
    return found

class Service(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            day = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            wrong = problems(day)
        except ValueError:
            wrong = ["this is not JSON"]
        if wrong:
            return self.answer(422, {"problems": wrong})
        rides = MODEL["start"] + MODEL["per_degree"] * day["temp"]
        rides += MODEL["wet"] * (day["sky"] == "wet")
        self.answer(200, {"rides": max(0, round(rides)), "model": MODEL["version"]})

    def answer(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass

server = HTTPServer(("127.0.0.1", 0), Service)
threading.Thread(target=server.serve_forever, daemon=True).start()
address = f"http://127.0.0.1:{server.server_port}/predict"

def ask(text):
    try:
        with urlopen(Request(address, text.encode())) as reply:
            return reply.status, json.load(reply)
    except HTTPError as error:
        return error.code, json.load(error)

for text in ['{"temp": 21, "sky": "clear"}', '{"temp": 21, "sky": "wet"}',
             '{"temp": 210, "sky": "sunny"}', '{"temp": "warm"}', 'hello']:
    status, reply = ask(text)
    print(f"{text}\n   {status} {json.dumps(reply)}")
server.shutdown()
```

```output
{"temp": 21, "sky": "clear"}
   200 {"rides": 4230, "model": 1}
{"temp": 21, "sky": "wet"}
   200 {"rides": 2630, "model": 1}
{"temp": 210, "sky": "sunny"}
   422 {"problems": ["temp: 210 is not between -30 and 50 degrees", "sky: choose one of clear, cloudy, wet"]}
{"temp": "warm"}
   422 {"problems": ["temp: a number is missing", "sky: choose one of clear, cloudy, wet"]}
hello
   422 {"problems": ["this is not JSON"]}
```

::: lines
def problems(day): | The counter. It collects everything that is wrong, and never asks the model
if type(temp) not in (int, float): | An honest test for numbers. In Python, True counts as 1, so isinstance would let it through
class Service(BaseHTTPRequestHandler): | Python calls do_POST for every request that arrives
return self.answer(422, {"problems": wrong}) | A bad request stops here
self.answer(200, {"rides": max(0, round(rides)), "model": MODEL["version"]}) | The answer says which model gave it. When somebody complains in March, you can find out
threading.Thread(target=server.serve_forever, daemon=True).start() | The service runs beside the program, so that the same program can play the customer
with urlopen(Request(address, text.encode())) as reply: | A real request over the network, even if it only goes to your own computer
:::

## The same thing with a library

Nobody writes all these checks by hand. With FastAPI, you **describe** a correct request, and the checks follow from the description. So does a page with documentation, at the address `/docs`.

```python The same service with FastAPI
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bikes.csv"
year = pd.read_csv(URL).query("date < '2012'")

class Day(BaseModel):
    temp: float = Field(ge=-30, le=50, description="degrees Celsius")
    humidity: float = Field(ge=0, le=100, description="percent")
    wind: float = Field(ge=0, le=150, description="km/h")
    sky: Literal["clear", "cloudy", "wet"]
    workday: bool

class Answer(BaseModel):
    rides: int
    model_version: str

names = list(Day.model_fields)
columns = make_column_transformer((OneHotEncoder(), ["sky"]), remainder="passthrough")
model = make_pipeline(columns, HistGradientBoostingRegressor(random_state=0))
model.fit(year[names], year.rides)

app = FastAPI(title="Bike rides")

@app.post("/predict")
def predict(day: Day) -> Answer:
    rides = model.predict(pd.DataFrame([day.model_dump()]))[0]
    return Answer(rides=max(0, round(rides)), model_version="2011-a")

@app.get("/health")
def health():
    return {"ok": True}

client = TestClient(app)
good = {"temp": 21, "humidity": 55, "wind": 12, "sky": "clear", "workday": True}
print(client.post("/predict", json=good).json())
reply = client.post("/predict", json=good | {"temp": 210, "sky": "sunny"})
print(reply.status_code)
for problem in reply.json()["detail"]:
    print("  ", problem["loc"][-1], "->", problem["msg"])
print(client.get("/health").json())
```

```output
{'rides': 4774, 'model_version': '2011-a'}
422
   temp -> Input should be less than or equal to 50
   sky -> Input should be 'clear', 'cloudy' or 'wet'
{'ok': True}
```

::: lines
class Day(BaseModel): | The description of a correct request: names, types and limits
sky: Literal["clear", "cloudy", "wet"] | Only these three words are allowed
def predict(day: Day) -> Answer: | When this function runs, the day has already been checked
@app.get("/health") | A tiny address that only says “I am alive”. Other programs ask it every few seconds
client = TestClient(app) | Sends requests to the app without a network. So you can test it in a second
:::

The model is loaded **once**, when the program starts, and not for every request. To let the service really run on a computer, save the program as `app.py`:

```text Starting the service
pip install "fastapi[standard]"
fastapi run app.py        # listens on port 8000
                          # http://localhost:8000/docs shows the documentation
```

## Common mistakes

::: mistake An answer for everything
“If the sky is unknown, we just take clear.” Then a typing mistake in an app gives wrong predictions for months, and all lights stay green. A loud error is a gift. A silent one is expensive.
:::

- **Loading the model in every request.** It works, and is a hundred times too slow.
- **Internal details in error messages.** A stranger does not have to know your folders and library versions. Write them into your own log.
- **No limits.** A list with ten million days brings the service down. Limit the size of a request, and how often somebody may ask.
- **Open for everybody.** A real service checks who is asking. Never write the password into the code.

## Try it yourself

```exercise
{"id":"chain","level":1,"q":"An app needs three services one after another. Each one answers 99% of all requests. What percentage of requests works from beginning to end? One decimal place.","answer":97,"tolerance":0.1,"slips":[{"value":99,"say":"That is right for one service. All three have to work."},{"value":96,"say":"Subtracting 1% each time would even give 97. Better multiply: 0.99 · 0.99 · 0.99."}],"hints":["$0.99^3$"],"solution":["$0.99^3 = 0.9703$, so about $97.0$%."]}
```

```exercise
{"id":"again","level":2,"q":"A service fails by chance in 5% of all cases. Your program tries up to three times. In how many of 100,000 cases does it still fail? (The failures have nothing to do with each other.)","answer":12.5,"tolerance":0.6,"slips":[{"value":15000,"say":"More tries make it better, not worse. All three have to fail."},{"value":250,"say":"That is for two tries."}],"hints":["All three tries fail with the chance $0.05^3$."],"solution":["$0.05^3 = 0.000125$. In 100,000 cases that is $12.5$, so 12 or 13."]}
```

```exercise
{"id":"down","level":3,"q":"Your service depends on a weather service that is available 99.5% of the time, and on a database with 99.9%. Your own program works 99.8% of the time. For how many minutes a day must you expect silence? One decimal place.","answer":11.5,"tolerance":0.6,"slips":[{"value":2.9,"say":"That is only your own program. The other two can fail as well."},{"value":7.2,"say":"That is only the weather service."}],"hints":["All three work: $0.995 \\times 0.999 \\times 0.998$.","A day has 1,440 minutes."],"solution":["$0.995 \\times 0.999 \\times 0.998 = 0.99201$. So about 0.8% of 1,440 minutes are missing, about $11.5$ minutes. More than half of it comes from a service that is not even yours."]}
```

**A larger challenge.** Give the FastAPI service a second address, `/predict-many`, that takes a list of up to 100 days and answers all of them with one call of the model.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Somebody sends the word \"warm\" as the temperature. Which answer is right?","options":[
  {"t":"200, with the mean of all days","why":"The sender would believe that everything is fine."},
  {"t":"500, because the model cannot calculate with a word","why":"500 means that the service is broken. Here the request is wrong, and the sender can repair it."},
  {"t":"422, with a sentence that says what is wrong","ok":true,"why":"The sender learns that it is their turn, and what to change."}]},
 {"id":"q2","q":"Why does the answer contain the version of the model?","options":[
  {"t":"So that you can find out later which model gave this answer","ok":true,"why":"When somebody complains weeks later, another model may be running. Without the version you search in the dark."},
  {"t":"Because JSON demands it","why":"JSON does not care what is in it."},
  {"t":"So that the sender can choose a better one","why":"That would be another function. Here it is a trace for the search for mistakes."}]},
 {"id":"q3","q":"A request passes all checks: 21 degrees, clear, on 1 January in Washington. What does this show?","options":[
  {"t":"Checks are useless","why":"They stop most mistakes. They just cannot stop all of them."},
  {"t":"Checks find impossible values, not unlikely ones","ok":true,"why":"For that you have to watch what arrives over time. This is the subject of the lesson on data drift."},
  {"t":"The model will refuse to answer","why":"A model never refuses. That is why we need the checks."}]}
]
```

## Summary

- An API is an agreement: send this, and you will get that.
- Check every request before the model sees it, and name all problems at once.
- 200 means fine, 422 or 400 means your mistake, 500 means mine.
- Write the version of the model into every answer.

## Further reading

- FastAPI, [First steps](https://fastapi.tiangolo.com/tutorial/first-steps/): the official tutorial, very readable
- MDN, [HTTP response status codes](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status): all codes in plain words
- OWASP, [API security top 10](https://owasp.org/API-Security/editions/2023/en/0x11-t10/): what goes wrong most often
