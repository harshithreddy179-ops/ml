## The problem

A restaurant gets its bookings as messages. Everybody writes differently:

```text What people write, and what the restaurant needs
We planned Monday, but Wednesday is better. Seven people, inside.
{"day": "Wednesday", "people": 7, "place": "inside"}
```

A large chatbot can do this. But the restaurant does not want to send the names and habits of its guests to a company, and it wants to run the program on the old computer in the office. So you take a small open model and teach it exactly this one task.

There is only one problem, and it is the usual one: **there is no training data.** You will make it.

## What you need

[LoRA: teaching a large model cheaply](#/learn/lora), [Prompts and answers in a fixed form](#/learn/prompting), and [The training loop](#/learn/pytorch-training). About four hours. The model is DistilGPT-2 with 82 million numbers, about 350 MB at the first run.

One training takes three to five minutes on an ordinary laptop. On a free notebook with a graphics card it is much faster, and the same program runs there without a change.

## The data

[bookings.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bookings.csv) contains 40 messages that we wrote by hand, each with the right form. **They are only for testing, never for training.** You may look at 20 of them as often as you like. The other 20 are sealed. Open them once, at the end.

## What you will have at the end

- A program that invents as many training messages as you want.
- An adapter: a file of 2.4 MB that turns a model of 330 MB into a booking clerk.
- A table that shows honestly how good it is, field by field.

## Step by step

1. **Set the number to beat.** Write `rules`: the first weekday in the text, the first number, and a list of words such as “garden”. Our ten lines get 16 of 20 messages right. If your trained model is not better than that, throw it away.
2. **Look at the untrained model.** `fill` lets it write. Without examples you get chatter. With five examples in the text you get a perfect form, and the content is nearly always wrong.
3. **Invent messages.** `make` draws a day, a number and a place, and builds a sentence from them. Because the program knows what it drew, the right form is free.
4. **Hide what does not count.** `encode` puts −100 on every token of the message, so that the loss looks only at the form.
5. **Train** for 300 steps with 8 fresh messages each. Print the result for every field, not only the total.
6. **Read the wrong answers.** Each one shows a way of speaking that your `make` does not know. Add the *way of speaking*, never the message itself. Then train again.
7. **Open the sealed messages.** Once. This is the number that you tell others.

::: check After 100 steps, the loss has fallen from 3.4 to 0.05. Is the model finished?
Do not trust the loss here. Most tokens of the form are always the same: brackets, quotation marks, the names of the fields. The model learns these at once, and they make the mean small. In one of our runs, the loss was 0.05 while the place was still a coin flip: 10 of 20. Only counting right answers for each field shows this.
:::

## The mathematics

**How small is the adapter?** LoRA leaves a large table $W$ alone and learns two narrow ones beside it:

$$
W + \frac{\alpha}{r}\, B A \qquad\qquad \text{new numbers} = r \cdot (n_{\text{in}} + n_{\text{out}})
$$

::: symbols
$W$ | W | a table of the model, with $n_{\text{out}}$ rows and $n_{\text{in}}$ columns. It stays frozen
$A, B$ | A and B | the two new tables. $A$ has $r$ rows, $B$ has $r$ columns
$r$ | r | the width of the detour, here 8
$\alpha$ | alpha | how strongly the detour counts, here 16
:::

The largest table in each block has 768 inputs and 3,072 outputs, which is 2,359,296 numbers. The detour needs $8 \cdot (768 + 3072) = 30{,}720$. With four tables in each of the six blocks, 589,824 numbers are trained, 0.7% of the model.

**What does the loss count?** Only the tokens $F$ of the form:

$$
L = -\frac{1}{|F|} \sum_{i \in F} \ln p(\text{token}_i \mid \text{everything before it})
$$

::: symbols
$F$ | F | the places of the tokens that belong to the form
$\|F\|$ | the size of F | how many they are, about 18 for each message
$p$ | p | the probability that the model gives to the right token
:::

## Starter code

Reading the data, writing with the model and the adapter are finished.

```starter
import csv
import io
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bookings.csv"
REAL = {"look": [], "sealed": []}  # 40 real messages, never used for training
for r in csv.DictReader(io.TextIOWrapper(urlopen(URL), encoding="utf-8")):
    form = {"day": r["day"], "people": int(r["people"]), "place": r["place"]}
    REAL[r["part"]].append((r["message"], form))
NAME = "distilbert/distilgpt2"
tok = AutoTokenizer.from_pretrained(NAME)
tok.pad_token = tok.eos_token
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def page(message):
    return f"Message: {message}\nJSON:"

def fill(model, messages, before=""):
    """Lets the model write the form for each message."""
    model.eval()
    tok.padding_side = "left"
    x = tok([before + page(m) for m in messages], return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=26, do_sample=False, pad_token_id=tok.eos_token_id)
    texts = tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return [t.split("\n")[0].strip() for t in texts]

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
NUMBERS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
           "fifteen sixteen seventeen eighteen nineteen twenty").split()

def grade(answers, forms):
    """{"valid": how many answers are JSON objects, "day": ..., "people": ..., "place": how many
    are right in this field, "all": how many are right in everything}"""
    # your code
    return {}

def rules(message):
    """No learning at all: the first day, the first number, and a list of words."""
    # your code
    return {"day": "Monday", "people": 2, "place": "inside"}

def make(rng):
    """One invented message and its form, such as
    ("Six people, not Monday but Friday, on the terrace.",
     {"day": "Friday", "people": 6, "place": "outside"})"""
    # your code: use rng.choice, so that the same seed gives the same messages
    return "", {}

def encode(pairs):
    """x (the result of tok) and labels. In labels, everything that is not part of the form is -100."""
    # your code: a text is page(message) + " " + json.dumps(form) + tok.eos_token
    return None, None

def train(model, make, steps=300, rate=2e-3, seed=0):
    """AdamW on batches of 8 fresh messages. The rate falls slowly to nearly nothing."""
    # your code

def exam(model, part, before=""):
    messages, forms = zip(*REAL[part])
    return grade(fill(model, messages, before), forms)

torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(NAME).to(DEVICE)
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, fan_in_fan_out=True,
                                         target_modules=["c_attn", "c_proj", "c_fc"]))
train(model, make)
```

```tests
rng = random.Random(7)
made = [make(rng) for _ in range(400)]
assert len({text for text, _ in made}) >= 300, "your messages repeat themselves"
assert not {text for text, _ in made} & {m for part in REAL.values() for m, _ in part}, \
    "never train on the messages with which you test"
for text, form in made:
    assert list(form) == ["day", "people", "place"], "the same fields in the same order"
    assert form["day"].lower() in text.lower(), f"where is the day? {text} {form}"
    assert type(form["people"]) is int and 1 <= form["people"] <= 20, form
    assert form["place"] in ("inside", "outside"), form
assert {form["day"] for _, form in made} == set(DAYS), "all seven days"
assert 120 < sum(form["place"] == "inside" for _, form in made) < 280, "as many inside as outside"
assert len({form["people"] for _, form in made}) >= 15, "small and large groups"

example = [("Two people, Friday, inside", {"day": "Friday", "people": 2, "place": "inside"}),
           ("We are 14 and we would like to sit outside on Monday, please.",
            {"day": "Monday", "people": 14, "place": "outside"})]
x, labels = encode(example)
for one, (message, form) in zip(labels, example):
    counted = tok.decode(one[one != -100])
    assert counted.strip() == json.dumps(form) + tok.eos_token, f"only the form counts, not {counted!r}"

wanted = [{"day": "Friday", "people": 2, "place": "inside"}] * 4
answers = ['{"day": "Friday", "people": 2, "place": "inside"}',
           '{"day": "Friday", "people": 3, "place": "inside"}', "Friday, 2 people", "[1, 2]"]
assert grade(answers, wanted) == {"valid": 2, "day": 2, "people": 1, "place": 2, "all": 1}, \
    grade(answers, wanted)

trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert 0 < trained < 2_000_000, "train the adapter, not the whole model"
result = exam(model, "look")
print("your model:", result)
assert result["valid"] == 20 and result["all"] >= 14, "look at the wrong answers, then add phrases"
print("All tests passed")
```

## Hints

::: hint How do I invent messages that sound different?
Write three functions or lists: ways to say a number (“we are 7”, “a group of seven”, “my wife and I”), a place (“on the terrace”, “not inside”) and a day (“on Friday evening”, “not Monday but Friday”). Choose one of each, shuffle the three parts, and put a small beginning in front.
:::
::: hint How do I find out which tokens belong to the message?
Count the tokens of `page(message)` alone. In the row of labels, the first ones up to that number become −100. The padding at the end becomes −100, too: it is where `attention_mask` is 0.
:::
::: hint My model writes a form, but the place is always the same.
Train longer, or look at your word lists. Contradictory phrases such as “not outside please, it is too cold” are hard: in our second attempt they made the place *worse* after 300 steps, because the model needed more time for them.
:::
::: hint How should the rate change?
Start at 0.002 and let it fall in a straight line to 5% of that. `torch.optim.lr_scheduler.LinearLR(optimizer, 1, 0.05, steps)` does it. Call its `step()` after each step of the optimizer.
:::
::: solution One solution, once you have tried
```python One solution
import csv
import io
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/bookings.csv"
REAL = {"look": [], "sealed": []}  # 40 real messages, never used for training
for r in csv.DictReader(io.TextIOWrapper(urlopen(URL), encoding="utf-8")):
    form = {"day": r["day"], "people": int(r["people"]), "place": r["place"]}
    REAL[r["part"]].append((r["message"], form))
NAME = "distilbert/distilgpt2"
tok = AutoTokenizer.from_pretrained(NAME)
tok.pad_token = tok.eos_token
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def page(message):
    return f"Message: {message}\nJSON:"

def fill(model, messages, before=""):
    """Lets the model write the form for each message."""
    model.eval()
    tok.padding_side = "left"
    x = tok([before + page(m) for m in messages], return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=26, do_sample=False, pad_token_id=tok.eos_token_id)
    texts = tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return [t.split("\n")[0].strip() for t in texts]

def grade(answers, forms):
    """How many answers are valid JSON, right in each field, and right in everything?"""
    got = []
    for answer in answers:
        try:
            form = json.loads(answer)
        except ValueError:
            form = None
        got.append(form if isinstance(form, dict) else None)
    result = {"valid": sum(g is not None for g in got)}
    for key in forms[0]:
        result[key] = sum(g is not None and g.get(key) == f[key] for g, f in zip(got, forms))
    return result | {"all": sum(g == f for g, f in zip(got, forms))}

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
NUMBERS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
           "fifteen sixteen seventeen eighteen nineteen twenty").split()
INSIDE = ["inside", "indoors", "in the hall", "not outside", "inside where it is warm",
          "at an indoor table", "in the dining room", "in the dining hall", "by the window inside"]
OUTSIDE = ["outside", "outdoors", "in the garden", "on the terrace", "not inside",
           "in the open air", "under the trees", "in the sun", "in the courtyard", "on the grass"]
SPECIAL = {1: ["just me", "just for me", "I come alone", "only one person"],
           2: ["my wife and I", "my friend and I", "the two of us", "a couple"],
           3: ["my parents and I", "me and two friends"], 12: ["a dozen people"]}

def rules(message):
    """No learning at all: the first day, the first number, and a list of words."""
    text = message.lower()
    number = re.search(rf"\b(\d+|{'|'.join(NUMBERS)})\b", text)
    outside = r"outside|outdoor|garden|terrace|trees|sun\b|open|courtyard|lawn|air"
    days = [d for d in DAYS if d.lower() in text]
    return {"day": min(days, key=lambda d: text.find(d.lower()), default=None),
            "people": 2 if not number else int(number[1]) if number[1].isdigit()
            else NUMBERS.index(number[1]) + 1,
            "place": "outside" if re.search(outside, text) else "inside"}

def say_people(n, rng):
    if n in SPECIAL and rng.random() < 0.5:
        return rng.choice(SPECIAL[n])
    if n > 3 and rng.random() < 0.15:
        few = rng.randint(2, 3)
        return f"{NUMBERS[n - few - 1]} adults and {NUMBERS[few - 1]} children"
    number = rng.choice([str(n), NUMBERS[n - 1]])
    return rng.choice(["{} people", "{} persons", "{} guests", "we are {}", "{} of us",
                       "a group of {}", "a family of {}", "{}", "a table for {}",
                       "{} friends"]).format(number)

def make(rng):
    """One invented message and the form that belongs to it."""
    day, other = rng.sample(DAYS, 2)
    n = rng.randint(1, 20) if rng.random() < 0.6 else rng.randint(1, 6)
    place = rng.choice(["inside", "outside"])
    when = rng.choice(["{0}", "on {0}", "on {0} evening", "this {0}", "for {0}", "{0} lunch",
                       "not {1} but {0}", "{0}, not {1}", "we planned {1}, but {0} is better"
                       ]).format(day, other)
    parts = [say_people(n, rng), rng.choice(INSIDE if place == "inside" else OUTSIDE), when]
    rng.shuffle(parts)
    start = rng.choice(["", "", "Hello, ", "Hi! ", "Please book: ", "We would like to come, ",
                        "I need a table, ", "Is there something free, "])
    text = start + rng.choice([", ", ", ", " "]).join(parts)
    text += rng.choice([".", "", "!", " please.", ", thank you."])
    text = text.lower() if rng.random() < 0.1 else text[0].upper() + text[1:]
    return text, {"day": day, "people": n, "place": place}

def encode(pairs):
    """Input and labels. Only the form counts for the loss, neither the message nor the padding."""
    tok.padding_side = "right"
    x = tok([page(m) + " " + json.dumps(f) + tok.eos_token for m, f in pairs],
            return_tensors="pt", padding=True)
    labels = x.input_ids.masked_fill(x.attention_mask == 0, -100)
    for row, (message, _) in zip(labels, pairs):
        row[:len(tok(page(message)).input_ids)] = -100
    return x.to(DEVICE), labels.to(DEVICE)

def train(model, make, steps=300, rate=2e-3, every=100, seed=0):
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=rate)
    slower = torch.optim.lr_scheduler.LinearLR(optimizer, 1, 0.05, steps)
    for step in range(1, steps + 1):
        model.train()
        x, labels = encode([make(rng) for _ in range(8)])
        loss = model(**x, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        slower.step()
        if step % every == 0:
            row(f"{step} steps, loss {loss.item():.3f}", exam(model, "look"))

def exam(model, part, before=""):
    messages, forms = zip(*REAL[part])
    return grade(fill(model, messages, before), forms)

def row(name, result):
    print(f"{name:25}" + "".join(f"{v:>7}" for v in result.values()))

torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(NAME).to(DEVICE)
print("of 20 messages             valid    day people  place    all")
for part in REAL:
    messages, forms = zip(*REAL[part])
    row(f"rules, “{part}”", grade([json.dumps(rules(m)) for m in messages], forms))
row("no examples", exam(model, "look"))
rng = random.Random(1)
five = "".join(f"{page(m)} {json.dumps(f)}\n\n" for m, f in (make(rng) for _ in range(5)))
row("five examples in the text", exam(model, "look", five))

model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, fan_in_fan_out=True,
                                         target_modules=["c_attn", "c_proj", "c_fc"]))
train(model, make)
row("the sealed messages", exam(model, "sealed"))

for part in REAL:
    print(f"\nWrong in “{part}”")
    messages, forms = zip(*REAL[part])
    for message, answer, form in zip(messages, fill(model, messages), forms):
        if answer != json.dumps(form):
            print(f"   {message}\n   {answer}")

small, large = (sum(p.numel() for p in model.parameters() if p.requires_grad),
                sum(p.numel() for p in model.parameters()))
model.save_pretrained("bookings-adapter")
size = Path("bookings-adapter/adapter_model.safetensors").stat().st_size
print(f"\n{small:,} of {large:,} numbers were trained. The file has {size / 1e6:.1f} MB")

def go_on(text):
    x = tok(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=14, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(y[0], skip_special_tokens=True)

for text in ["The most beautiful city in Europe is", "Message: What is the capital of France?\nJSON:"]:
    print("\nwith the adapter:", repr(go_on(text)))
    with model.disable_adapter():
        print("without it:      ", repr(go_on(text)))
```

```output
of 20 messages             valid    day people  place    all
rules, “look”                 20     19     18     19     16
rules, “sealed”               20     19     17     20     16
no examples                    0      0      0      0      0
five examples in the text     20      4      3     10      2
100 steps, loss 0.043         20     20     18     20     18
200 steps, loss 0.012         20     20     20     19     19
300 steps, loss 0.020         20     20     20     20     20
the sealed messages           20     20     19     20     19

Wrong in “look”

Wrong in “sealed”
   Eighteen students, Wednesday, on the lawn.
   {"day": "Wednesday", "people": 8, "place": "outside"}

589,824 of 82,502,400 numbers were trained. The file has 2.4 MB

with the adapter: 'The most beautiful city in Europe is located in the heart of the city, with its surrounding countryside.\n'
without it:       'The most beautiful city in Europe is the city of St. Petersburg. It is the heart of the city'

with the adapter: 'Message: What is the capital of France?\nJSON: {"day": "Monday", "people": 1, "place":'
without it:       'Message: What is the capital of France?\nJSON: The capital of France is the capital of France.\nJSON: The'
```
:::

**The form matters as much as the training.** In our first version, the last field was `"inside": true` or `false`. After 100 steps the model got it right in 10 of 20 messages, like a coin. Then we changed only the form, to `"place": "inside"` or `"outside"`. After 100 steps it was 19 of 20. A small model copies a word more easily than it turns a word into true or false. If you may choose the form, choose one that is close to the text.

**Is the model still itself?** The adapter is a separate file. Switch it off, and the old model is back, number for number. With the adapter, it fills in a booking even when somebody asks for the capital of France. It has learned one task, and now it sees this task everywhere.

**Your numbers will differ a little.** With other random numbers we got 18 to 20 of 20. The mistakes were usually numbers in words: “Eighteen students” became 8.

## Common mistakes

- **Copying a test message into `make`.** Your result gets better, and it means nothing any more.
- **Forgetting the simple rules.** Many projects with a large model lose against ten lines that nobody wrote.
- **Believing that a valid form is a right form.** After five examples, 20 of 20 answers are perfect JSON, and only two of them are right.
- **Trying ten settings on the sealed messages.** Then they are not sealed. If you need more tries, write new messages, or ask a friend to write some. A friend is better, because nobody knows all their own habits.

## Take it further

- Ask three people to write ten bookings each. How many does your model get right? This is the real test.
- Combine both: use the rules, and ask the model only when the message contains “not”, “but” or two numbers.
- Which field needs how much data? Train with only 200 messages, used again and again, and compare.
- On a free notebook with a graphics card, try a larger open model. How many steps does it need?
- Read [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu and others, 2021), and the [documentation of PEFT](https://huggingface.co/docs/peft), the library that you used.
