## What are we learning?

How to ask a language model so that you can rely on the form of the answer, and how to find out whether one prompt is really better than another.

After this lesson you can:

- build a [[prompt]] from six parts, and say what each one is good for,
- measure prompts instead of arguing about them,
- force a model to write valid data, by forbidding every [[token]] that would break the form,
- explain why a perfect form can still have wrong content.

## Why does it matter?

As soon as a program works with the answer of a model, “mostly right” is not enough. A program that expects a date breaks when it receives “Sure! The date is next Tuesday.” Two skills solve this: ask clearly, and enforce the form.

## The idea in plain words

**Write as if for a new colleague.** Clever, willing, but in the building for the first time today. This colleague does not know what you forgot to say. A good prompt has up to six parts:

1. **The task**, as a clear sentence: what should come out?
2. **The purpose**: who will read it, and what for? From the reason the model can guess many small decisions.
3. **The material**, clearly separated from the instructions, for example between `<message>` and `</message>`.
4. **The form of the answer**: length, language, fields.
5. **Examples**: three to five, as different from each other as possible. They often say more than a page of rules.
6. **A way out**: “If the message does not say it, write *not stated*.” Without this sentence, the model fills the gap with an invention.

If the material is long, put it at the top and your question at the end. That is what the makers of large models recommend after their own tests.

**Then measure.** Nobody can see from a prompt whether it is good, not even an expert. You need 30 to 100 examples with known answers, and a program that counts.

**Enforce the form.** For each token, the model gives probabilities, and [then one is drawn](#/learn/sampling). Between these two steps you can put a filter: every token with which the text could no longer become a valid form gets the chance zero. The model then *cannot* break the form, however confused it is. This is called [[structured-output|structured output]].

::: analogy The paper form
Ask somebody for their date of birth in a letter, and you get “in the spring of ’89, just before my sister”. Give them a form with eight little boxes for digits, and you get a date. The form does not make people more honest. A wrong birthday fits into the boxes just as well.
:::

## See it happen

@lab force

1. Take the first message without examples and press **Next token**. At which token does the free writer leave the form?
2. Compare both results at the end. Which field is wrong although the form is valid?
3. Look at the table for 48 messages. What repairs more answers, the filter or one example?

## The mathematics

Let $A$ be the set of allowed tokens after the text written so far. The filter removes all others and divides by what is left:

$$
P_{\text{filter}}(w) = \begin{cases} \dfrac{P(w)}{\sum_{v \in A} P(v)} & \text{if } w \in A \\[2ex] 0 & \text{otherwise} \end{cases}
$$

::: symbols
$A$ | the set A | all tokens after which the text can still become a valid form
$w \in A$ | w in A | the token is one of the allowed ones
$\sum_{v \in A} P(v)$ | | how much chance the allowed tokens had together. If this is tiny, the model wanted something quite different
:::

**How sure is a measurement?** If a prompt is right in a share $p$ of $n$ examples, the true share lies, in 95 of 100 cases, within about

$$
p \pm 1.96 \sqrt{\frac{p\,(1-p)}{n}}
$$

With 30 right out of 40, that is $75\% \pm 13\%$. A second prompt with 32 out of 40 has proven nothing yet.

::: check The filter only allows valid forms. The model still writes “people: 1” for a group of twelve. How can that be?
The number 1 is a valid number. The filter knows the form, but it has not read the message.
:::

## A worked example

GPT-2 has to turn “Thursday, 12 guests, inside.” into `{"day": …, "people": …, "inside": …}`. After ` {` it gives these chances:

| Token | Chance | Allowed? |
|---|---|---|
| ` "` with a space before it | 59.5% | no, our form has no space there |
| a new line | 11.8% | no |
| `day` | 3.8% | no, the quotation mark is missing |
| `"` | 0.2% | yes |

Only the last one is allowed. After the filter it has $0.2 / 0.2 = 100\%$, and it is written, although the model hardly wanted it. This works, but it is a warning sign: a model that is forced to write what it finds strange easily loses its thread. So describe the form in the prompt as well, or show an example. Then the model and the filter want the same thing.

## Build it from scratch

**First we measure.** We have 40 invented messages to a shop, sorted by hand into four topics. Three prompts compete. The model is Flan-T5 Base, which follows instructions and still fits on a laptop. The first run downloads about 1 GB.

```python Three prompts, forty messages
import csv
import io
from urllib.request import urlopen

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
text = urlopen(URL + "support.csv").read().decode()
rows = list(csv.DictReader(io.StringIO(text)))
tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

prompts = {
    "only asks": "What is this message about? {m}",
    "names the topics":
        "Is this message about delivery, payment, return or product? {m}",
    "explains them": """Sort the message of a customer into one topic.
delivery: where a parcel is, when and to whom it comes
payment: money, cards, invoices
return: sending something back, broken or wrong goods, refunds
product: questions about what a product is or does

Message: {m}
Topic:""",
}
for name, prompt in prompts.items():
    x = tok([prompt.format(m=r["message"]) for r in rows],
            return_tensors="pt", padding=True)
    out = model.generate(**x, max_new_tokens=8, do_sample=False)
    said = [tok.decode(row, skip_special_tokens=True).lower() for row in out]
    right = sum(s == r["topic"] for s, r in zip(said, rows))
    strange = next((s for s in said if s not in {r["topic"] for r in rows}), "")
    print(f"{name:17} {right:2} of {len(rows)} right, strange answer: {strange}")
```

```output
only asks          0 of 40 right, strange answer: world
names the topics  30 of 40 right, strange answer: no
explains them     16 of 40 right, strange answer: message
```

::: lines
prompt.format(m=r["message"]) | Put each message into the prompt, 40 prompts for each variant
right = sum(s == r["topic"] for s, r in zip(said, rows)) | A machine counts. Our taste plays no role
strange = next( … "") | One answer that is none of the four topics. A program could not use it
:::

The result surprises nearly everybody. Naming the topics turns a useless model into a useful one. But the careful explanation, which looks best to us, makes this small model *worse*. For a large modern model the order may be the other way round. That is the point: **you cannot see it, you have to measure it, with your model.**

**Now the filter.** Our form has only 280 possible contents: 7 days, 1 to 20 people, inside or not. So we simply write all of them down. A token is allowed if one of the 280 texts continues with it.

```python Forbid everything that breaks the form
import json
from itertools import product

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
days = ["Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"]
forms = [" " + json.dumps({"day": d, "people": n, "inside": i})
         for d, n, i in product(days, range(1, 21), [True, False])]
number = {tok.decode([i]): i for i in range(len(tok))}

def allowed(written):
    rest = [f[len(written):] for f in forms if f.startswith(written)]
    starts = {r[:k] for r in rest for k in range(1, len(r) + 1)}
    return [number[s] for s in starts if s in number]

def fill(prompt, strict):
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    written = ""
    while len(written) < 55 and "}" not in written:
        with torch.no_grad():
            scores = model(ids).logits[0, -1]
        if strict:
            wanted = scores
            scores = torch.full_like(wanted, -torch.inf)
            fits = allowed(written)
            scores[fits] = wanted[fits]
        best = scores.argmax()
        written += tok.decode([best])
        ids = torch.cat([ids, best.view(1, 1)], dim=1)
    return written.replace("\n", " ")

task = "Turn each message into JSON.\n"
examples = """
Message: A table for four in the garden on Tuesday, please.
JSON: {"day": "Tuesday", "people": 4, "inside": false}

Message: We are nine and want to sit inside, on Saturday.
JSON: {"day": "Saturday", "people": 9, "inside": true}
"""
ask = "\nMessage: Thursday, 12 guests, inside.\nJSON:"
for shown in ("", examples):
    print("With two examples:" if shown else "Without examples:")
    for strict in (False, True):
        answer = fill(task + shown + ask, strict)
        print("  filter" if strict else "  free  ", answer)
```

```output
Without examples:
  free    {"message": "I'm a guest, but I'm not a guest. Please enter
  filter  {"day": "Thursday", "people": 1, "inside": false}
With two examples:
  free    {"day": "Thursday", "people": 12, "inside": true}
  filter  {"day": "Thursday", "people": 12, "inside": true}
```

::: lines
forms = [" " + json.dumps( … [True, False])] | All 280 valid texts. Each begins with a space, because tokens usually carry their space at the front
number = {tok.decode([i]): i for i in range(len(tok))} | The number of each token, looked up by its text
starts = {r[:k] for r in rest for k in range(1, len(r) + 1)} | Every possible beginning of what may still come. If such a beginning is a token, it is allowed
scores[fits] = wanted[fits] | Keep the scores of the allowed tokens. All others stay at minus infinity
:::

Read the four answers slowly. Without examples and without a filter: useless. With the filter: a perfect form, and a wrong number of people. With examples: right, even without a filter. The filter is a guarantee for the *form*. Examples and a better model take care of the *content*. For anything serious you want both.

## The same thing with a library

You will not write down all forms by hand. You describe them once as a class, and the library Pydantic makes a [[json-schema|JSON schema]] from it. Nearly every service and every server for open models accepts such a schema and builds the filter for you. Look for *structured outputs* in its manual.

And you check the answer again when it arrives, because rules such as “no more than 20 people” often go beyond the filter.

```python Describe the form once, check every answer
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

class Booking(BaseModel):
    day: Literal["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
    people: int = Field(ge=1, le=20, description="number of guests")
    inside: bool

schema = Booking.model_json_schema()
print("the schema says:", schema["properties"]["people"])

answers = ['{"day": "Thursday", "people": 12, "inside": true}',
           '{"day": "Thursday", "people": 500, "inside": true}',
           'Sure! {"day": "Thursday", "people": 12, "inside": true}']
for text in answers:
    try:
        booking = Booking.model_validate_json(text)
        print("ok:", booking.day, booking.people)
    except ValidationError as problem:
        first = problem.errors()[0]
        print("rejected:", *first["loc"], first["msg"][:42])
```

```output
the schema says: {'description': 'number of guests', 'maximum': 20, 'minimum': 1, 'title': 'People', 'type': 'integer'}
ok: Thursday 12
rejected: people Input should be less than or equal to 20
rejected: Invalid JSON: expected value at line 1 col
```

::: lines
class Booking(BaseModel): … inside: bool | The form as a class. It is documentation, schema and check in one
Booking.model_json_schema() | This goes to the model or the server together with the prompt
Booking.model_validate_json(text) | Text becomes an object, or an error that says exactly what is wrong
except ValidationError as problem: | A good program sends this message back to the model and lets it try once more, but not for ever
:::

**Thinking aloud.** For tasks with several steps, large models become clearly better if they may write down their steps before the answer. The reason is simple: each token gets only a fixed amount of calculation. Whoever may write more can calculate more. Modern models often do this by themselves. Small ones do not profit: we gave Flan-T5 Large 20 sums with two steps. It solved none directly, and one with “Let’s think step by step”.

If you want steps *and* a form, let the model think first and fill in the form afterwards. A field `"answer"` at the very beginning forces it to answer before it has thought.

## Common mistakes

::: mistake A space at the end of the prompt
While writing this lesson, we ended the prompt with “JSON: ” instead of “JSON:”. One invisible space, and the model wrote “!!! Message: We are nine …”. In its training, a space nearly always belonged to the next token, so a lonely one looks strange. If a model behaves oddly, first look at the exact text it receives.
:::

- **Changing the prompt after each single bad answer.** You repair one case and break three others, without noticing. Keep the test examples, and run all of them after every change.
- **Testing with the examples from the prompt.** The model has the solution in front of its eyes.
- **Only saying what it should not do.** “Do not write a long answer” is weaker than “Answer in one sentence.”
- **Taking valid for true.** After the filter, the most dangerous mistakes are those that look perfect.

## Try it yourself

```exercise
{"id":"filter","level":1,"q":"A model gives `{` 50%, `[` 30%, a quotation mark 15%, and all others 5% together. Only `{` and the quotation mark are allowed. What is the chance of `{` after the filter, in percent?","answer":76.9,"tolerance":0.2,"slips":[{"value":50,"say":"The two allowed tokens must share 100% now. Divide by their sum."},{"value":62.5,"say":"You divided by 80%, the sum of the first two. Which ones are allowed?"}],"hints":["The allowed tokens have $50 + 15 = 65$ percent together."],"solution":["$50 / 65 = 76.9\\%$"]}
```

```exercise
{"id":"broken","level":2,"q":"Without a filter, a model gets each of 6 fields into the right form with 99%, independently. Your program receives 1,000 answers. How many of them have at least one broken field, on average?","answer":58.5,"tolerance":0.6,"slips":[{"value":10,"say":"That is the number for one single field. Each answer has six."},{"value":60,"say":"Nearly. But some answers have two broken fields and must not be counted twice. Use $1 - 0.99^6$."}],"hints":["The chance that all six are fine: $0.99^6$","$0.99^6 = 0.9415$"],"solution":["$1 - 0.9415 = 0.0585$, so on average $58.5$ of 1,000 answers are broken. With a filter it is none."]}
```

```exercise
{"id":"enough","level":3,"q":"Your prompt is right in about 80% of the cases. How many test examples do you need so that the 95% range is no wider than $\\pm 4$ percentage points? Round up.","answer":385,"tolerance":1,"slips":[{"value":97,"say":"You used the whole width of 8 points on one side. The range goes 4 points up and 4 down."},{"value":100,"say":"With 100 examples the range is still $\\pm 7.8$ points."}],"hints":["Solve $1.96 \\sqrt{0.8 \\cdot 0.2 / n} = 0.04$ for $n$.","$n = 1.96^2 \\cdot 0.16 / 0.04^2$"],"solution":["$3.8416 \\cdot 0.16 / 0.0016 = 384.2$, so 385 examples."]}
```

**A larger challenge.** Write a fourth prompt for the forty messages and try to beat the best one. Before you start: put 20 of the messages aside and do not look at them. Improve with the first 20 and test only once with the rest. How much of your gain survives?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does a filter for structured output guarantee?","options":[
  {"t":"That the content is correct","why":"In our example, the group of twelve became one person, in perfect form."},
  {"t":"That the answer can be read by a program","ok":true,"why":"Every token that breaks the form is impossible. More is not promised."},
  {"t":"That the model has understood the task","why":"A model that understands nothing also fills in the form, with anything that fits."}]},
 {"id":"q2","q":"You have two prompts. One solves 30 of 40 test cases, the other 32. What do you do?","options":[
  {"t":"Take the second one, it is better","why":"With 40 cases, two more can easily be luck. The range is about 13 points in each direction."},
  {"t":"Take the shorter one, because short prompts are always better","why":"Sometimes, not always. Only measuring helps."},
  {"t":"Test both on more examples before deciding","ok":true,"why":"Or look at the cases in which they differ. These are the interesting ones."}]},
 {"id":"q3","q":"Why should a form have the field for the reasoning before the field for the answer?","options":[
  {"t":"The model writes from the front to the back. What it has written can still help it","ok":true,"why":"If the answer comes first, the reasoning can only defend it afterwards."},
  {"t":"Because JSON demands this order","why":"For JSON, the order of the fields does not matter. For the model it does."},
  {"t":"So that people can read it more easily","why":"A nice side effect, but the main reason is how the model writes."}]}
]
```

## Summary

- A prompt has a task, a purpose, separated material, a form, examples, and a way out.
- Which prompt is better is a question for a measurement, with enough examples and with your own model.
- A filter on the tokens guarantees the form. It guarantees nothing about the content.
- Check each answer when it arrives, and send back the error if something is wrong.

## Further reading

- [Prompting best practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview), a good guide from the makers of a large model
- Wei and others, [Chain-of-thought prompting](https://arxiv.org/abs/2201.11903) (2022): thinking aloud, and why it only helps large models
- Willard and Louf, [Efficient guided generation for large language models](https://arxiv.org/abs/2307.09702) (2023): the filter for endless kinds of forms
- [vLLM: structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs.html), how an open server does it
