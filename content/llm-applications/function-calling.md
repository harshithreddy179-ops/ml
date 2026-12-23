## What are we learning?

How a model that can only write text looks up the weather, does sums without mistakes and books a table.

After this lesson you can:

- explain who really runs a tool, and why it is never the model,
- teach a small model to use a calculator, and measure what it gains,
- describe a tool so that a model uses it correctly,
- write the loop around the model, with checks, error messages and a limit.

## Why does it matter?

A language model is bad at sums, has no clock, no diary and no access to your files. A program has all of that, but does not understand what you want. Connect the two, and you get an assistant that can do something. This connection is called [[function-calling|function calling]] or *tool use*, and every [agent](#/learn/agents) is built on it.

## The idea in plain words

The model does not run anything. It writes a request, and **your program** runs it. In detail:

1. The program puts a list of tools into the prompt: name, purpose, which values they need.
2. The model writes either an answer or a call, for example `{"tool": "book", "arguments": {"day": "Friday", "people": 2}}`.
3. The program sees that this is a call. It stops the model, checks the values, and runs the function.
4. The result is added to the text, and the model goes on writing.

Steps 2 to 4 repeat until the model answers the person. That is all. For the model, the result of a tool is just more text to read.

::: analogy The surgeon and the assistant
A surgeon says “scalpel”. The surgeon does not walk to the cupboard. Somebody else decides whether the word is a valid request, fetches the tool, and says “there are none left” if that is the case. The model gives orders. Your program is the assistant that carries them out, and may also refuse.
:::

## See it happen

In this laboratory **you** are the model, and a real program answers you.

@lab tools

1. Solve the first task. What exactly does the program check before it runs your call?
2. Make a mistake on purpose: a wrong name, a text instead of a number. Read the error message. Does it help you to repair the call?
3. Answer too early, without having used a tool. What makes this answer so dangerous?

## The mathematics

A call can fail. If the program returns a helpful error, the model may try again. Suppose each attempt succeeds with the chance $p$, and the program allows $k$ attempts:

$$
P(\text{success}) = 1 - (1 - p)^k
$$

::: symbols
$p$ | p | the chance that one attempt is right
$k$ | k | how many attempts the program allows
$(1 - p)^k$ | | the chance that all $k$ attempts fail
:::

With $p = 0.8$, one attempt succeeds in 80% of the cases, two in 96%, three in 99.2%. More than three rarely pay. The formula also assumes that every attempt is a new chance. In reality, a model that did not understand the error makes the same mistake again. Therefore every loop needs a limit.

::: check Why is “Error 17” a bad error message for a tool?
The model can only repair what it can read. “people must be a number from 1 to 20, but you sent ‘two’” leads to a correct second attempt. “Error 17” leads to the same mistake.
:::

## A worked example

A person writes: “A table for two on Friday, please.” The text grows line by line:

| Who | Text |
|---|---|
| Program | Tools: free_tables(day), book(day, people) … |
| Person | A table for two on Friday, please. |
| Model | free_tables(day = Friday) |
| Program | 0 |
| Model | Friday is full. Would Saturday be possible? |

Look at the last line. Without the tool, the model would have written “Your table is booked!”, just as fluently. Notice also what it did *not* do: it did not simply book Saturday. Nobody asked for that.

## Build it from scratch

Our story writer has a million numbers and has read children’s books. We give it the same course twice. Once it learns to answer sums directly. Once it learns to write a call such as `plus 69 88`. Then our program calculates, and the model reads the result.

```python Sums in the head, or with a calculator
import io
import random
import zipfile
from urllib.request import urlopen

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
box.extractall("storyteller")
tok = AutoTokenizer.from_pretrained("storyteller")
end = tok.convert_tokens_to_ids("¶")
tools = {"plus": lambda a, b: a + b,
         "minus": lambda a, b: a - b,
         "times": lambda a, b: a * b}

def run(call):
    try:
        name, a, b = call.split()
        return str(tools[name](int(a), int(b)))
    except (ValueError, KeyError):
        return "error"

def sum_of(rng):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    name = rng.choice(list(tools))
    return (b, a, name) if name == "minus" and b > a else (a, b, name)

def example(rng, tool):
    a, b, name = sum_of(rng)
    ask, right = f"¶ask: what is {a} {name} {b}?", tools[name](a, b)
    if not tool:
        return [(ask + "¶answer:", False), (f" {right}¶", True)]
    return [(ask + "¶call:", False), (f" {name} {a} {b}¶", True),
            (f"result: {right}¶answer:", False), (f" {right}¶", True)]

def batch(rng, tool, size=32):
    rows, labels = [], []
    for _ in range(size):
        ids, marked = [], []
        for text, learn in example(rng, tool):
            piece = tok(text)["input_ids"]
            ids += piece
            marked += piece if learn else [-100] * len(piece)
        rows.append(torch.tensor(ids))
        labels.append(torch.tensor(marked))
    pad = torch.nn.utils.rnn.pad_sequence
    return (pad(rows, batch_first=True, padding_value=tok.pad_token_id),
            pad(labels, batch_first=True, padding_value=-100))

def write(model, texts):
    x = tok(texts, return_tensors="pt", padding=True)
    out = model.generate(**x, max_new_tokens=16, do_sample=False,
                         eos_token_id=end, pad_token_id=tok.pad_token_id)
    new = out[:, x["input_ids"].shape[1]:]
    return [tok.decode(row).split("¶")[0].strip() for row in new]

def solve(model, asks, tool):
    if not tool:
        return write(model, [q + "¶answer:" for q in asks])
    calls = write(model, [q + "¶call:" for q in asks])
    texts = [f"{q}¶call: {c}¶result: {run(c)}¶answer:"
             for q, c in zip(asks, calls)]
    return write(model, texts)

exam = [sum_of(random.Random(i)) for i in range(150)]
asks = [f"¶ask: what is {a} {name} {b}?" for a, b, name in exam]
right = [str(tools[name](a, b)) for a, b, name in exam]
print(f"{'150 sums':12}", *[f"{name:>6}" for name in tools])
for tool in (False, True):
    model = AutoModelForCausalLM.from_pretrained("storyteller")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = random.Random(1000)
    torch.manual_seed(0)
    for _ in range(300):
        ids, labels = batch(rng, tool)
        model(ids, labels=labels).loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
    model.eval()
    said = solve(model, asks, tool)
    share = [[s == r for s, r, (_, _, n) in zip(said, right, exam) if n == name]
             for name in tools]
    print(f"{'calculator' if tool else 'in the head':12}",
          *[f"{sum(s) / len(s):6.0%}" for s in share])
    print("   ", asks[0][6:], said[0], "| right:", right[0])
```

```output
150 sums       plus  minus  times
in the head     10%     0%     0%
    what is 59 plus 63? 121 | right: 122
calculator     100%   100%   100%
    what is 59 plus 63? 122 | right: 122
```

::: lines
def run(call): … return "error" | Our program checks the call and runs it. Whatever is not a known tool with two whole numbers gives an error, not a crash
(f" {name} {a} {b}¶", True), | The model is marked on the call …
(f"result: {right}¶answer:", False), (f" {right}¶", True)] | … but not on the result, because our program writes it. Then it learns to pass it on
calls = write(model, [q + "¶call:" for q in asks]) | First round: the model writes until the end sign. Then it is stopped
texts = [f"{q}¶call: {c}¶result: {run(c)}¶answer:" | Our program calculates and adds the result to the text
:::

The same model, the same number of steps. In the head it only guesses, and often it comes close, which is the worst kind of wrong. With the calculator, all 150 sums are right. The model did not get better at arithmetic. It learned **how to ask**, and that is much easier.

## The same thing with a library

For real programs there is an open standard for tools, the [[mcp|Model Context Protocol]] (MCP). A *server* offers tools, a *client* inside the assistant finds and calls them. Whoever writes a server once can use it with every assistant that speaks MCP. Here, both run in one program, with the official Python library.

```python A tool server and its client
import asyncio
import threading
from typing import Annotated, Literal

from mcp import Client
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

server = MCPServer("restaurant", log_level="CRITICAL")
Day = Literal["Friday", "Saturday", "Sunday"]
Guests = Annotated[int, Field(ge=1, le=20)]
free = {"Friday": 0, "Saturday": 3, "Sunday": 8}

@server.tool()
def free_tables(day: Day) -> int:
    """How many tables are still free on this day?"""
    return free[day]

@server.tool()
def book(day: Day, people: Guests) -> str:
    """Books one table. Ask the guest to confirm before you call this."""
    if free[day] == 0:
        raise ToolError(f"{day} is full, try another day")
    free[day] -= 1
    return f"booked for {people} on {day}"

async def talk():
    async with Client(server) as client:
        for tool in (await client.list_tools()).tools:
            print(f"{tool.name}: {tool.description}")
            for name, rule in tool.input_schema["properties"].items():
                print("   ", name, rule)
        for name, values in [("free_tables", {"day": "Friday"}),
                             ("book", {"day": "Friday", "people": 2}),
                             ("book", {"day": "Saturday", "people": 2}),
                             ("book", {"day": "Saturday", "people": 200})]:
            result = await client.call_tool(name, values)
            print("\ncall:", name, *values.values())
            for line in result.content[0].text.splitlines()[:3]:
                print("   ", line.split(" [")[0])

worker = threading.Thread(target=asyncio.run, args=[talk()])
worker.start()
worker.join()
```

```output
free_tables: How many tables are still free on this day?
    day {'enum': ['Friday', 'Saturday', 'Sunday'], 'type': 'string'}
book: Books one table. Ask the guest to confirm before you call this.
    day {'enum': ['Friday', 'Saturday', 'Sunday'], 'type': 'string'}
    people {'maximum': 20, 'minimum': 1, 'type': 'integer'}

call: free_tables Friday
    0

call: book Friday 2
    Error executing tool book: Friday is full, try another day

call: book Saturday 2
    booked for 2 on Saturday

call: book Saturday 200
    Error executing tool book: 1 validation error for bookArguments
    people
      Input should be less than or equal to 20
```

::: lines
@server.tool() | Turns a normal function into a tool. The library reads the types and the text under the first line and makes the description from it
"""Books one table. Ask the guest to confirm before you call this.""" | This sentence is written for the model. It is the only manual it gets
raise ToolError( | An error that says what to do next. Other errors are hidden from the model, because they could betray secrets
await client.list_tools() | This is what goes into the prompt
result = await client.call_tool(name, values) | A call, as an assistant would send it. Wrong values are refused before the function runs
worker = threading.Thread(target=asyncio.run, args=[talk()]) | Runs the conversation in a thread of its own, so that this also works inside a notebook
:::

Services with large models offer the same thing in their own form. You send a list of tools as [JSON schema](#/learn/prompting) and get back either a text or a call. The loop around it always looks like this:

```text The loop of every assistant with tools
repeat at most 10 times:
    reply = model(text so far, list of tools)
    if reply is an answer: show it and stop
    check the call: known tool? valid values? allowed?
    run it, or write down what was wrong
    add call and result to the text
```

## Common mistakes

::: mistake Believing the sentence “Done!”
The model writes “I have sent the mail” because such sentences are likely at this point. Whether the mail was sent is known only by your program. Show people what really happened, from the log of the calls, not from the words of the model.
:::

- **Vague descriptions.** “data(x)” is a riddle. Say what the tool does, when to use it, when *not* to use it, and what the values mean.
- **Too many tools.** Every description costs tokens in every request, and similar tools are mixed up. Offer the few that fit the task.
- **No limit.** Without a maximum number of rounds, a confused model calls the same tool all night, and you pay for it.
- **Dangerous tools without a question.** Reading may happen at once. Paying, deleting and sending should [wait for a person](#/learn/llm-security).

## Try it yourself

```exercise
{"id":"retry","level":1,"q":"A model writes a correct call in 70% of the attempts. Your program allows 3 attempts. How likely is success? Give a decimal number.","answer":0.973,"tolerance":0.001,"slips":[{"value":0.343,"say":"That is the chance that all three are right. One is enough."},{"value":0.027,"say":"That is the chance that all three fail. Subtract it from 1."}],"hints":["All three fail with the chance $0.3^3$."],"solution":["$1 - 0.3^3 = 1 - 0.027 = 0.973$"]}
```

```exercise
{"id":"descriptions","level":2,"q":"Your assistant has 40 tools, and each description has 150 tokens. It handles 1,000 requests a day, and 1,000 tokens cost 0.2 rupees. How many rupees a day do you save by sending only the 5 tools that fit?","answer":1050,"tolerance":1,"slips":[{"value":1200,"say":"That is the price of all 40 descriptions. You still send 5 of them."},{"value":150,"say":"That is what the 5 remaining ones cost."}],"hints":["You save 35 descriptions in every request.","$35 \\times 150 \\times 1{,}000 = 5.25$ million tokens"],"solution":["$5{,}250{,}000 / 1{,}000 \\times 0.2 = 1{,}050$ rupees a day."]}
```

```exercise
{"id":"limit","level":3,"q":"Each attempt succeeds with 80%. How many attempts must the program allow so that at least 99.9% of the calls succeed in the end?","answer":5,"tolerance":0.1,"slips":[{"value":4,"say":"$1 - 0.2^4 = 0.9984$. That is not quite enough."},{"value":4.29,"say":"There are no parts of an attempt. Round up."}],"hints":["Solve $0.2^k \\le 0.001$.","$k \\ge \\ln 0.001 / \\ln 0.2$"],"solution":["$6.908 / 1.609 = 4.29$, so $5$ attempts. Check: $1 - 0.2^5 = 0.99968$."]}
```

**A larger challenge.** Teach the story writer to decide for itself: sums go to the calculator, but “first word: the little fir tree” is answered directly. Mix both kinds of examples, and let the model write `call:` or `answer:` on its own. How often does it choose the right way?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Who runs the function when a model “uses a tool”?","options":[
  {"t":"The model, inside its network","why":"A network can only calculate the chances of tokens."},
  {"t":"The company that trained the model","why":"Some services offer tools of their own. But for your tools, your program is responsible."},
  {"t":"Your program, after it has read and checked the call","ok":true,"why":"So you also decide what is allowed. This is the most important door for security."}]},
 {"id":"q2","q":"A model often calls the wrong one of two similar tools. What do you try first?","options":[
  {"t":"Better descriptions that say when to use which one","ok":true,"why":"The description is all it knows about the tool. Or join both into one."},
  {"t":"A higher temperature","why":"That makes the choice more random."},
  {"t":"More attempts","why":"A wrong but valid call gives no error. So there is no second attempt."}]},
 {"id":"q3","q":"In our experiment, what did the model with the calculator learn?","options":[
  {"t":"To multiply","why":"Ask it without the calculator, and it still cannot."},
  {"t":"To turn a question into a call, and a result into an answer","ok":true,"why":"Copying numbers into the right form is easy for a small network. Calculating is not."},
  {"t":"All possible sums by heart","why":"There are 24,300 of them, and it has seen 9,600 at most."}]}
]
```

## Summary

- The model writes a request. The program checks it, runs it, and adds the result to the text.
- Tools make up for what models are bad at: sums, fresh facts, actions.
- Good descriptions and helpful error messages decide how well it works.
- Every loop needs a limit, and every dangerous tool needs a person.

## Further reading

- Schick and others, [Toolformer](https://arxiv.org/abs/2302.04761) (2023): a model that teaches itself to use tools
- Yao and others, [ReAct](https://arxiv.org/abs/2210.03629) (2022): thinking and acting in turns
- [Model Context Protocol](https://modelcontextprotocol.io), the open standard with all details
