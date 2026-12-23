## What are we learning?

How a model works on a task with many steps, and why it so often gets lost on the way.

After this lesson you can:

- write the loop that turns a language model into an agent,
- calculate why small mistakes ruin long tasks,
- keep an agent on track with notes, checks and limits,
- decide when a fixed procedure is better than an agent.

## Why does it matter?

“Book me a trip.” “Find the bug and repair it.” Such tasks need many steps, and nobody knows them in advance. An [[agent]] is a model that decides itself what to do next, does it with [tools](#/learn/function-calling), looks at the result, and goes on until it is finished. The abilities of agents are growing fast. In November 2026, the research group METR estimated that the best public agents succeed at half of those checkable tasks that would keep a skilled person busy for about 27 hours. It called its own estimates quite speculative.

## The idea in plain words

An agent is a loop:

1. Look at the goal and at everything that has happened so far.
2. Decide: a tool, or the final answer?
3. Run the tool and read the result.
4. Back to 1.

The loop is simple. What is difficult is that **mistakes multiply**. If one step is right 95 times out of 100, twenty steps in a row are all right only 36 times out of 100. Three things help:

- **Notes.** The longer the text grows, the more the model overlooks. A good program does not show it everything, but a short, current summary: the goal, what is done, what is left.
- **Checks.** A test that notices a mistake at once is worth more than a cleverer model. That is why agents for programming became good first: a program can be run.
- **Limits.** A maximum number of steps, a budget, and a person for everything that [cannot be undone](#/learn/llm-security).

::: analogy A hike in the fog
You walk 20 kilometres, and at each crossing you choose the right path with 95%. Without looking at the map again, you will hardly arrive. But if you check your position at every crossing, a wrong turn costs you five minutes, not the whole day. The checking is the trick, not better eyes.
:::

## See it happen

@lab steps

1. Before you look, guess: how often do twenty steps at 95% all succeed?
2. Let a check notice half of the mistakes. What does this do to 20 steps, and what does it cost?
3. Find a setting where a task of 30 steps ends well 8 times out of 10, although one step is right only 95 times out of 100.

## The mathematics

Each step is right with the chance $p$. A check notices a mistake with the chance $c$, and then the step is repeated. In the end, the step is right with

$$
q = \frac{p}{1 - (1 - p)\,c}
$$

and a task with $n$ steps succeeds with

$$
P(\text{success}) = q^{\,n}
$$

::: symbols
$p$ | p | the chance that one attempt at a step is right
$c$ | c | the share of mistakes that the check notices
$q$ | q | the chance that a step is right *after* checking
$n$ | n | the number of steps
:::

::: check With $c = 1$, the formula gives $q = 1$. What does that mean?
If every mistake is noticed, and you may try again as often as you like, every task succeeds in the end. It only takes longer. That is why a good test is so valuable.
:::

## A worked example

A task has 20 steps with $p = 0.95$.

| Check | $q$ | 20 steps |
|---|---|---|
| none | 0.95 | 36% |
| notices half | $0.95 / (1 - 0.05 \times 0.5) = 0.974$ | 59% |
| notices 9 of 10 | $0.95 / (1 - 0.05 \times 0.9) = 0.995$ | 90% |

And what if the model itself were better, with $p = 0.97$, but without a check? $0.97^{20} = 54$%. A simple check that finds half of the mistakes helps more.

## Build it from scratch

Our story writer becomes a tiny agent. It gets a chain of sums such as `69 plus 88 minus 12`. It must decide itself, line after line: call the calculator with `do plus 69 88`, or finish with `done 145`. We train it twice with the same effort. Once it always sees the whole history. Once our program shows it only a short note of what is left.

```python An agent, with a long history or with short notes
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
pad = torch.nn.utils.rnn.pad_sequence
tools = {"plus": lambda a, b: a + b, "minus": lambda a, b: a - b}

def task(rng, n):
    total = rng.randint(10, 99)
    words = [str(total)]
    for _ in range(n):
        b = rng.randint(2, 99)
        name = "plus" if b > total else rng.choice(list(tools))
        total = tools[name](total, b)
        words += [name, str(b)]
    return words, str(total)

def do(text, words, notes):
    """Runs the next step. Returns what the model sees afterwards."""
    a, name, b = words[:3]
    result = str(tools[name](int(a), int(b)))
    words = [result] + words[3:]
    if notes:
        return f"¶{' '.join(words)}¶", words
    return f"{text}do {name} {a} {b}¶{result}¶", words

def example(rng, notes):
    steps = rng.randint(1, 5 if notes else 3)
    words, _ = task(rng, steps)
    text = f"¶{' '.join(words)}¶"
    for _ in range(rng.randint(0, steps)):
        text, words = do(text, words, notes)
    if len(words) == 1:
        return text, f"done {words[0]}¶"
    return text, f"do {words[1]} {words[0]} {words[2]}¶"

def train(notes):
    torch.manual_seed(0)
    rng = random.Random(1000)
    model = AutoModelForCausalLM.from_pretrained("storyteller")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    slower = torch.optim.lr_scheduler.LinearLR(optimizer, 1, 0.05, 300)
    for _ in range(300):
        rows, marks = [], []
        for _ in range(32):
            seen, line = [tok(t)["input_ids"] for t in example(rng, notes)]
            rows.append(torch.tensor(seen + line))
            marks.append(torch.tensor([-100] * len(seen) + line))
        ids = pad(rows, batch_first=True, padding_value=tok.pad_token_id)
        labels = pad(marks, batch_first=True, padding_value=-100)
        model(ids, labels=labels).loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        slower.step()
        optimizer.zero_grad()
    return model.eval()

def write(model, texts):
    x = tok(texts, return_tensors="pt", padding=True)
    out = model.generate(**x, max_new_tokens=16, do_sample=False,
                         eos_token_id=end, pad_token_id=tok.pad_token_id)
    new = out[:, x["input_ids"].shape[1]:]
    return [tok.decode(row).split("¶")[0] for row in new]

def work(model, tasks, notes, limit=12):
    jobs = [{"text": f"¶{' '.join(words)}¶", "words": words, "log": [],
             "answer": None} for words in tasks]
    for _ in range(limit):
        live = [job for job in jobs if job["answer"] is None]
        lines = write(model, [job["text"] for job in live]) if live else []
        for job, line in zip(live, lines):
            job["log"].append(line)
            match line.split():
                case ["done", answer]:
                    job["answer"] = answer
                case ["do", name, a, b] if (
                        name in tools and a.isdigit() and b.isdigit()
                        and (not notes or [a, name, b] == job["words"][:3])):
                    rest = [a, name, b] + job["words"][3:]
                    job["text"], job["words"] = do(job["text"], rest, notes)
                case _:
                    job["answer"] = "I give up"
    return jobs

exams = {n: [task(random.Random(i), n) for i in range(50)]
         for n in range(1, 6)}
print("steps        ", *[f"{n:>4}" for n in exams])
for name, notes in (("whole history", False), ("short notes", True)):
    model, row = train(notes), []
    for exam in exams.values():
        jobs = work(model, [words for words, _ in exam], notes)
        row.append(sum(job["answer"] == right
                       for job, (_, right) in zip(jobs, exam)) / len(exam))
    print(f"{name:13}", *[f"{v:4.0%}" for v in row])
    words, right = exams[3][0]
    log = work(model, [words], notes)[0]["log"]
    print("  ", " ".join(words), "\n     ", " | ".join(log),
          "\n      right:", right)
```

```output
steps            1    2    3    4    5
whole history 100%  14%   0%   2%   0%
   59 plus 99 plus 55 minus 35 
      do plus 59 99 | do plus 158 97 | do minus 255 57 | done 198 
      right: 178
short notes   100% 100%  98%  98% 100%
   59 plus 99 plus 55 minus 35 
      do plus 59 99 | do plus 158 55 | do minus 213 35 | done 178 
      right: 178
```

::: lines
return f"¶{' '.join(words)}¶", words | With notes: after `69 plus 88 minus 12` and one step, the model only sees `157 minus 12`
return f"{text}do {name} {a} {b}¶{result}¶", words | Without notes: everything that ever happened stays in the text
case ["done", answer]: | The agent itself decides that it is finished
and (not notes or [a, name, b] == job["words"][:3])): | The check: does the call fit the beginning of the note? If not, it is not run
job["answer"] = "I give up" | An honest “I give up” is better than a wrong result that nobody notices
for _ in range(limit): | The most important line of every agent: after 12 rounds it is over
:::

The model is the same, the training is the same, the tasks are the same. With the whole history in its text, the agent loses the thread after a single step. With short notes, it solves nearly every task, also the long ones. The reason: with good notes, *every* step is as easy as the first one. Experts call this *context engineering*: the art of showing a model exactly what it needs now.

## The same thing with a library

There are many libraries for agents, and they change every few months. Look at their documentation when you need one. The names differ, but you will always find the five parts that you have just built: the loop, the tools, the notes, the checks, the limits. (Larger models are not trained for this by you. You give them the tools and the rules in the prompt.)

Before you use one, ask whether you need an agent at all. Often a **fixed procedure** is enough, in which a model does only single steps:

| Pattern | Example |
|---|---|
| Chain | write an outline, check it, write the text |
| Switch | sort a request first, then use the prompt that fits |
| Side by side | three models judge the same text, the majority counts |
| Write and judge | one writes, another criticizes, repeat until it is good |
| Agent | nobody knows the steps beforehand |

The further down, the more flexible, but also the more expensive and the harder to test. Start at the top.

## Common mistakes

::: mistake Letting an agent run without a goal that can be checked
“Improve my website” never ends, or it ends at a random point. “All links work, and the page loads in less than two seconds” can be measured, by you and by the agent. If you cannot say how you would check the result, the task is not ready for an agent.
:::

- **Trusting “I am done”.** The sentence is just text. Run the test yourself.
- **No budget.** An agent that turns in circles can cost more in one night than you planned for a month.
- **Ten agents instead of one.** They have to tell each other everything, and much is lost on the way. First make one work well.
- **Too many rights.** Give it a copy to work on, not the original.

## Try it yourself

```exercise
{"id":"chain","level":1,"q":"Each step is right with 90%. How likely is it that 10 steps in a row are all right? Give a decimal number.","answer":0.349,"tolerance":0.003,"slips":[{"value":0.9,"say":"That is the chance for a single step."},{"value":0,"say":"Mistakes do not add up to $10 \\times 10\\% = 100\\%$. Multiply the chances of success."}],"hints":["$0.9^{10}$"],"solution":["$0.9^{10} = 0.349$. Only every third task succeeds."]}
```

```exercise
{"id":"with-check","level":2,"q":"The same steps with 90%. A check now notices 8 of 10 mistakes, and the step is repeated. How likely do all 10 steps succeed? Give a decimal number.","answer":0.803,"tolerance":0.006,"slips":[{"value":0.349,"say":"That is without the check."},{"value":0.978,"say":"That is $q$, the chance for one step. Take it to the power of 10."}],"hints":["$q = 0.9 / (1 - 0.1 \\times 0.8) = 0.9783$"],"solution":["$0.9783^{10} = 0.803$, about $0.80$. The check more than doubles the success."]}
```

```exercise
{"id":"how-sure","level":3,"q":"A task has 50 steps and should succeed in 90% of the cases. How likely must every single step be right in the end, in percent? Two decimal places.","answer":99.79,"tolerance":0.011,"slips":[{"value":99.9,"say":"Close, but with 99.9% per step the task succeeds in 95% of the cases. A little less is enough."},{"value":98.2,"say":"With 98.2% per step, only $0.982^{50} = 40\\%$ of the tasks succeed."},{"value":90,"say":"With 90% per step, nearly no task succeeds."}],"hints":["Solve $q^{50} = 0.9$.","$q = 0.9^{1/50}$"],"solution":["$q = e^{\\ln(0.9) / 50} = e^{-0.002107} = 0.99789$, so $99.79$%. Long tasks need steps that hardly ever fail, or good checks."]}
```

**A larger challenge.** Add a third tool to the agent, for example “times”, and tasks in which multiplication comes first. Now the note must be read more cleverly. How does the success change? What would a check look like that does not know the answer?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What makes a program an agent?","options":[
  {"t":"It uses a very large model","why":"Our agent has a million numbers. Size is not the point."},
  {"t":"The model itself decides on the next step, in a loop, until it is finished","ok":true,"why":"In a fixed procedure, the programmer has decided on the steps."},
  {"t":"It answers without a mistake","why":"Agents make many mistakes. That is why checks matter so much."}]},
 {"id":"q2","q":"An agent fails at long tasks. Each single step looks fine. What do you try first?","options":[
  {"t":"Show it a short, current summary instead of the whole history, and check every step","ok":true,"why":"In our experiment, notes made the difference between hardly any task and nearly every task."},
  {"t":"Remove the limit, so that it has more time","why":"More rounds do not repair a wrong turn. They only make it more expensive."},
  {"t":"Add five more agents","why":"More agents, more chances for misunderstandings."}]},
 {"id":"q3","q":"You want to translate 500 product texts and check the length of each. What do you build?","options":[
  {"t":"An agent with a browser","why":"Nothing has to be decided on the way."},
  {"t":"A team of agents that discuss each text","why":"Expensive and slow for a task whose steps are known."},
  {"t":"A loop over the 500 texts with one request and one check for each","ok":true,"why":"The steps are known. A fixed procedure is cheaper, faster and easier to test."}]}
]
```

## Summary

- An agent is a loop: look, decide, act, read the result, until done or out of budget.
- Mistakes multiply. $0.95^{20}$ is only 36%.
- Short notes, checks for every step, and limits help more than a cleverer model.
- If the steps are known beforehand, write a fixed procedure.

## Further reading

- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024): the patterns from the table, with examples
- Yao and others, [ReAct](https://arxiv.org/abs/2210.03629) (2022): thinking and acting in turns
- METR, [Time horizons](https://metr.org/time-horizons/): how long the tasks are that agents can finish
