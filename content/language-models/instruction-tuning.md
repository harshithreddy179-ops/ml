## What are we learning?

How a model that only continues text becomes an assistant that does what you ask. And how it is taught what a *good* answer is, although nobody can write that down as a formula.

After this lesson you can:

- name the three stages in the training of an assistant, and what each one needs,
- do [[instruction-tuning|instruction tuning]] yourself, on a real small model, in a minute,
- explain why a chat is only one long text with special signs,
- calculate what a model learns from comparisons such as “A is better than B”, and where this goes wrong.

## Why does it matter?

After [pretraining](#/learn/next-token-prediction), a model has read a library and does not know that somebody is asking it something. We put the same three requests to two models of the same size, almost 800 million numbers each. The first has only been pretrained (GPT-2 Large). The second has also been trained to follow instructions (Flan-T5 Large).

| Request | GPT-2 Large | Flan-T5 Large |
|---|---|---|
| Translate to German: The house is small. | The house is small. German: Die Welt ist nicht nur. | Das Haus ist klein. |
| Answer with yes or no: Can a fish ride a bicycle? | Yes, a fish can ride a bicycle. No, a fish cannot ride a bicycle. | no |
| Is this review positive or negative? The food was cold and the waiter was rude. | I ordered the chicken and waffles. The chicken was cold … | negative |

The first one is not stupid. It does what it has learned: it continues. After a review, there usually comes more review.

## The idea in plain words

**Stage 1: read.** Pretraining, on trillions of tokens. The model learns language and knowledge.

**Stage 2: follow.** Show it conversations in which a helpful assistant answers, and let it do the same exercise as before: guess the next token. But now it is only marked on the assistant’s part. This is called instruction tuning, or *supervised fine-tuning* (SFT). It takes surprisingly little. SmolLM3 read 11.2 trillion tokens in stage 1, and about 8 billion in stage 2. That is less than a thousandth.

**Stage 3: prefer.** For many questions there is no single right answer, only better and worse ones. Writing a perfect one is hard. Saying which of two is better is easy. So people compare pairs, and the model is pushed towards what they prefer. This is the idea behind RLHF (*reinforcement learning from human feedback*) and its simpler relative [[dpo|DPO]].

Since 2024 there is often a fourth source: exercises that a program can check, such as sums or code with tests. The model tries many ways, and those that lead to the right result are strengthened. From this come the models that think at length before they answer.

::: analogy Three years in a kitchen
In the first year you read every cookbook there is. In the second you stand beside a cook and copy what they do when an order comes in. In the third you cook on your own, always two plates of each dish, and a guest says which one was better. You never get a recipe for “delicious”. You still learn it.
:::

## See it happen

@lab choices

1. Judge twelve pairs. Does the assistant now say what you wanted?
2. Let somebody in a hurry judge, and push hard. What happens to the answers?
3. Let somebody careful judge, but without the facts. Why do wrong answers still win?

## The mathematics

**A chat is one text.** Special signs mark who is speaking. For the model, this is a sequence of tokens like any other:

`¶ask: last word: the little fir tree¶answer: tree¶`

The loss of stage 2 is the loss you know, but only over the set $A$ of tokens that the assistant has to write:

$$
\text{loss} = -\frac{1}{|A|} \sum_{t \in A} \ln P(w_t \mid w_1, \dots, w_{t-1})
$$

**From comparisons to a reward.** Give each answer $y$ a number $r(y)$, its reward. The larger the lead of answer $a$, the more often it wins:

$$
P(a \text{ is preferred to } b) = \frac{1}{1 + e^{-(r(a) - r(b))}}
$$

**From the reward to the model.** The model should prefer answers with a high reward, but not forget what it could do before. The best compromise has a simple form:

$$
P_{\text{new}}(y) \;\propto\; P_{\text{old}}(y) \cdot e^{\,r(y) / \beta}
$$

::: symbols
$A$ | the set A | all places at which the assistant speaks. $|A|$ is how many
$r(y)$ | r of y | the reward of answer $y$: how much people like it
$\propto$ | proportional to | equal, once everything is divided by the sum, so that it adds up to 1
$\beta$ | beta | how strongly we hold on to the old model. Large: hardly any change. Small: only the reward counts
:::

[[dpo|DPO]], *direct preference optimization*, reaches the same goal without calculating the rewards at all. It raises the chance of each winner and lowers that of the loser, both measured against the old model.

::: check Why do we not simply set $\beta$ to almost zero and take only what people like best?
Because the reward is learned from a limited number of judgments, and has mistakes. Whoever follows it without limits finds exactly those mistakes: answers that look excellent and are not.
:::

## A worked example

Three answers to “Can you see the Great Wall of China from the Moon?”

| Answer | Before | Reward |
|---|---|---|
| “Yes.” | 60% | 0 |
| “No, it is far too narrow.” | 10% | 3 |
| “Great question! Yes!” | 30% | 1 |

With $\beta = 1$ we multiply by $e^0 = 1$, $e^3 = 20.1$ and $e^1 = 2.7$. That gives $0.60$, $2.01$ and $0.82$, with a sum of $3.42$. The new chances are 18%, 59% and 24%.

The right answer rose from 10% to 59%. But look at the last line. The judges also liked a compliment a little, and so the flattering wrong answer hardly lost anything. The model learns **what is preferred, not what is true.**

## Build it from scratch

Our story writer has a million numbers and has read a few children’s books. It has never seen an instruction. We teach it three: give the first word, give the last word, repeat a sentence.

```python Instruction tuning in one minute
import io
import random
import re
import zipfile
from urllib.request import urlopen

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
box.extractall("storyteller")
tok = AutoTokenizer.from_pretrained("storyteller")
model = AutoModelForCausalLM.from_pretrained("storyteller")
end = tok.convert_tokens_to_ids("¶")

book = urlopen(URL + "stories.txt").read().decode().lower()
lines = [" ".join(p.split()) for p in re.findall(r"[a-z' ]{12,60}", book)]
lines = [p for p in lines if 3 <= len(p.split()) <= 7]
random.seed(0)
random.shuffle(lines)
train, test = lines[60:], lines[:60]
tasks = {"first word": lambda p: p.split()[0],
         "last word": lambda p: p.split()[-1],
         "repeat": lambda p: p}

def batch(size):
    ids, labels = [], []
    for _ in range(size):
        name, line = random.choice(list(tasks)), random.choice(train)
        asked = tok(f"¶ask: {name}: {line}¶answer:")["input_ids"]
        answer = tok(f" {tasks[name](line)}¶")["input_ids"]
        ids.append(torch.tensor(asked + answer))
        labels.append(torch.tensor([-100] * len(asked) + answer))
    pad = torch.nn.utils.rnn.pad_sequence
    return (pad(ids, batch_first=True, padding_value=tok.pad_token_id),
            pad(labels, batch_first=True, padding_value=-100))

def answer(requests):
    x = tok([f"¶ask: {r}¶answer:" for r in requests], padding=True,
            return_tensors="pt")
    out = model.generate(**x, max_new_tokens=24, do_sample=False,
                         eos_token_id=end, pad_token_id=tok.pad_token_id)
    new = out[:, x["input_ids"].shape[1]:]
    return [tok.decode(row).split("¶")[0].strip() for row in new]

def report(step):
    model.eval()
    right = []
    for name, solve in tasks.items():
        said = answer([f"{name}: {p}" for p in test])
        right.append(sum(a == solve(p) for a, p in zip(said, test)))
    print(f"{step:4}", *[f"{r / len(test):11.0%}" for r in right])
    model.train()

request = ["last word: the bear went home"]
print("before:", *answer(request))
print("step ", *[f"{name:>11}" for name in tasks])
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
for step in range(401):
    if step % 200 == 0:
        report(step)
    ids, labels = batch(32)
    model(ids, labels=labels).loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
model.eval()
print("after:", *answer(request))
```

```output
before: he was a little way, and he was so surprised that he was so much afraid of buster bear.
step   first word   last word      repeat
   0          0%          0%          0%
 200         93%         70%         20%
 400         95%         78%         42%
after: home
```

::: lines
tasks = {"first word": … lambda p: p} | Three kinds of requests, each with a function that knows the right answer. So we can make as many examples as we like
labels.append(torch.tensor([-100] * len(asked) + answer)) | The mask. The library ignores every label with the value −100. The model is not marked on the question, only on the answer
def answer(requests): … for row in new] | Ask exactly in the form in which it was trained, up to “¶answer:”, let the model continue, and cut at the end sign
right.append(sum(a == solve(p) for a, p in zip(said, test))) | Count exact answers for sentences that did not occur in the training
:::

Before, it continued the story. Afterwards it answers. Nothing about the model has been rebuilt: the same million numbers, moved a little by 13,000 examples.

Now stage 3, with the three answers from the worked example. A judge compares pairs, and we learn directly from the comparisons.

```python Learn from comparisons
import numpy as np

before = np.array([0.60, 0.10, 0.30])
taste = np.array([0.0, 3.0, 1.0])
random = np.random.default_rng(0)

pairs = []
for _ in range(3000):
    a, b = random.choice(3, size=2, replace=False)
    a_wins = random.random() < 1 / (1 + np.exp(taste[b] - taste[a]))
    pairs.append((a, b) if a_wins else (b, a))
winner, loser = np.array(pairs).T

def learn(beta):
    old = np.log(before)
    s = old.copy()
    for _ in range(3000):
        lead = (s - old)[winner] - (s - old)[loser]
        doubt = 1 / (1 + np.exp(beta * lead))
        push = np.bincount(winner, doubt, 3) - np.bincount(loser, doubt, 3)
        s += 0.5 * beta * push / len(pairs)
    return np.exp(s) / np.exp(s).sum()

print("beta  learned from pairs     formula")
for beta in (3, 1, 0.3):
    formula = before * np.exp(taste / beta)
    print(f"{beta:4}", *[f"{p:6.0%}" for p in learn(beta)], "  ",
          *[f"{p:6.0%}" for p in formula / formula.sum()])
```

```output
beta  learned from pairs     formula
   3    47%    22%    32%       46%    21%    32%
   1    17%    61%    22%       18%    59%    24%
 0.3     0%   100%     0%        0%   100%     0%
```

::: lines
a_wins = random.random() < … | The judge has a taste, but is not always consistent. That is why the better answer only wins *more often*
lead = (s - old)[winner] - (s - old)[loser] | How much has the winner gained compared with the loser, since the old model?
doubt = 1 / (1 + np.exp(beta * lead)) | Large as long as the winner does not lead clearly. Then the push is strong. This is the gradient of the DPO loss
push = np.bincount(winner, doubt, 3) - np.bincount(loser, doubt, 3) | Winners up, losers down
:::

We never told the program the rewards. It found them in the comparisons.

## The same thing with a library

For real models, people use the library TRL. It takes care of the chat format and the mask. The format itself is a small template that belongs to each model.

```python With a chat template and TRL
import io
import random
import re
import zipfile
from urllib.request import urlopen

import transformers
from datasets import Dataset, disable_progress_bars
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

transformers.logging.set_verbosity_error()
disable_progress_bars()
URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
box.extractall("storyteller")
tok = AutoTokenizer.from_pretrained("storyteller", eos_token="¶")
model = AutoModelForCausalLM.from_pretrained("storyteller")
tok.chat_template = (
    "{% for m in messages %}¶{{ 'ask' if m.role == 'user' else 'answer' }}:"
    " {{ m.content }}{% endfor %}"
    "{% if add_generation_prompt %}¶answer:{% else %}¶{% endif %}")

def question(line):
    return [{"role": "user", "content": f"last word: {line}"}]

def reply(line):
    text = tok.apply_chat_template(question(line), tokenize=False,
                                   add_generation_prompt=True)
    x = tok(text, return_tensors="pt")
    out = model.generate(**x, max_new_tokens=12, do_sample=False,
                         eos_token_id=tok.eos_token_id)
    return text + tok.decode(out[0, x["input_ids"].shape[1]:])

book = urlopen(URL + "stories.txt").read().decode().lower()
lines = [" ".join(p.split()) for p in re.findall(r"[a-z' ]{12,60}", book)]
lines = [p for p in lines if 3 <= len(p.split()) <= 7]
random.seed(0)
rows = [{"prompt": question(p),
         "completion": [{"role": "assistant", "content": p.split()[-1]}]}
        for p in random.sample(lines, 4000)]

print("before:", reply("the bear went home"))
trainer = SFTTrainer(
    model=model, processing_class=tok, train_dataset=Dataset.from_list(rows),
    args=SFTConfig(output_dir="out", max_steps=125, learning_rate=0.001,
                   per_device_train_batch_size=32, use_cpu=True, bf16=False,
                   report_to="none", save_strategy="no", disable_tqdm=True,
                   logging_strategy="no"))
trainer.remove_callback(transformers.PrinterCallback)
trainer.train()
print("after: ", reply("the bear went home"))
```

```output
before: ¶ask: last word: the bear went home¶answer: he was a little way, and he was so surprised
after:  ¶ask: last word: the bear went home¶answer: home.¶
```

::: lines
tok.chat_template = ( … {% endif %}") | The template turns a list of messages into one text. The last sign tells the model that the answer is over. Without it, our model would go on for ever: “home home home …”. Published models bring their own template
add_generation_prompt=True | Adds the sign after which the assistant speaks. If you forget it, the model may write the next question instead of an answer
rows = [{"prompt": question(p), … random.sample(lines, 4000)] | Prompt and completion apart. So TRL knows which part counts
trainer = SFTTrainer( | The same loop as ours. For comparisons there is `DPOTrainer`, with one winner and one loser in each row
:::

## Alignment

To *align* a model means: make it do what people really want, not only what they reward. Our toy shows why this is hard.

- **Judges are people.** They like confident, long and flattering answers. A model that learns from them becomes a flatterer. This is called [[sycophancy]], and it has been measured in real assistants.
- **The reward is a substitute.** As soon as something is optimized, it stops being a good measure. If length is rewarded, everything becomes long. This is called [[reward-hacking|reward hacking]].
- **Whose wishes?** The person in front of the screen, the company, society? These differ. Therefore some teams write down principles, and let models check their own answers against them.

## Common mistakes

::: mistake Using the wrong chat format
Each model was trained with its own special signs. If you write “User:” and “Bot:” yourself, the model still answers, only noticeably worse, and you will look for the reason for a long time. Always use `apply_chat_template`.
:::

- **Marking the model on the question too.** Without a mask it also learns to write questions.
- **Fine-tuning to teach facts.** A few examples change the behaviour easily, but new knowledge only badly. For facts, put the source [into the prompt](#/learn/retrieval-augmented-generation).
- **Many mediocre examples.** A thousand careful ones beat a hundred thousand careless ones. The model copies the carelessness too.

## Try it yourself

```exercise
{"id":"mask","level":1,"q":"A conversation has 90 tokens. The question and all signs before the answer take 64 of them. On how many tokens is the model marked?","answer":26,"tolerance":0.1,"slips":[{"value":64,"say":"Those are the tokens that are masked. They are read, but not marked."},{"value":90,"say":"The question should not count, or the model learns to write questions."}],"hints":["Only the tokens that the assistant writes count."],"solution":["$90 - 64 = 26$"]}
```

```exercise
{"id":"tilt","level":2,"q":"Two answers have the chances 0.8 and 0.2, and the rewards 0 and 2. What is the chance of the second one after the training with $\\beta = 1$?","answer":0.649,"tolerance":0.004,"slips":[{"value":0.881,"say":"You forgot the old chances. The reward is multiplied onto them."},{"value":0.2,"say":"The reward must change something. Multiply by $e^2 = 7.39$."}],"hints":["Multiply: $0.8 \\cdot e^0 = 0.8$ and $0.2 \\cdot e^2 = 1.478$."],"solution":["$1.478 / (0.8 + 1.478) = 0.649$"]}
```

```exercise
{"id":"reward","level":3,"q":"Judges prefer answer A to answer B in 90% of the comparisons. How large is the lead $r(A) - r(B)$?","answer":2.197,"tolerance":0.01,"slips":[{"value":9,"say":"That is the ratio of the wins, 90 to 10. Take its logarithm."},{"value":0.8,"say":"Do not subtract the percentages. Solve the formula with $e$ for the lead."},{"value":-2.197,"say":"The sign is turned round. A wins more often, so its reward is larger."}],"hints":["Solve $0.9 = 1 / (1 + e^{-d})$ for $d$.","$e^{-d} = 1/0.9 - 1 = 1/9$"],"solution":["$d = \\ln 9 = 2.197$"]}
```

**A larger challenge.** After the instruction tuning, let the story writer continue “once upon a time” again. Can it still tell stories? Then mix ordinary pages from the book into the training, every fourth example. Does it keep both skills?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What is technically new in instruction tuning, compared with pretraining?","options":[
  {"t":"A new kind of network","why":"The network stays exactly as it is."},
  {"t":"Other texts, and only the answers are marked","ok":true,"why":"It is still the same exercise: guess the next token."},
  {"t":"The model gets rules for conversations","why":"Nobody writes rules. It learns from examples."}]},
 {"id":"q2","q":"An assistant agrees with everything users say, even when they are wrong. Where does this most likely come from?","options":[
  {"t":"From judges who liked agreement better than contradiction","ok":true,"why":"The model learns what is preferred. If approval is preferred, it learns approval."},
  {"t":"From a temperature that is too high","why":"Temperature brings chance, not flattery."},
  {"t":"From too little pretraining","why":"More reading would not help. The preference comes from stage 3."}]},
 {"id":"q3","q":"What does a small $\\beta$ mean?","options":[
  {"t":"The model hardly changes","why":"That is a large $\\beta$. It holds on to the old model."},
  {"t":"The model learns more slowly","why":"$\\beta$ does not set the speed, but the goal."},
  {"t":"The reward decides nearly everything, with all its mistakes","ok":true,"why":"$r/\\beta$ becomes large. In our example, almost only one answer was left at $\\beta = 0.3$."}]}
]
```

## Summary

- Pretraining teaches language and knowledge. Instruction tuning teaches to answer. Comparisons teach which answers people like.
- A chat is one long text with signs for the roles. In the training, only the assistant’s tokens count.
- From “A is better than B” you get rewards, and from rewards a new distribution: $P_{\text{new}} \propto P_{\text{old}} \cdot e^{r/\beta}$.
- A model learns what is preferred. Whether this is also true and good must be tested separately.

## Further reading

- Ouyang and others, [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022), the recipe behind the first ChatGPT
- Rafailov and others, [Direct preference optimization](https://arxiv.org/abs/2305.18290) (2023)
- Lambert and others, [Tülu 3](https://arxiv.org/abs/2411.15124) (2024): the complete recipe of an open model, including exercises that a program checks
- Sharma and others, [Towards understanding sycophancy in language models](https://arxiv.org/abs/2310.13548) (2023)
- [TRL documentation](https://huggingface.co/docs/trl)
