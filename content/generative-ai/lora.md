## What are we learning?

How to teach a finished model something new without changing a single one of its numbers.

After this lesson you can:

- explain why it is expensive and risky to retrain all numbers,
- write a LoRA layer in ten lines of PyTorch,
- calculate how large an adapter is and how much memory it saves,
- use the library PEFT, and say what QLoRA adds.

## Why does it matter?

A model with 7 billion numbers needs 14 GB of memory just to be there. To [[fine-tuning|fine-tune]] it, you need for every number also its gradient and the two memories of the optimizer Adam. That makes at least 56 GB, far more than a normal graphics card has. With [[lora|LoRA]] and a trick called QLoRA, the same job fits into less than 6 GB. This is why students, small companies and hobbyists can adapt large open models today.

## The idea in plain words

Fine-tuning changes every number a little. In 2021, researchers noticed that this *change* is much simpler than the model itself. It can be written with very few numbers.

So they **freeze** the big table. Beside it they put a narrow detour of two thin tables. The first squeezes, say, 4,096 numbers down to 16. The second spreads the 16 out to 4,096 again. The result is added to the output of the big table. Only the detour learns.

This has three pleasant consequences:

- **Small.** The new knowledge fits into a file of a few megabytes, called an *adapter*.
- **Exchangeable.** One big model can serve a hundred customers with a hundred adapters.
- **Reversible.** Switch the detour off, and the old model is back, down to the last digit.

::: analogy Notes on a transparent sheet
An orchestra plays from printed music. Tonight’s conductor wants a few passages slower and softer. Nobody prints new books. They lay a transparent sheet with some notes over the page. Take it away, and the original is untouched. Tomorrow, somebody else brings another sheet.
:::

## See it happen

Our story writer knows only children’s books. Five adapters teach it five other voices, and you are at the mixing desk.

@lab voices

1. Raise Shakespeare to 100%. What happens to the sentence from his plays, and what happens to the children’s books?
2. Go on to 150%. Is more always better?
3. Raise two voices to 60% each. Do they disturb each other?

## The mathematics

A normal layer calculates $h = W x$. With a detour, it becomes

$$
h = W x + \frac{\alpha}{r} \, B \, (A \, x)
$$

::: symbols
$x$ | x | the numbers that enter the layer
$W$ | W | the big table. It is frozen
$A$ | A | the thin table that squeezes $x$ down to $r$ numbers. Starts with small random values
$B$ | B | the thin table that spreads them out again. Starts with zeros
$r$ | r, the rank | how wide the detour is, usually between 8 and 64
$\alpha$ | alpha | how loud the detour speaks
:::

How many numbers is that? A table from 4,096 to 4,096 has $4{,}096^2 = 16.8$ million. A detour with $r = 16$ has $2 \times 4{,}096 \times 16 = 131{,}072$. That is 0.8%.

::: check $B$ starts with zeros. Why not $A$ as well?
With $B = 0$ the detour adds nothing, so training starts exactly at the old model. But if both were zero, the gradient of each would be multiplied by the other one, which is zero. Nothing would ever learn.
:::

## A worked example

How much memory does the training of a model with 7 billion numbers need? We use 2 bytes for each number, each gradient, and each of the two memories of Adam. The adapter has 1% as many numbers as the model.

| | All numbers | LoRA | QLoRA |
|---|---|---|---|
| The model | 14 GB | 14 GB | 3.5 GB |
| Gradients | 14 GB | 0.14 GB | 0.14 GB |
| Adam | 28 GB | 0.28 GB | 0.28 GB |
| The adapter | | 0.14 GB | 0.14 GB |
| **Together** | **56 GB** | **14.6 GB** | **4.1 GB** |

The last column stores the frozen model with only 4 bits for each number. It does not have to be exact, because the detour learns to correct the small errors too. (The intermediate results of the network come on top in all three cases.)

## Build it from scratch

We teach three plays by Shakespeare to our story writer, once with all of its numbers and once with detours. For both, we measure the surprise on pages that it has not seen: of the plays and of its old tales.

```python A detour beside every table
import io
import zipfile
from urllib.request import urlopen

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
box.extractall("storyteller")
tok = AutoTokenizer.from_pretrained("storyteller")

def pages(name):
    text = urlopen(URL + name).read().decode()
    ids = torch.tensor(tok(text)["input_ids"])
    return ids[: len(ids) // 96 * 96].view(-1, 96)

plays, tales = pages("plays.txt"), pages("stories.txt")
test = torch.arange(len(plays)) % 20 == 7
exams = {"plays": plays[test][:64], "tales": tales[-64:]}
plays = plays[~test]

class Detour(torch.nn.Module):
    def __init__(self, layer, r=4):
        super().__init__()
        inside, outside = layer.weight.shape
        self.layer, self.volume = layer, 1.0
        self.A = torch.nn.Parameter(torch.randn(inside, r) / inside**0.5)
        self.B = torch.nn.Parameter(torch.zeros(r, outside))

    def forward(self, x):
        return self.layer(x) + self.volume * (x @ self.A @ self.B)

def add_detours(model):
    for p in model.parameters():
        p.requires_grad = False
    for block in model.transformer.h:
        block.attn.c_attn = Detour(block.attn.c_attn)
        block.attn.c_proj = Detour(block.attn.c_proj)
        block.mlp.c_fc = Detour(block.mlp.c_fc)
        block.mlp.c_proj = Detour(block.mlp.c_proj)

def learn(model, rate, steps=300):
    free = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(free, lr=rate)
    for _ in range(steps):
        batch = plays[torch.randint(len(plays), (16,))]
        model(batch, labels=batch).loss.backward()
        torch.nn.utils.clip_grad_norm_(free, 1.0)
        optimizer.step()
        optimizer.zero_grad()
    return sum(p.numel() for p in free)

def report(name, numbers, model):
    with torch.no_grad():
        loss = [model(x, labels=x).loss.item() for x in exams.values()]
    print(f"{name:13}{numbers:>10,}", *[f"{v:6.2f}" for v in loss])

def write(model, start):
    x = tok(start, return_tensors="pt")
    out = model.generate(**x, max_new_tokens=40, top_k=20, do_sample=True)
    return tok.decode(out[0]).replace("¶", "\n   ")

print(f"{'':13}{'numbers':>10}", *[f"{name:>6}" for name in exams])
model = AutoModelForCausalLM.from_pretrained("storyteller").eval()
report("before", 0, model)
torch.manual_seed(0)
report("all numbers", learn(model, rate=0.001), model)

model = AutoModelForCausalLM.from_pretrained("storyteller").eval()
add_detours(model)
torch.manual_seed(0)
report("detours", learn(model, rate=0.004), model)
print("\n  ", write(model, "enter the king."), "\n")
for volume in (0.5, 0.0):
    for part in model.modules():
        if isinstance(part, Detour):
            part.volume = volume
    report(f"volume {volume:.0%}", 0, model)
```

```output
                numbers  plays  tales
before                0   6.28   2.79
all numbers   1,002,240   4.03   5.12
detours          32,768   4.40   4.37

   enter the king.
   1. hee nose the musicius
   cie aside: and i am the euer
   lady. but you are not be in a man
   met with 

volume 50%            0   4.99   3.22
volume 0%             0   6.28   2.79
```

::: lines
inside, outside = layer.weight.shape | How many numbers go into the layer, and how many come out
return self.layer(x) + self.volume * (x @ self.A @ self.B) | The old layer plus the detour. The brackets matter: first squeeze, then spread. Multiplying $A$ and $B$ first would build the big table again
p.requires_grad = False | Freezes the model. Only what is added afterwards can learn
block.mlp.c_fc = Detour(block.mlp.c_fc) | Every table of the transformer gets a detour, not only those of the attention
report(f"volume {volume:.0%}", 0, model) | We do not train again. We only turn the detour down, and then off
:::

The detours have only 3% of the numbers, and still reach most of the improvement. They forget less of the old tales. At half volume, the model is fairly good at both. And at 0%, the old model is back, exactly. (Do not expect a real play. With a million numbers, it has learned the old spelling and the look of a script, not the sense.)

## The same thing with a library

PEFT (*parameter-efficient fine-tuning*) puts detours into nearly every published model.

```python With PEFT
import io
import os
import zipfile
from urllib.request import urlopen

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
box.extractall("storyteller")
tok = AutoTokenizer.from_pretrained("storyteller")
base = AutoModelForCausalLM.from_pretrained("storyteller")
ids = torch.tensor(tok(urlopen(URL + "plays.txt").read().decode())["input_ids"])
exam, ids = ids[-64 * 96 :].view(64, 96), ids[: -64 * 96]

config = LoraConfig(r=4, lora_alpha=4, fan_in_fan_out=True,
                    target_modules=["c_attn", "c_proj", "c_fc"])
model = get_peft_model(base, config)
model.print_trainable_parameters()

torch.manual_seed(0)
free = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(free, lr=0.004)
for step in range(100):
    starts = torch.randint(len(ids) - 96, (16,))
    batch = torch.stack([ids[s : s + 96] for s in starts])
    loss = model(input_ids=batch, labels=batch).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

model.eval()
def surprise(m):
    with torch.no_grad():
        return m(input_ids=exam, labels=exam).loss.item()

print(f"with the adapter {surprise(model):.2f}")
with model.disable_adapter():
    print(f"without          {surprise(model):.2f}")
model.save_pretrained("plays")
size = os.path.getsize("plays/adapter_model.safetensors")
print(f"the adapter has {size / 1024:.0f} KB")
merged = model.merge_and_unload()
print(f"merged           {surprise(merged):.2f}")
```

```output
trainable params: 32,768 || all params: 1,035,008 || trainable%: 3.1660
with the adapter 4.54
without          6.37
the adapter has 132 KB
merged           4.54
```

::: lines
target_modules=["c_attn", "c_proj", "c_fc"] | The names of the tables in this model. For most others, `"all-linear"` is a good choice
fan_in_fan_out=True | Only for GPT-2 and its relatives, which store their tables turned round
with model.disable_adapter(): | The volume knob of our own version, set to 0
merged = model.merge_and_unload() | Adds $BA$ to $W$ once and for all. The model is then as fast as before, but the adapter can no longer be taken out
:::

For **QLoRA** you load the big model with 4 bits for each number. The rest stays the same. This needs a suitable graphics card, so it was not run here:

```text QLoRA: only the loading is different (not run here)
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

small = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained("the/model-you-chose",
                                            quantization_config=small)
base = prepare_model_for_kbit_training(base)
model = get_peft_model(base, LoraConfig(r=16, lora_alpha=16,
                                        target_modules="all-linear"))
```

Does a detour learn as well as full training? A large comparison by Thinking Machines (2025) says: for the small and medium data sets that most people have, yes, if two details are right. Give the detours to all layers, not only to the attention, and use a learning rate about ten times higher.

## Common mistakes

::: mistake Teaching facts with an adapter
“Our prices change every week, so we fine-tune every week.” That is slow, and the model will still mix up old and new prices. An adapter teaches *how* to answer: a style, a format, a task. For facts, [look them up](#/learn/retrieval-augmented-generation) and put them into the prompt.
:::

- **An adapter on the wrong model.** It fits only the exact model it was trained with. On another one it is noise.
- **Testing only the new task.** Measure the old abilities too. In our test, the old tales became clearly more surprising.
- **Fine-tuning first.** Try a better [prompt](#/learn/prompting) with examples before. It costs minutes instead of days.
- **Too few examples, too many rounds.** Adapters memorize as well. Keep a test set.

## Try it yourself

```exercise
{"id":"adapter-size","level":1,"q":"A table takes in 1,000 numbers and gives out 4,000. How many numbers does a detour of rank 8 have?","answer":40000,"tolerance":0.5,"slips":[{"value":4000000,"say":"That is the big table itself."},{"value":32000000,"say":"The detour has two thin tables: 1,000 by 8 and 8 by 4,000."},{"value":8000,"say":"That is only the first thin table. Add the second one."}],"hints":["$A$ has $8 \\times 1{,}000$ numbers.","$B$ has $4{,}000 \\times 8$ numbers."],"solution":["$8{,}000 + 32{,}000 = 40{,}000$, that is 1% of the big table."]}
```

```exercise
{"id":"whole-model","level":2,"q":"A model has 32 blocks, each with four tables from 4,096 to 4,096. Every table gets a detour of rank 16. How many million numbers does the adapter have? One decimal place.","answer":16.8,"tolerance":0.1,"slips":[{"value":0.1,"say":"That is a single detour. There are 128 of them."},{"value":8.4,"say":"A detour has two thin tables. You counted one."},{"value":4.2,"say":"Each block has four tables."}],"hints":["One detour has $2 \\times 4{,}096 \\times 16 = 131{,}072$ numbers.","There are $32 \\times 4 = 128$ detours."],"solution":["$128 \\times 131{,}072 = 16{,}777{,}216$, so $16.8$ million. With 2 bytes each, that is a file of 34 MB."]}
```

```exercise
{"id":"largest-rank","level":3,"q":"An adapter for a table from 4,096 to 4,096 may have at most 1% as many numbers as the table. What is the largest possible rank (a whole number)?","answer":20,"tolerance":0.4,"slips":[{"value":40,"say":"You forgot that the detour has two thin tables."},{"value":41,"say":"Two thin tables, so half of that. And round down."},{"value":21,"say":"With 21 the adapter has 1.03%. Round down."}],"hints":["$2 \\times 4{,}096 \\times r \\le 0.01 \\times 4{,}096^2$","Divide both sides by $2 \\times 4{,}096$."],"solution":["$r \\le 0.01 \\times 4{,}096 / 2 = 20.48$, so $20$."]}
```

**A larger challenge.** Train an adapter with the rank 1, one with 4 and one with 16, on the plays. Draw the surprise against the number of steps for all three. In our own long recording for the laboratory, rank 16 was not better than rank 8. Can you see why when you also measure the surprise on the training pages?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What exactly does LoRA train?","options":[
  {"t":"The first layers of the model","why":"All layers of the model stay frozen."},
  {"t":"Two thin tables beside each big table","ok":true,"why":"Their product is the change. The big table itself is never touched."},
  {"t":"A smaller copy of the model","why":"That would be distillation, which comes in the next lesson."}]},
 {"id":"q2","q":"A company wants ten writing styles for ten customers, all with the same large model. What is the most sensible way?","options":[
  {"t":"One model in memory and ten adapters","ok":true,"why":"The adapters are tiny and can be exchanged for each request."},
  {"t":"Ten fine-tuned copies of the model","why":"That needs ten times the memory for nearly the same numbers."},
  {"t":"One adapter, trained on all ten styles together","why":"It would learn a mixture, and nobody could choose."}]},
 {"id":"q3","q":"What does the Q in QLoRA change?","options":[
  {"t":"The detours are made of whole numbers","why":"The detours keep their exact numbers. They have to learn in tiny steps."},
  {"t":"Training needs fewer examples","why":"The amount of data stays the same."},
  {"t":"The frozen model is stored with fewer bits","ok":true,"why":"It is only read, so it may be rounded. That saves about three quarters of its memory."}]}
]
```

## Summary

- The change made by fine-tuning is simple. Two thin tables can hold it.
- The big model stays frozen. Adapters are small, exchangeable and reversible.
- QLoRA stores the frozen part with 4 bits and brings large models to small machines.
- Adapters teach behaviour. For facts, use search.

## Further reading

- Hu and others, [LoRA](https://arxiv.org/abs/2106.09685) (2021): the original paper
- Dettmers and others, [QLoRA](https://arxiv.org/abs/2305.14314) (2023): how 65 billion numbers fit on one card
- Schulman and Thinking Machines Lab, [LoRA without regret](https://thinkingmachines.ai/blog/lora/) (2025): when it equals full training
