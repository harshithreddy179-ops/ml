## What are we learning?

How a list of probabilities becomes a text. The model does not choose its words. A small piece of code behind it does, and you hold the knobs.

After this lesson you can:

- explain why the same question gives a different answer each time,
- calculate what [[temperature]], [[top-k]] and [[top-p]] do to a prediction,
- write these three knobs yourself in ten lines,
- choose sensible settings for facts, for stories and for programs.

## Why does it matter?

The model itself never changes its mind. For the same text it always calculates the same probabilities. Everything that feels like mood, creativity or madness comes from the last step, the draw. If you know this step, you can repair two of the most common complaints: “it repeats itself” and “it suddenly writes nonsense”.

## The idea in plain words

Imagine a die with 50,257 sides, one for each [[token]]. The model has loaded the die, so that likely tokens fall more often. For every single token, a new die is made, thrown once, and thrown away. How do we want to throw?

**Never throw, always take the favourite.** This is called *greedy*. It sounds sensible, and yet the text soon walks in circles: “a black hat, with a black belt, a black hat with a black belt”. People do not write like this. A good text surprises you every now and then.

**Throw fairly.** Then we meet a different problem. Behind the few sensible sides there are fifty thousand absurd ones. Each has almost no chance, but together they have one. In a long text, one of them *will* come up. And after one strange word, the model tries to continue the strangeness.

So we need something in between, and there are three knobs for it:

- **Temperature** makes the favourites stronger (below 1) or the outsiders (above 1).
- **Top-k** keeps only the $k$ most likely tokens.
- **Top-p** keeps the most likely tokens until they add up to, say, 90%, and throws the rest away.

Top-p has an advantage over top-k: it adapts. After “To be or not to”, a single token is left. After “My favourite food is”, there are hundreds.

::: analogy Ordering in a restaurant
Greedy: you order the most popular dish, every evening. Fair: you close your eyes and point anywhere on the menu, and sometimes your finger hits the telephone number of the restaurant. Top-p: you cross out everything that hardly anybody orders, and then close your eyes.
:::

## See it happen

@lab dice

1. Compare “To be or not to” with “My favourite food is”. How many tokens does top-p 0.9 keep in each case?
2. Turn the temperature to 2 and look at the share of the rare words. Then switch on top-p.
3. Open **Whole texts** and go through the seven settings. At which one does the text start to break?

## The mathematics

The model gives each token a score. The temperature divides all scores before they become probabilities:

$$
P(k) = \frac{e^{\,s_k / T}}{\sum_j e^{\,s_j / T}}
$$

::: symbols
$s_k$ | s k | the score of token $k$. Only the differences between scores count
$T$ | the temperature | $T = 1$ changes nothing. $T \to 0$ leaves only the favourite. $T \to \infty$ makes all equal
$P(k)$ | P of k | the chance to draw token $k$
:::

Top-p sorts the tokens by probability and keeps the smallest group that reaches the share $p$:

$$
P_{(1)} + P_{(2)} + \dots + P_{(m)} \ge p
$$

After that, the chances of the $m$ survivors are divided by their sum, so that they add up to 1 again.

Why is the tail so dangerous? If the absurd tokens have the share $q$ together, a text of $n$ tokens stays clean with the chance $(1-q)^n$. With $q = 1\%$ and $n = 200$ that is $0.99^{200} = 13\%$. So 87 out of 100 texts contain at least one mishap.

::: check With top-k 1, does the temperature still matter?
No. If only one token is left, it gets 100%, however you change the scores. The order of the tokens never changes with the temperature.
:::

## A worked example

Four tokens have the scores 3, 2, 1 and 0.

1. $e^3 = 20.1$, $e^2 = 7.4$, $e^1 = 2.7$, $e^0 = 1$. The sum is 31.2.
2. $T = 1$: the chances are 64%, 24%, 9% and 3%.
3. Top-p with 0.85: the first token has 64%, not enough. The first two have 88%, enough. The others are out.
4. Divide by 0.88: the two survivors get 73% and 27%.
5. $T = 0.5$ instead doubles all scores: $e^6 = 403$, $e^4 = 55$, $e^2 = 7.4$, $e^0 = 1$. The favourite now has $403/467 = 86\%$.

## Build it from scratch

These are real predictions of GPT-2 for the word after “Once upon a time there was a”. We use its 300 most likely words.

```python The three knobs
import json
from urllib.request import urlopen

import numpy as np

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
data = json.load(urlopen(URL + "dice.json"))["starts"][0]
words = data["words"]
scores = np.array(data["scores"])
print("GPT-2 has read:", data["text"], "…")

def shares(scores, temperature=1.0, top_k=None, top_p=1.0):
    p = np.exp((scores - scores.max()) / temperature)
    p = p / p.sum()
    order = np.argsort(-p)
    before = np.cumsum(p[order]) - p[order]
    keep = order[before < top_p][:top_k]
    kept = np.zeros(len(p))
    kept[keep] = p[keep]
    return kept / kept.sum()

print(f"\n{'setting':28} {'words':>5} {'favourite':>10}")
settings = [{}, {"temperature": 0.5}, {"temperature": 1.5},
            {"top_k": 10}, {"top_p": 0.8}, {"temperature": 1.5, "top_p": 0.8}]
for setting in settings:
    p = shares(scores, **setting)
    name = ", ".join(f"{k} {v}" for k, v in setting.items()) or "as it is"
    print(f"{name:28} {np.sum(p > 0):5} {p.max():10.0%}")

random = np.random.default_rng(0)
for heat in (0.3, 1.5):
    drawn = random.choice(words, size=9, p=shares(scores, heat))
    print(f"\ntemperature {heat}:", *drawn, sep="")
```

```output
GPT-2 has read: Once upon a time there was a …

setting                      words  favourite
as it is                       300         8%
temperature 0.5                300        36%
temperature 1.5                300         3%
top_k 10                        10        26%
top_p 0.8                      155        10%
temperature 1.5, top_p 0.8     199         4%

temperature 0.3: man great great great man man man man man

temperature 1.5: particular violent great night man secret good ship golden
```

::: lines
p = np.exp((scores - scores.max()) / temperature) … p = p / p.sum() | Softmax with temperature. Subtracting the maximum changes nothing in the result, but it prevents gigantic numbers
order = np.argsort(-p) | The places of the tokens, the most likely first
before = np.cumsum(p[order]) - p[order] | How much share the tokens *before* this one already have
keep = order[before < top_p][:top_k] | Keep a token as long as the share before it has not reached p yet. Then keep at most k
return kept / kept.sum() | The survivors must add up to 1 again
:::

At a temperature of 0.3 only two words come up, again and again. At 1.5 every draw brings a new one.

## The same thing with a library

Every library for language models has these knobs. We let our own small story writer write 40 beginnings to the end with each setting, and measure three things: how many of its words exist at all, how many different words there are among 160, and how often it repeats three words in a row.

```python Measure what the knobs do
import io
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
book = urlopen(URL + "stories.txt").read().decode().lower()
real = set(re.findall(r"[a-z']+", book))

starts = ["once upon a time there was", "the little girl said",
          "one morning buster bear", "alice looked at the"]
x = tok(starts * 10, return_tensors="pt", padding=True)
settings = {
    "greedy": {"do_sample": False},
    "temperature 0.3": {"temperature": 0.3, "top_k": 0},
    "temperature 1": {"temperature": 1.0, "top_k": 0},
    "temperature 2": {"temperature": 2.0, "top_k": 0},
    "top-k 40": {"top_k": 40},
    "top-p 0.9": {"top_p": 0.9, "top_k": 0},
}
print(f"{'':16} {'real':>5} {'different':>9} {'repeated':>8}")
for name, setting in settings.items():
    torch.manual_seed(0)
    out = model.generate(**x, max_new_tokens=60, **{"do_sample": True} | setting)
    texts = [tok.decode(row[x["input_ids"].shape[1]:]) for row in out]
    lists = [re.findall(r"[a-z']+", t)[:-1] for t in texts]
    words = [w for line in lists for w in line]
    threes = [list(zip(w, w[1:], w[2:])) for w in lists]
    again = 1 - sum(len(set(t)) for t in threes) / sum(len(t) for t in threes)
    exist = sum(w in real for w in words) / len(words)
    print(f"{name:16} {exist:5.0%} {len(set(words[:160])):9} {again:8.0%}")
```

```output
                  real different repeated
greedy            100%        45      44%
temperature 0.3   100%        61      12%
temperature 1      95%       105       1%
temperature 2      74%       138       0%
top-k 40           97%       100       0%
top-p 0.9          97%       100       1%
```

::: lines
x = tok(starts * 10, return_tensors="pt", padding=True) | 40 beginnings in one batch. Shorter ones are filled up at the front
"do_sample": False | Greedy: always the favourite. All other settings throw the die
"top_k": 0 | Switches top-k off. The default of this library is 50, which many people never notice
exist = sum(w in real for w in words) / len(words) | Our model writes parts of words. If it draws badly, they do not fit together, and the word does not exist
:::

There is no setting that wins in every column. Whoever wants no repetition pays with nonsense, and the other way round. Top-p gives a good bargain: far more variety than a low temperature, and far fewer broken words than a high one.

**What people use.** For facts, data and programs: a temperature near 0. For stories and ideas: 0.7 to 1 together with top-p 0.9 or 0.95. But look into the manual first. Many of the newest models think before they answer and are tuned for one setting. By autumn 2026, several large services had removed these knobs or ignored them. In models that you run yourself, you always have them.

## Common mistakes

::: mistake “Temperature 0 makes the answers true”
It only makes them the same each time. If the favourite is wrong, you now get the wrong answer reliably. Against false answers, other things help: sources, checks, and tests.
:::

- **Turning all knobs at once.** Temperature and top-p influence each other. Change one, and leave the other at 1.
- **Judging by a single text.** Every draw is luck. Let the model write ten texts with each setting, then compare.
- **Expecting exactly equal answers from a service at temperature 0.** The service calculates your request together with those of other people, and the rounding depends on how many there are. When two tokens are almost equally likely, that is enough to tip the scales.
- **Forgetting the defaults.** If you do not set anything, somebody else has decided for you.

## Try it yourself

```exercise
{"id":"heat","level":1,"q":"Two tokens have the scores 2 and 1. At temperature 0.5, what is the chance of the first one? Answer as a decimal number.","answer":0.881,"tolerance":0.004,"slips":[{"value":0.731,"say":"That is the chance at temperature 1. Divide the scores by 0.5 first."},{"value":0.622,"say":"You multiplied by 0.5. The temperature divides."}],"hints":["Divide by 0.5: the scores become 4 and 2.","$e^4 = 54.6$ and $e^2 = 7.39$"],"solution":["$54.6 / (54.6 + 7.39) = 0.881$"]}
```

```exercise
{"id":"nucleus","level":2,"q":"Six tokens have the chances 0.40, 0.25, 0.15, 0.10, 0.06 and 0.04. You draw with top-p 0.75. What chance does the first token have now?","answer":0.5,"tolerance":0.003,"slips":[{"value":0.4,"say":"The survivors must add up to 1 again. Divide by their sum."},{"value":0.615,"say":"Two tokens only have 0.65 together. That is not yet 0.75, so a third one is kept."},{"value":0.533,"say":"Divide by the sum of the kept tokens, not by 0.75."}],"hints":["Add up from the top until you reach 0.75.","$0.40 + 0.25 = 0.65$, not enough. $+ 0.15 = 0.80$, enough."],"solution":["Three tokens are kept, with $0.80$ together. $0.40 / 0.80 = 0.5$."]}
```

```exercise
{"id":"mishap","level":3,"q":"With a certain setting, the absurd tokens together have a share of 0.5%. How many tokens can you write until the chance of at least one mishap exceeds 50%? Give the first whole number.","answer":139,"tolerance":0.5,"slips":[{"value":100,"say":"$0.5 / 0.005 = 100$ is only a rough estimate. The chances of staying clean are multiplied: $0.995^n$."},{"value":138,"say":"With 138 tokens the chance is still a hair below one half."}],"hints":["The text stays clean with the chance $0.995^n$. Look for the $n$ at which this falls below 0.5.","$n > \\ln 0.5 / \\ln 0.995$"],"solution":["$\\ln 0.5 / \\ln 0.995 = 0.6931 / 0.0050125 = 138.3$, so 139 tokens."]}
```

**A larger challenge.** There is a fourth knob, *min-p*: keep every token that has at least, say, 10% of the chance of the favourite. Add it to `shares`. Then try it in the library with `min_p=0.1`, and compare the three numbers with those of top-p.

## Check your understanding

```quiz
[
 {"id":"q1","q":"A chatbot gives two different answers to exactly the same question. What is the most likely reason?","options":[
  {"t":"It has learned something in between","why":"The numbers of a model do not change while it is used."},
  {"t":"Its tokens are drawn by chance","ok":true,"why":"One different draw near the beginning is enough, and the rest of the text goes another way."},
  {"t":"It misunderstood the question the first time","why":"The probabilities were the same both times. Only the draw was different."}]},
 {"id":"q2","q":"What can top-p do that top-k cannot?","options":[
  {"t":"Adapt the number of tokens to how sure the model is","ok":true,"why":"If one token already has 95%, only this one is left. If the model is unsure, many stay in the game."},
  {"t":"Prevent every nonsense word","why":"It removes the tail, but a wrong word can also be among the likely ones."},
  {"t":"Make the model faster","why":"The probabilities of all tokens must be calculated either way."}]},
 {"id":"q3","q":"Your model writes the same sentence again and again. Which change is most promising?","options":[
  {"t":"Lower the temperature","why":"That makes the favourites even stronger, and the circle tighter."},
  {"t":"Set top-k to 1","why":"That is greedy, the surest way into a loop."},
  {"t":"Raise the temperature a little, with top-p against the tail","ok":true,"why":"Then other sensible words get a chance, and the absurd ones stay out."}]}
]
```

## Summary

- The model gives probabilities, the draw makes the text.
- Greedy repeats itself. A fair draw stumbles over the tail of absurd tokens.
- Temperature changes how strong the favourites are. Top-k and top-p cut off the tail. Top-p adapts to the situation.
- A low temperature makes answers steady, not true.

## Further reading

- Holtzman and others, [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751) (2020), which introduced top-p
- [Hugging Face: how to generate text](https://huggingface.co/blog/how-to-generate), with all methods in pictures
- Horace He and others, [Defeating nondeterminism in LLM inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025): why temperature 0 still gives different answers
