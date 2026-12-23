## What are we learning?

How a machine learns language from a single exercise: guess the next [[token|token]]. And why this small exercise needs billions of numbers and thousands of computers.

After this lesson you can:

- calculate the probability of a whole sentence from single guesses,
- read the number that every training of a language model watches, the [[perplexity]],
- write a language model that only counts, and say exactly where it fails,
- estimate how much text and how much computing a model needs.

## Why does it matter?

Every chatbot you know spent most of its training on nothing but this exercise. This first, long phase is called [[pretraining]]. Nearly everything a model knows about the world comes from it: facts, grammar, programming, tone. What comes later only teaches it to behave.

## The idea in plain words

Cover the end of a sentence and guess:

- *The keys to the old cabinet* … **are**. For this you need grammar: the keys are many, not the cabinet.
- *The largest planet in our solar system is called* … **Jupiter**. For this you need a fact.
- *She left the ice cream in the hot sun, and after an hour it had* … **melted**. For this you need to know how the world works.
- *Two waited hours, cold soup, a rude waiter. All in all, the evening was* … **terrible**. For this you need to understand people.

It is always the same exercise, but each gap tests something else. Whoever wants to fill *all* gaps well has to learn something about everything. That is the whole trick. Nobody explains grammar or physics to the model. It gets a text, guesses, sees what really stood there, and changes its numbers a little. Then the next token.

And the exercises are free. Every text ever written is full of them, with the solutions.

::: analogy The clerk behind the curtain
A clerk sits behind a curtain. Letters arrive with the last word torn off. The clerk writes down a guess, and then is shown the missing word. After a few days the clerk knows how letters end. After years, the clerk has learned about illnesses, love and lawsuits, without ever leaving the room. How much of it is *understanding*? People still argue about that. But the guesses are good.
:::

## See it happen

@lab guess

1. Fill the sixteen gaps yourself before you look at the answers of the models.
2. Which gaps does even the smallest model fill? Which ones only the largest?
3. Find a gap at which all four fail. What would they have to do to solve it?

## The mathematics

The probability of a whole text is the product of its single guesses:

$$
P(w_1, w_2, \dots, w_n) = \prod_{t=1}^{n} P(w_t \mid w_1, \dots, w_{t-1})
$$

Products of many small numbers become unreadably tiny. So we take logarithms, change the sign, and use the average. This is the [[cross-entropy|loss]] that training makes smaller:

$$
\text{loss} = -\frac{1}{n} \sum_{t=1}^{n} \ln P(w_t \mid w_1, \dots, w_{t-1})
\qquad
\text{perplexity} = e^{\text{loss}}
$$

::: symbols
$w_t$ | w t | the token at place $t$
$P(\,\cdot \mid \cdot\,)$ | P of … given … | the chance of a token if you already know the ones before it
$\prod$ | the product | multiply all of them
$\ln$ | natural logarithm | turns a product into a sum. $\ln 1 = 0$, and small chances give large negative numbers
perplexity | | among how many equally likely tokens the model feels it is choosing. 1 would be perfect
:::

**How much computing?** For every token it reads, a network uses each of its $N$ numbers for one multiplication and one addition. The way back through the network costs about twice as much again. So for $D$ tokens:

$$
C \approx 6 \, N \, D
$$

::: symbols
$N$ | N | how many numbers the model has
$D$ | D | how many tokens it reads in its training
$C$ | C | the number of calculations
:::

SmolLM3, an open model that fits on a laptop, has $N = 3.1$ billion numbers and has read $D = 11.2$ trillion tokens. That makes $6 \cdot 3.1 \cdot 10^9 \cdot 11.2 \cdot 10^{12} = 2 \cdot 10^{23}$ calculations. It took 384 of the fastest processors 24 days. A person who reads 250 words a minute, day and night, would need 64,000 years for the same text.

**More numbers or more text?** If the computing is limited, both should grow together, with roughly 20 tokens for each number. This was found by training more than 400 models. SmolLM3 read 3,600 tokens for each number, far more than this rule says. There is a good reason: training is paid only once, but a small model is cheaper each time somebody uses it.

::: check A model has a perplexity of 1,536 on a text, and its list has 1,536 tokens. What has it learned?
Nothing at all. It is as unsure as somebody who gives every token the same chance.
:::

## A worked example

Our whole library consists of three sentences: *the cat sat*, *the cat ran*, *the dog sat*. We predict by counting what came next.

1. After “the” came *cat* twice and *dog* once: $P(\text{cat} \mid \text{the}) = 2/3$.
2. After “cat” came *sat* once and *ran* once: $P(\text{sat} \mid \text{cat}) = 1/2$.
3. So “the cat sat” gets, after the first word, $2/3 \cdot 1/2 = 1/3$.
4. The loss of these two guesses is $-\frac{1}{2}(\ln \frac{2}{3} + \ln \frac{1}{2}) = \frac{1}{2}(0.405 + 0.693) = 0.549$, and the perplexity is $e^{0.549} = 1.73$.

Now try “the dog ran”. After “dog”, *ran* has never occurred. Its chance is 0, the logarithm is infinite, and the model is infinitely surprised by a perfectly normal sentence. Counting knows no similarity between cats and dogs.

## Build it from scratch

Is counting enough, if you only look back far enough? We count in 90% of three children’s books and guess in the last 10%.

```python Guess by counting
import io
import random
import zipfile
from collections import Counter
from math import exp, log
from urllib.request import urlopen

from tokenizers import Tokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
tok = Tokenizer.from_str(box.read("tokenizer.json").decode())
ids = tok.encode(urlopen(URL + "stories.txt").read().decode()).ids
cut = len(ids) * 9 // 10
book, test = ids[:cut], ids[cut:]

counts, starts = Counter(), Counter()
for n in range(5):
    for i in range(n, len(book)):
        start = tuple(book[i - n:i])
        starts[start] += 1
        counts[start, book[i]] += 1

def chance(before, piece):
    p = 1 / 1536
    for n in range(len(before) + 1):
        start = tuple(before[len(before) - n:])
        p = (counts[start, piece] + 30 * p) / (starts[start] + 30)
    return p

print("memory  seen before  unsure among")
places = range(4, len(test))
for memory in range(5):
    loss, seen = 0, 0
    for i in places:
        before = test[i - memory:i]
        loss -= log(chance(before, test[i])) / len(places)
        seen += tuple(before) in starts
    print(f"{memory:6} {seen / len(places):12.0%} {exp(loss):13.0f}")

random.seed(1)
for memory in (1, 2, 4):
    text = tok.encode("once upon a time").ids
    for _ in range(24):
        start = tuple(text[-memory:])
        after = {p: c for (s, p), c in counts.items() if s == start}
        text += random.choices(list(after), list(after.values()))
    print(f"\n{memory}: {tok.decode(text)}")
```

```output
memory  seen before  unsure among
     0         100%           441
     1         100%           109
     2          79%            98
     3          38%            97
     4          14%            97

1: once upon a time there they fative. of three--how doglews; 'bread man was trying

2: once upon a time there was a great number of bulrush leaves. she pitch-bush nodd

4: once upon a time there was a little fir tree, slim and pointed and laughed. the little half-chick,"
```

::: lines
tok = Tokenizer.from_str( | The list of 1,536 tokens that our story writer uses
for n in range(5): … counts[start, book[i]] += 1 | For every place: which tokens came before it, and what came next? Once with 0, 1, 2, 3 and 4 tokens of memory
p = 1 / 1536 | Without any knowledge, every token has the same chance
p = (counts[start, piece] + 30 * p) / (starts[start] + 30) | Mix what was counted after this beginning with what a shorter memory says. A beginning that was seen often counts more. So no chance is ever zero
loss -= log(chance(before, test[i])) / len(places) | The average surprise on the pages it has not counted
text += random.choices(list(after), list(after.values())) | Write: draw the next token from everything that ever followed
:::

One token of memory helps enormously. Two help a little. After that, nothing. Look at the second column to see why: of the beginnings with four tokens, only 14% ever occurred in the book. **Language is always new.** A table of counts has nothing to say about a sentence it has never seen.

And where it does have something to say, it recites. With four tokens of memory, “a little fir tree, slim and pointed” is copied from the book, word for word.

A network does not have this problem. It turns “dog” into an arrow close to the arrow of “cat”, so what it learns about one also helps it with the other.

## The same thing with a library

Now a network gets the same exercise: a small GPT, built with the library `transformers`, starting from random numbers.

```python Train a language model from nothing
import io
import zipfile
from urllib.request import urlopen

import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "storyteller.zip").read()))
box.extractall("storyteller")
tok = AutoTokenizer.from_pretrained("storyteller")
text = urlopen(URL + "stories.txt").read().decode()
ids = torch.tensor(tok(text, verbose=False)["input_ids"])
cut = len(ids) * 9 // 10
book, test = ids[:cut], ids[cut:]
test = test[: len(test) // 64 * 64].view(-1, 64)

torch.manual_seed(0)
model = GPT2LMHeadModel(GPT2Config(
    vocab_size=1536, n_positions=64, n_embd=128, n_layer=2, n_head=4,
    bos_token_id=None, eos_token_id=None, loss_type="ForCausalLMLoss"))
print(f"{model.num_parameters():,} numbers")
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
start = tok("once upon a time", return_tensors="pt")

for step in range(601):
    if step in (0, 30, 100, 300, 600):
        model.eval()
        with torch.no_grad():
            unsure = model(test, labels=test).loss.exp().item()
        torch.manual_seed(1)
        story = model.generate(**start, max_new_tokens=16, do_sample=True,
                               temperature=0.6, pad_token_id=0)
        print(f"{step:3} {unsure:5.0f} {tok.decode(story[0])}")
        model.train()
    places = torch.randint(len(book) - 64, (32, 1)) + torch.arange(64)
    batch = book[places]
    model(batch, labels=batch).loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

```output
601,600 numbers
  0  1571 once upon a time thosear mock talb doing withoutl sto have cu ask ask dec aboutown day
 30   455 once upon a time the the of, but.ed and, and a one. it they she
100   313 once upon a time the said the little but and the stant, a ' said about they she
300   180 once upon a time, and the little joe. the little joe fow, and he was a
600   126 once upon a time, and the brahmin, and the floit. then they were
```

::: lines
model = GPT2LMHeadModel(GPT2Config( | A GPT with two small blocks. All numbers are still random
places = torch.randint(len(book) - 64, (32, 1)) + torch.arange(64) | 32 random places in the book, 64 tokens each
model(batch, labels=batch).loss.backward() | The labels are the text itself. The library moves them by one place, so that each token is the answer to the ones before it
unsure = model(test, labels=test).loss.exp().item() | The perplexity on pages it has never read
story = model.generate( | Let it write a little, so that we can watch it learn
:::

Read the beginnings from top to bottom. At first there is only noise. After 30 steps it knows which tokens are frequent. After 100 it has met quotation marks and *said*. After 600 there are whole phrases, with the names of the heroes from the book.

But look at the second column too: 126 is still *worse* than counting. A network needs far more text and patience before it wins. Our [story writer](#/playground/stories) is the same kind of network with four blocks. It has read four books, in 6,000 steps. On pages that nobody had seen before, we compared it with counting from the same books:

| | Unsure among |
|---|---|
| Counting with 1 token of memory | 77 |
| Counting with 4 tokens of memory | 55 |
| The story writer | 34 |

And this is where the race for size begins. More numbers, more text, more steps: each of them lowers the surprise a little further, over many powers of ten.

## Common mistakes

::: mistake “It only predicts the next word, so it cannot know anything”
The exercise says nothing about how it is solved. To finish *“so the murderer was …”* on the last page, you have to understand the book. The reverse is just as wrong, though: a good guess does not prove that somebody understood. Test, do not believe.
:::

- **Taking the model for a library.** It stores no sentences to look up. Still, passages that occur in the training again and again can be learned by heart, which is a problem for private data and for copyright.
- **Expecting news.** Pretraining ends on some day. The model knows nothing about what happened later, unless you put it into the prompt.
- **Comparing the perplexity of two models with different tokens.** Larger pieces are harder to guess. Compare only with the same token list and the same text.
- **Testing on text from the training.** With web pages this happens unnoticed, because the same page exists many times. Then the result looks better than it is.

## Try it yourself

```exercise
{"id":"chain","level":1,"q":"A model gives the four tokens of a sentence the chances 0.5, 0.2, 0.9 and 0.1. How likely does it find the whole sentence?","answer":0.009,"tolerance":0.00005,"slips":[{"value":1.7,"say":"You added. The chances of steps that follow each other are multiplied."},{"value":0.425,"say":"That is the average. For the whole sentence, all four must happen."}],"hints":["All four guesses must come true, one after the other. So multiply."],"solution":["$0.5 \\times 0.2 \\times 0.9 \\times 0.1 = 0.009$"]}
```

```exercise
{"id":"perplexity","level":2,"q":"A model gives the right token the chances $\\frac12$, $\\frac18$, $\\frac12$ and $\\frac18$. What is its perplexity?","answer":4,"tolerance":0.02,"slips":[{"value":3.2,"say":"You took the average of the chances first. Take the logarithm of each chance, then the average."},{"value":1.386,"say":"That is the loss. The perplexity is $e$ to the power of it."},{"value":5,"say":"You averaged 2, 8, 2 and 8. The average must be taken of the logarithms."}],"hints":["$-\\ln\\frac12 = 0.693$ and $-\\ln\\frac18 = 2.079$","The average is $1.386$."],"solution":["The loss is $(0.693 + 2.079 + 0.693 + 2.079)/4 = 1.386$.","$e^{1.386} = 4$. It feels like a choice among four."]}
```

```exercise
{"id":"compute","level":3,"q":"You want to train a model with 1 billion numbers on 1 trillion tokens. One processor manages $2 \\cdot 10^{14}$ calculations per second. How many days do 50 of them need?","answer":6.94,"tolerance":0.05,"slips":[{"value":347.2,"say":"That is the time for one processor. You have 50."},{"value":1.16,"say":"You forgot the factor 6 for the way forward and the way back."}],"hints":["$C \\approx 6 \\cdot 10^9 \\cdot 10^{12} = 6 \\cdot 10^{21}$ calculations.","One processor needs $6 \\cdot 10^{21} / (2 \\cdot 10^{14}) = 3 \\cdot 10^7$ seconds. A day has 86,400 seconds."],"solution":["$3 \\cdot 10^7 / 86{,}400 = 347.2$ days for one processor.","$347.2 / 50 = 6.94$ days for fifty."]}
```

**A larger challenge.** Give the counting program much more text, for example ten books from Project Gutenberg. How does the column “seen before” change? How many books would you need to know half of all beginnings with four tokens?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why does counting fail with a long memory?","options":[
  {"t":"Computers cannot count that fast","why":"Our program counts five lengths in seconds. Speed is not the problem."},
  {"t":"Long memories make the text less predictable","why":"On the contrary: whoever remembers more could guess better."},
  {"t":"Most long beginnings have never occurred before","ok":true,"why":"Only 14% of the beginnings with four tokens were in the book. For all others the table is empty."}]},
 {"id":"q2","q":"Where do the labels for pretraining come from?","options":[
  {"t":"From the text itself. The next token is the answer","ok":true,"why":"This is why models can learn from trillions of tokens: nobody has to write labels."},
  {"t":"From people who judge the answers","why":"That comes later, when a model learns to be a helpful assistant."},
  {"t":"From a larger model","why":"That exists too, and is called distillation. Pretraining does not need it."}]},
 {"id":"q3","q":"Model A has perplexity 20 and model B has 30, on the same text and with the same tokens. What do you know?","options":[
  {"t":"A gives answers that are true more often","why":"Perplexity measures how well a model guesses text, true or not."},
  {"t":"A guesses the next token better on this kind of text","ok":true,"why":"No more and no less. Whether it is also the better assistant, other tests must show."},
  {"t":"A is larger than B","why":"Often, but not necessarily. Better data or longer training help as well."}]}
]
```

## Summary

- A language model gives every possible next token a probability. Pretraining makes the true ones more likely.
- The loss is the average surprise. Its exponential, the perplexity, says among how many tokens the model feels it is choosing.
- Counting fails because language is always new. A network can transfer what it knows to sentences it has never seen.
- The computing grows with the size of the model times the length of the text: $C \approx 6ND$.

## Further reading

- Bengio and others, [A neural probabilistic language model](https://www.jmlr.org/papers/v3/bengio03a.html) (2003), the paper that replaced counting by a network
- Hoffmann and others, [Training compute-optimal large language models](https://arxiv.org/abs/2203.15556) (2022): for a fixed amount of computing, model and text should grow together
- [SmolLM3](https://huggingface.co/blog/smollm3): the makers of an open model describe every step of its training
- Carlini and others, [Extracting training data from large language models](https://arxiv.org/abs/2012.07805) (2021)
