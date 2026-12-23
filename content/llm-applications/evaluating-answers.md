## What are we learning?

How to find out whether a machine that writes free text is any good, and how to notice when it makes things up.

After this lesson you can:

- build a small set of test questions that is worth more than a hundred impressions,
- compare four ways to grade a text, and measure which one you can trust,
- tell a real improvement from luck,
- explain why models invent things, and check an answer against its source.

## Why does it matter?

You change one sentence in your prompt. The three answers you look at seem better. Are they? For a spam filter, accuracy would tell you. But here, a right answer can be worded in a hundred ways, and a wrong one can sound perfect. Teams that do not measure go round in circles: they repair one answer and break two others without noticing.

## The idea in plain words

1. **Collect questions with known answers.** Take 30 to 100 that real people ask, also some that have no answer. This is the *golden set*.
2. **Choose a grader.** From cheap to expensive: a rule, shared words, closeness of meaning, a second model as judge, a person.
3. **Grade the grader.** Mark 50 answers yourself. Use the cheapest grader that agrees with you.
4. **Change one thing at a time,** and run all questions again.

If answers come from documents, ask three separate questions. Was the right passage found? Is every claim supported by it? Does the answer fit the question? Each points to a different part that you have to repair.

A fluent statement that is not true, or not supported by the source, is called a [[hallucination]].

::: analogy The exam without negative marks
In an exam, a right answer gives one mark, and a wrong one costs nothing. You do not know question 7. Of course you tick something. If every mistake cost a mark, you would leave it empty. Most language models were trained and ranked with the first kind of exam. So they learned to always tick something, in a confident voice.
:::

## See it happen

You are the person, and four automatic graders compete for your trust.

@lab grades

1. Grade all sixteen answers before you look at the comparison. Which ones made you hesitate?
2. Look for wrong answers with a closeness above 0.9. What do they have in common?
3. Move the limit. Can you find a place where “shared words” agrees with you most of the time?

## The mathematics

How much is it worth if a grader agrees with you in 90% of the cases? Perhaps nothing. If 90% of all answers are right, a grader who always says “right” reaches that too. [[kappa|Cohen’s kappa]] subtracts what luck gives:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

::: symbols
$\kappa$ | kappa | 1 means: always agree. 0 means: no better than luck
$p_o$ | p o | the *observed* share of answers on which both agree
$p_e$ | p e | the share *expected* by luck, if both only keep to their own share of “right”
:::

And here is the exam in numbers. A right answer gives 1 point, a mistake costs $c$ points, silence gives 0. A model that is right with the chance $p$ gains by answering, on average:

$$
p \cdot 1 - (1 - p) \cdot c
$$

::: symbols
$p$ | p | how likely the answer is right
$c$ | c | what a mistake costs
:::

Without a cost ($c = 0$), this is never negative, so guessing always pays. With $c = 3$, it pays only above $p = 0.75$. Researchers at OpenAI and Georgia Tech argued in 2025 that this is a main reason why hallucinations survive: nearly all rankings use $c = 0$.

::: check Your test counts right answers only. Version B says “I do not know” more often than version A and gets fewer points. Is it worse?
You cannot tell. Count three things: right, wrong, and silent. If B has far fewer wrong answers, it is probably the better assistant.
:::

## A worked example

You and a judge model grade 100 answers:

| | Judge: right | Judge: wrong |
|---|---|---|
| **You: right** | 60 | 10 |
| **You: wrong** | 15 | 15 |

1. You agree on $60 + 15 = 75$ of them, so $p_o = 0.75$.
2. You say “right” in 70%, the judge in 75%. By luck, both say “right” in $0.7 \times 0.75 = 0.525$, and both say “wrong” in $0.3 \times 0.25 = 0.075$. So $p_e = 0.6$.
3. $\kappa = (0.75 - 0.6) / (1 - 0.6) = 0.375$

“75% agreement” sounded good. In truth, the judge covers only about a third of the way from luck to full agreement. Look also at the lower left corner: half of the wrong answers slipped through.

## Build it from scratch

These are the sixteen answers from the laboratory. They were chosen to be difficult, so do not expect much from the graders.

```python Four graders, and one person to judge them
import json
import re
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
rows = json.load(urlopen(URL + "grades.json"))

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def exact(said, truth):
    return float(words(said) == words(truth))

def shared(said, truth):
    a, b = words(said), words(truth)
    both = sum(min(a.count(w), b.count(w)) for w in set(a))
    if both == 0:
        return 0.0
    precision, recall = both / len(a), both / len(b)
    return 2 * precision * recall / (precision + recall)

def kappa(a, b):
    seen = sum(x == y for x, y in zip(a, b)) / len(a)
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    luck = pa * pb + (1 - pa) * (1 - pb)
    return (seen - luck) / (1 - luck) if luck < 1 else 0.0

person = [row["right"] for row in rows]
graders = {
    "exactly the same": [exact(r["said"], r["truth"]) for r in rows],
    "shared words": [shared(r["said"], r["truth"]) for r in rows],
    "closeness": [r["near"] for r in rows],
    "judge model": [r["judge"] for r in rows],
}
print(f"{'grader':17}{'agrees':>7}{'kappa':>7}")
for name, marks in graders.items():
    verdict = [mark >= 0.5 for mark in marks]
    same = sum(v == p for v, p in zip(verdict, person))
    print(f"{name:17}{same:>4}/16{kappa(verdict, person):7.2f}")

print("\nwrong, but close to the truth:")
for row in sorted(rows, key=lambda r: -r["near"])[:4]:
    print(f"  {row['near']:.2f}  {row['said'][:40]}")
```

```output
grader            agrees  kappa
exactly the same    7/16   0.00
shared words        2/16  -0.67
closeness          10/16   0.16
judge model         9/16   0.03

wrong, but close to the truth:
  0.99  Yes, the wires are old
  0.97  Mr. Banerjee, extension 11
  0.95  150 rupees
  0.95  Yes, for at most two weeks, for 250 rupe
```

::: lines
def exact(said, truth): | The strictest grader. Good for numbers, dates and single names, useless for sentences
precision, recall = both / len(a), both / len(b) | How many of the written words are wanted, and how many of the wanted words were written. The F1 score joins both, as in the lesson on [precision and recall](#/learn/precision-and-recall)
"closeness": [r["near"] for r in rows], | The cosine between the arrows of both texts, recorded in advance
"judge model": [r["judge"] for r in rows], | How sure a model with 783 million numbers was that the answer is right, also recorded
luck = pa * pb + (1 - pa) * (1 - pb) | The $p_e$ of the formula
:::

“Extension 11” instead of “extension 14” is 97% close and completely wrong. **Closeness measures whether two texts are about the same thing, not whether both are true.** Shared words do even worse than luck here: wrong answers often copy the truth except for the one word that counts.

Now the second question. You compare two versions, and B has more right answers. Is that luck? We draw 10,000 new exams from the same 16 questions, with repetition. This is the [[bootstrap]].

```python Is version B really better?
import json
import random
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
rows = json.load(urlopen(URL + "chunks.json"))["rows"]

def marks(size, lap, way, many):
    for r in rows:
        if (r["size"], r["lap"], r["way"], r["many"]) == (size, lap, way, many):
            return [line[3] for line in r["lines"]]

pairs = {
    "one piece of 40 words, or three":
        (marks(40, 0, "meaning", 1), marks(40, 25, "meaning", 3)),
    "one piece of 100 words, or three of 250":
        (marks(100, 0, "words", 1), marks(250, 0, "words", 3)),
}
random.seed(0)
for name, (a, b) in pairs.items():
    gains = []
    for _ in range(10000):
        exam = random.choices(range(16), k=16)
        gains.append(sum(b[i] - a[i] for i in exam))
    gains.sort()
    better = sum(g > 0 for g in gains) / len(gains)
    print(f"{name}\n  right: {sum(a)} -> {sum(b)} of 16")
    print(f"  B wins {better:.0%} of the new exams")
    print(f"  95% of the gains: {gains[250]:+d} to {gains[9750]:+d}")
```

```output
one piece of 40 words, or three
  right: 12 -> 13 of 16
  B wins 62% of the new exams
  95% of the gains: -2 to +4
one piece of 100 words, or three of 250
  right: 7 -> 14 of 16
  B wins 100% of the new exams
  95% of the gains: +3 to +11
```

::: lines
return [line[3] for line in r["lines"]] | For each of the 16 questions about the hostel: 1 if the answer was right, else 0. You met these recordings in the lesson on [answers from documents](#/learn/retrieval-augmented-generation)
exam = random.choices(range(16), k=16) | A new exam. Some questions come twice, others not at all
gains.append(sum(b[i] - a[i] for i in exam)) | Both versions sit the *same* exam. That makes the comparison much fairer than two separate ones
:::

From 12 to 13 is no evidence at all: the range includes losses. From 7 to 14 is clear, even with only 16 questions.

## The same thing with a library

The most important check for answers from documents: is each claim **supported** by the text? A model can do this. We use the small Flan-T5 again, and a set of 32 claims about our invented hostel. Half of them are wrong. scikit-learn counts.

```python Is every claim supported by the text?
import json
from urllib.request import urlopen

import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
book = dict(json.load(urlopen(URL + "handbook.json"))["sections"])
claims = pd.read_csv(URL + "claims.csv")
tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

ask = ("Premise: {}\n\nHypothesis: {}\n\n"
       "Does the premise entail the hypothesis?\n\n"
       "OPTIONS:\n- yes\n- it is not possible to tell\n- no")
texts = [ask.format(book[s], c)
         for s, c in zip(claims["section"], claims["claim"])]
x = tok(texts, return_tensors="pt", padding=True)
start = torch.zeros(len(texts), 1, dtype=torch.long)
with torch.no_grad():
    scores = model(**x, decoder_input_ids=start).logits[:, 0]
first = [tok(word).input_ids[0] for word in ("yes", "it", "no")]
claims["judge"] = (scores[:, first].softmax(1)[:, 0] > 0.5).int().numpy()

for truth, name in ((0, "invented claims"), (1, "true claims")):
    part = claims[claims["supported"] == truth]
    print(f"{name:16} accepted {part['judge'].sum():>2} of {len(part)}")
kappa = cohen_kappa_score(claims["supported"], claims["judge"])
print(f"kappa {kappa:.2f}\n\ntrue, but refused:")
wrong = claims[(claims["supported"] == 1) & (claims["judge"] == 0)]
print("\n".join("  " + c for c in wrong["claim"][:5]))
```

```output
invented claims  accepted  1 of 16
true claims      accepted  8 of 16
kappa 0.44

true, but refused:
  A new key costs 300 rupees.
  The office is closed on Sundays.
  You can have breakfast at 8.
  Washing and drying together cost 60 rupees.
  You can connect a phone, a laptop and a tablet.
```

::: lines
"Does the premise entail the hypothesis?\n\n" | *Entail* means: if the first text is true, must the second be true as well? Flan-T5 has practised this question on many data sets
scores = model(**x, decoder_input_ids=start).logits[:, 0] | We do not let the model write. We only read how likely each of the three first words is
first = [tok(word).input_ids[0] for word in ("yes", "it", "no")] | “It” stands for “it is not possible to tell”
:::

The judge catches nearly every invention. But it also refuses true claims as soon as a small step of thinking is needed: a phone, a laptop and a tablet *are* three devices. Know this before you use a judge. Then you can let the accepted claims pass and send only the refused ones to a person.

## Common mistakes

::: mistake “I tried three questions, and all were fine”
If 30% of all answers are wrong, three good ones in a row still happen in $0.7^3 = 34$% of the cases. Three examples can show you a problem. They can never show that there is none.
:::

- **Trusting a judge model blindly.** Studies found that judges prefer longer answers, answers in their own style, and sometimes simply the first of two. Swap the order, and count only verdicts that stay the same.
- **Tuning on the golden set.** After fifty changes, your prompt fits exactly these questions. Keep some aside for the very end.
- **Only one number.** Read twenty wrong answers every time. They tell you *what* to repair.
- **Rewarding guesses.** Put questions without an answer into the set, and count an honest “that is not in the text” as right.

## Try it yourself

```exercise
{"id":"kappa","level":1,"q":"You and a grader agree on 88% of the answers. By luck, you would agree on 70%. What is kappa?","answer":0.6,"tolerance":0.005,"slips":[{"value":0.18,"say":"That is only the difference. Divide it by what luck leaves open."},{"value":0.257,"say":"Divide by $1 - 0.7$, not by $0.7$."}],"hints":["$p_o - p_e = 0.18$","$1 - p_e = 0.3$"],"solution":["$0.18 / 0.3 = 0.6$"]}
```

```exercise
{"id":"negative-marks","level":2,"q":"In an exam, a right answer gives 4 marks and a wrong one costs 1 mark. Above which chance of being right does guessing pay? Give a decimal number.","answer":0.2,"tolerance":0.003,"slips":[{"value":0.25,"say":"With 25% you already win a little: $4 \\times 0.25 - 0.75 = 0.25$."},{"value":0.8,"say":"That is the chance of a mistake at the turning point."}],"hints":["Guessing gains $4p - (1 - p)$ on average.","Set this to 0."],"solution":["$4p = 1 - p$, so $5p = 1$ and $p = 0.2$. Even a guess among five options breaks even."]}
```

```exercise
{"id":"none-wrong","level":3,"q":"Your assistant got all 30 questions right. The true share of mistakes could still be as high as $e$ if $(1 - e)^{30} = 0.05$. How large is $e$, in percent?","answer":9.5,"tolerance":0.3,"slips":[{"value":0,"say":"Nothing wrong was *seen*. That is not the same as nothing is wrong."},{"value":90.5,"say":"That is the share of right answers."},{"value":10,"say":"The rule of thumb $3/n$ gives 10%, which is very close. The exact value is a little lower."}],"hints":["Take the 30th root of 0.05.","$0.05^{1/30} = e^{\\ln(0.05)/30} = e^{-0.0999}$"],"solution":["$1 - 0.905 = 0.095$, so $9.5$%. The rule of thumb for “$n$ of $n$ right”: up to $3/n$ may still be wrong."]}
```

**A larger challenge.** Write ten questions about a text you know well, three of them without an answer in it. Let any assistant answer them, grade by hand, and then ask a second model to grade. Calculate kappa. Would you let it work alone?

## Check your understanding

```quiz
[
 {"id":"q1","q":"An answer and the truth have a cosine of 0.98. What do you know?","options":[
  {"t":"Both speak about the same thing in similar words","ok":true,"why":"More is not certain. One digit or one “not” may still make the answer wrong."},
  {"t":"The answer is right with 98%","why":"The cosine is not a chance. “Extension 11” reached 0.97 and is wrong."},
  {"t":"The answer was copied","why":"Different wordings can be just as close."}]},
 {"id":"q2","q":"A judge always says “right”. 80% of the answers are right. How large is kappa?","options":[
  {"t":"0.8","why":"That is the agreement. Kappa subtracts luck from it."},
  {"t":"0","ok":true,"why":"It agrees exactly as often as luck would. It has not looked at a single answer."},
  {"t":"1","why":"Then it would have to recognise the wrong answers as well."}]},
 {"id":"q3","q":"The right passage was found, but the answer contains a number that is not in it. Which part do you repair?","options":[
  {"t":"The search","why":"It did its job. The passage was there."},
  {"t":"The cutting into pieces","why":"The needed passage reached the model in one piece."},
  {"t":"The writing: prompt, model, or a check afterwards","ok":true,"why":"The claim is not supported by the text. A check for numbers would have caught it."}]}
]
```

## Summary

- A golden set of 30 to 100 real questions, some without an answer, beats every impression.
- Grade the grader against yourself, and use kappa instead of plain agreement.
- Redraw the exam 10,000 times before you believe that a version is better.
- Closeness is not truth. Check whether each claim is supported by the source.
- Scoring that never punishes mistakes teaches models to guess.

## Further reading

- Kalai and others, [Why language models hallucinate](https://arxiv.org/abs/2509.04664) (2025): the exam argument with proofs
- Zheng and others, [Judging LLM-as-a-judge](https://arxiv.org/abs/2306.05685) (2023): how good model judges are, and their weak spots
- Es and others, [RAGAS](https://arxiv.org/abs/2309.15217) (2023): automatic grades for answers from documents
