## The problem

You have eight pages of notes and a test next week. Reading them again feels like learning, but it helps little. Asking yourself questions helps much more, and spreading them over several days helps even more. Both are among the best confirmed results of research on learning. But who writes all these questions?

You build an assistant that does. It reads notes, writes quiz questions with four options, and decides when each question comes back. The hard part is not to write questions. The hard part is to throw away the bad ones, because a wrong flash card teaches you something wrong.

## What you need

[Prompts and answers in a fixed form](#/learn/prompting) and [Grading a machine that writes](#/learn/evaluating-answers). [Regular expressions](https://docs.python.org/3/howto/regex.html) help. About four hours. The model is Flan-T5 Base, about 1 GB at the first run, the same as in [Questions to your own documents](#/projects/rag-application). No graphics card is needed.

## The data

[notes.txt](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/notes.txt), written for this project: eight short texts, from the heart to supply and demand, together 56 sentences. A line that begins with `#` is a title. As soon as your program works, use your own notes in the same form.

## What you will have at the end

A program that turns the notes into about 18 questions like this one, and a small calendar that brings each of them back at the right time:

```text A real card
How long does it take the Moon to go around the Earth?
   A  27 days
   B  54 days
   C  13 days
   D  81 days
   Source: “The Moon goes around the Earth in about 27 days.”
```

## Step by step

1. **Choose the answers first.** It is easier to find a question for an answer than the other way round. Numbers, names and terms after “called” are good answers. Find them with `re.findall`.
2. **Let the model write**, four questions for each answer. Many of them will be bad. That is fine.
3. **Check one: is it about this sentence?** The question must end with a question mark, share at least two important words with the sentence, and not contain the answer.
4. **Check two: there and back.** Give the model only the notes and its own question. Does it arrive at the answer from which it started? If not, throw the question away.
5. **Check three: look twice.** Ask the model whether the sentence answers the question, and keep the best question for each answer.
6. **Wrong options that look possible.** For a number: other numbers with the same unit. For a name: names from the same topic.
7. **A checker for finished cards.** It returns a list of problems. Cards from another program, or edited by hand, go through the same check.
8. **The calendar.** Every right answer doubles the waiting time. A wrong one sends the card back to the start.
9. **Read all cards.** Count how many you would really use. This number belongs into your report.

::: check The check “there and back” uses the same model that wrote the question. Why is that not enough?
If the model misunderstands a sentence, it can make the same mistake twice, and both agree. The check finds questions that are unclear, but not those that are clear and wrong. That is why a person has to read the cards.
:::

## The mathematics

**Why a chain of checks helps.** Suppose 40% of all questions are good. A check lets 90% of the good ones pass, but only 30% of the bad ones. How many of those that pass are good? This is [Bayes’ theorem](#/learn/probability-and-bayes):

$$
P(\text{good} \mid \text{passed}) = \frac{0.4 \cdot 0.9}{0.4 \cdot 0.9 + 0.6 \cdot 0.3} = \frac{0.36}{0.54} = 67\%
$$

A second check of the same quality, independent of the first, begins with these 67% and ends at 86%. But checks by the same model are not independent. So the real gain is smaller.

**When does a card come back?** With the box $b$ in which it lies, the waiting time is

$$
\text{days} = 2^{\,b - 1}
$$

::: symbols
$b$ | b | the box: 1 for new and forgotten cards, one more after each right answer, 6 at most
$2^{\,b-1}$ | two to the power of b minus one | 1, 2, 4, 8, 16, 32 days
:::

Six right answers cover $1 + 2 + 4 + 8 + 16 + 32 = 63$ days, although you have spent less than a minute on this card. This system with boxes was described by the journalist Sebastian Leitner in the 1970s, with real boxes made of cardboard.

## Starter code

`write` and `judge` speak with the model and are finished. `plain` and `important` make texts comparable.

```starter
import random
import re
from datetime import date, timedelta
from urllib.request import urlopen

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/notes.txt"
NOTES = urlopen(URL).read().decode()
NAME = "google/flan-t5-base"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(NAME).eval()
SMALL = set("a about all an and are around as at be by called can do does first for from had has have "
            "how if in into is it its long many month much name nobody of on or that the their then "
            "there these they this to was were what when where which who with without year "
            "one two three four five six seven eight nine ten".split())

def write(prompts, length, choices=1):
    """The model answers all prompts, 24 at a time. With choices=4, it gives its four best answers."""
    answers = []
    for i in range(0, len(prompts), 24):
        x = tok(prompts[i:i + 24], return_tensors="pt", padding=True)
        out = model.generate(**x, max_new_tokens=length, num_beams=choices,
                             num_return_sequences=choices, do_sample=False)
        answers += tok.batch_decode(out, skip_special_tokens=True)
    return [answers[i:i + choices] for i in range(0, len(answers), choices)]

def judge(pairs):
    """For each (sentence, question): how much more likely is “yes, it answers” than “no”?"""
    yes, no, trust = tok("yes").input_ids[0], tok("no").input_ids[0], []
    for i in range(0, len(pairs), 24):
        x = tok([f"Passage: {s}\n\nQuestion: {q}\n\nDoes the passage answer the question? Answer "
                 "yes or no." for s, q in pairs[i:i + 24]], return_tensors="pt", padding=True)
        start = torch.zeros(len(x.input_ids), 1, dtype=torch.long)
        with torch.no_grad():
            first = model(**x, decoder_input_ids=start).logits[:, 0]
        trust += (first[:, yes] - first[:, no]).tolist()
    return trust

def plain(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()

def important(text):
    """The important words, cut after 5 letters, so that “vessel” and “vessels” are the same."""
    return {w[:5] for w in plain(text).split() if w not in SMALL}

def sections(notes):
    """A list of (title, [sentences])."""
    found = []
    for part in notes.split("# ")[1:]:
        title, text = part.split("\n", 1)
        found.append((title, re.split(r"(?<=[.!?])\s+", text.strip())))
    return found

def possible_answers(sentence):
    """Pieces of the sentence that somebody could ask for: numbers, names, terms."""
    # your code: re.findall with a pattern for each kind
    return []

def make_cards(notes, least=2.5):
    """Returns (cards, left). A card has a topic, question, answer and source (one sentence).
    left says how many questions were left after each check."""
    # your code
    return [], {}

def wrong_options(card, notes, rng):
    """Three wrong answers that look possible."""
    # your code
    return []

def add_options(cards, notes, rng):
    for card in cards:
        card["options"] = wrong_options(card, notes, rng) + [card["answer"]]
        rng.shuffle(card["options"])
    return cards

def problems(card, notes):
    """Everything that is wrong with a card, as a list of sentences. An empty list is good."""
    # your code
    return []

def review(card, right, today):
    """A copy of the card after an answer, with a new "box" and the date "due"."""
    # your code
    return dict(card)

def due(cards, today):
    """The cards for today. Cards without a date are new. The lowest box comes first."""
    # your code
    return []
```

```tests
found = possible_answers("In 1796, the English doctor Edward Jenner used cowpox to protect a boy.")
assert "Edward Jenner" in found and any("1796" in a for a in found), "find names and numbers"
assert any("chlorophyll" in a for a in possible_answers("It contains a substance called chlorophyll."))
assert not {"In", "The", "It"} & set(found + possible_answers("The heart is a muscle.")), "small words"

cards, left = make_cards(NOTES)
assert len(cards) >= 12, f"only {len(cards)} cards"
assert len({c["topic"] for c in cards}) >= 4, "the cards should cover several topics"
assert len({(c["topic"], c["answer"]) for c in cards}) == len(cards), "one card for each answer"
assert all(c["question"].endswith("?") for c in cards)
assert list(left.values()) == sorted(left.values(), reverse=True) and len(left) >= 3, "check in steps"
assert make_cards("# Nothing\nHere is nothing to ask for.")[0] == [], "notes without any answer"

add_options(cards, NOTES, random.Random(1))
bad = {c["question"]: problems(c, NOTES) for c in cards if problems(c, NOTES)}
assert not bad, f"these cards have problems: {bad}"
units = [[o.split()[-1] for o in c["options"]] for c in cards if re.match(r"[\d,]+ (days|hours)", c["answer"])]
assert units and all(len(set(u)) == 1 for u in units), "wrong numbers need the same unit"
good = cards[0]
for change in ({"source": "The heart is made of gold."}, {"answer": "potatoes"},
               {"options": good["options"][:3]}, {"options": [good["answer"]] * 4},
               {"question": f"Is it {good['answer']}?"}):
    assert problems(good | change, NOTES), f"nobody notices this change: {change}"

day = date(2027, 1, 1)
card, waits = good, []
for right in (True, True, True, False, True):
    card = review(card, right, day)
    waits.append((card["due"] - day).days)
assert waits == [1, 2, 4, 1, 2], f"waiting days should be 1, 2, 4, 1, 2 and not {waits}"
assert "box" not in good, "review returns a copy"
stack = [good, review(good, True, day), review(good, True, day - timedelta(days=3))]
assert len(due(stack, day)) == 2 and "due" not in due(stack, day)[0], "new cards and those that are due"
print(f"All tests passed. {left}")
print(f"{len(cards)} cards. Read each of them before you learn it!")
```

## Hints

::: hint Which patterns find good answers?
For numbers with a unit: `r"\b\d[\d,]*\d(?: (?:times|hours|days|years))?"`. For names of one or more words: `r"[A-Z][a-z’-]+(?: [A-Z][a-z’-]+)*"`. The first word of a sentence is also written with a capital letter, so remove small words such as “The”. For terms: `r"called (?:the |a )?([a-z ]+?)(?=[,.]| and)"`.
:::
::: hint How do I ask for a question?
This worked best for us: `Read the text and write a question whose answer is "27 days".` Then the topic, the sentence, and at the end `Question:`. Try your own versions, and count how many cards survive.
:::
::: hint How do I keep the best question for each answer?
Use a dictionary with the pair (topic, answer) as its key. Store the trust together with the question, and replace it only if a new one has more trust.
:::
::: hint How do I make wrong numbers?
Take the number and its unit apart with `re.match(r"[\d,]+", answer)`. For amounts, use a third, a half, twice and three times as much. For years, move a few decades. But 2070 is not a possible year for something that has already happened.
:::
::: solution One solution, once you have tried
```python One solution
import random
import re
from datetime import date, timedelta
from urllib.request import urlopen

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/notes.txt"
NOTES = urlopen(URL).read().decode()
NAME = "google/flan-t5-base"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(NAME).eval()
SMALL = set("a about all an and are around as at be by called can do does first for from had has have "
            "how if in into is it its long many month much name nobody of on or that the their then "
            "there these they this to was were what when where which who with without year "
            "one two three four five six seven eight nine ten".split())

def write(prompts, length, choices=1):
    """The model answers all prompts, 24 at a time. With choices=4, it gives its four best answers."""
    answers = []
    for i in range(0, len(prompts), 24):
        x = tok(prompts[i:i + 24], return_tensors="pt", padding=True)
        out = model.generate(**x, max_new_tokens=length, num_beams=choices,
                             num_return_sequences=choices, do_sample=False)
        answers += tok.batch_decode(out, skip_special_tokens=True)
    return [answers[i:i + choices] for i in range(0, len(answers), choices)]

def judge(pairs):
    """For each (sentence, question): how much more likely is “yes, it answers” than “no”?"""
    yes, no, trust = tok("yes").input_ids[0], tok("no").input_ids[0], []
    for i in range(0, len(pairs), 24):
        x = tok([f"Passage: {s}\n\nQuestion: {q}\n\nDoes the passage answer the question? Answer "
                 "yes or no." for s, q in pairs[i:i + 24]], return_tensors="pt", padding=True)
        start = torch.zeros(len(x.input_ids), 1, dtype=torch.long)
        with torch.no_grad():
            first = model(**x, decoder_input_ids=start).logits[:, 0]
        trust += (first[:, yes] - first[:, no]).tolist()
    return trust

def plain(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()

def important(text):
    """The important words, cut after 5 letters, so that “vessel” and “vessels” are the same."""
    return {w[:5] for w in plain(text).split() if w not in SMALL}

def sections(notes):
    """A list of (title, [sentences])."""
    found = []
    for part in notes.split("# ")[1:]:
        title, text = part.split("\n", 1)
        found.append((title, re.split(r"(?<=[.!?])\s+", text.strip())))
    return found

def possible_answers(sentence):
    """Numbers, names, and words after “called” or “measured in”."""
    found = re.findall(r"\b\d[\d,]*\d(?: (?:times|minutes|hours|days|years|BCE))?", sentence)
    for name in re.findall(r"[A-Z][a-z’-]+(?: [A-Z][a-z’-]+)*", sentence):
        found.append(" ".join(w for w in name.split() if w.lower() not in SMALL))
    found += re.findall(r"called (?:the |a )?([a-z ]+?)(?=[,.]| and)", sentence)
    found += re.findall(r"measured in ([a-z]+)", sentence)
    return [a for a in dict.fromkeys(found) if a]

def make_cards(notes, least=2.5):
    """Returns the cards, and how many questions were left after each check."""
    cases = [{"topic": title, "source": s, "answer": a, "text": " ".join(all_)}
             for title, all_ in sections(notes) for s in all_ for a in possible_answers(s)]
    asked = write([f"Read the text and write a question whose answer is \"{c['answer']}\".\n\n"
                   f"Topic: {c['topic']}\nText: {c['source']}\n\nQuestion:" for c in cases], 40, 4)
    tries = [c | {"question": q} for c, four in zip(cases, asked) for q in four]
    left = {"written": len(tries)}
    tries = [t for t in tries if t["question"].endswith("?")
             and plain(t["answer"]) not in plain(t["question"])
             and len(important(t["question"]) & important(t["source"])) >= 2]
    left["about the sentence"] = len(tries)
    back = write([f"Answer the question with the text.\n\nText: {t['text']}\n\nQuestion: "
                  f"{t['question']}\nAnswer:" for t in tries], 16)
    tries = [t for t, (said,) in zip(tries, back) if plain(said) == plain(t["answer"])]
    left["answered correctly"] = len(tries)
    best = {}
    for t, trust in zip(tries, judge([(t["source"], t["question"]) for t in tries])):
        key = (t["topic"], t["answer"])
        if trust > least and trust > best.get(key, (0,))[0]:
            best[key] = (trust, {k: t[k] for k in ("topic", "question", "answer", "source")})
    left["best one for each answer"] = len(best)
    return [card for _, card in best.values()], left

def wrong_options(card, notes, rng):
    """Three wrong answers that look possible."""
    number = re.match(r"[\d,]+", card["answer"])
    if number:  # the same unit, other numbers
        n, unit = int(number[0].replace(",", "")), card["answer"][number.end():]
        year = 1000 <= n <= 2100 and unit in ("", " BCE")
        others = [n - 120, n - 60, n - 25, n + 20] if year else [n // 3, n // 2, 2 * n, 3 * n]
        return [f"{m}{unit}" if year else f"{m:,}{unit}" for m in rng.sample(others, 3)]
    pool = [(title != card["topic"], rng.random(), a) for title, all_ in sections(notes)
            for s in all_ for a in possible_answers(s) if a[0].isupper() == card["answer"][0].isupper()
            and not a[0].isdigit() and plain(a) not in plain(card["source"] + card["question"])]
    return list(dict.fromkeys(a for _, _, a in sorted(pool)))[:3]  # the same topic comes first

def add_options(cards, notes, rng):
    for card in cards:
        card["options"] = wrong_options(card, notes, rng) + [card["answer"]]
        rng.shuffle(card["options"])
    return cards

def problems(card, notes):
    """Everything that is wrong with a card, as a list of sentences. An empty list is good."""
    found = []
    if card.get("source") not in [s for _, all_ in sections(notes) for s in all_]:
        found.append("the source is not a sentence of the notes")
    if plain(card["answer"]) not in plain(card.get("source", "")):
        found.append("the answer is not in the source")
    if plain(card["answer"]) in plain(card["question"]):
        found.append("the question gives the answer away")
    if len(card["options"]) != 4 or len({plain(o) for o in card["options"]}) != 4:
        found.append("there must be four different options")
    if card["options"].count(card["answer"]) != 1:
        found.append("the right answer must be there exactly once")
    return found

def review(card, right, today):
    """After an answer: into the next box, or back to the first one."""
    box = min(card.get("box", 0) + 1, 6) if right else 1
    return card | {"box": box, "due": today + timedelta(days=2 ** (box - 1))}

def due(cards, today):
    return sorted((c for c in cards if c.get("due", today) <= today), key=lambda c: c.get("box", 0))

cards, left = make_cards(NOTES)
for step, number in left.items():
    print(f"{number:4}  {step}")
add_options(cards, NOTES, random.Random(0))
print(f"\n{sum(not problems(c, NOTES) for c in cards)} of {len(cards)} cards have no problem\n")
for card in cards:
    print(f"{card['question']}\n   {card['answer']}  [{card['topic']}]")

print()
for card in (c for c in cards if c["answer"] in ("Jupiter", "27 days")):
    print(card["question"])
    for letter, option in zip("ABCD", card["options"]):
        print(f"   {letter}  {option}")
    print(f"   Source: “{card['source']}”")

card, day, days = cards[0], date(2027, 1, 1), []
for right in (True, True, True, False, True, True):
    card = review(card, right, day)
    days.append(f"{day:%d %b} {'✓' if right else '✗'}")
    day = card["due"]
print("\nWhen it comes back:", ", ".join(days), "...")
```

```output
 220  written
  97  about the sentence
  61  answered correctly
  18  best one for each answer

18 of 18 cards have no problem

What are the vessels that lead away from the heart called?
   arteries  [The heart]
What are the vessels that lead back to the heart?
   veins  [The heart]
What is left over and goes back in the air?
   Oxygen  [Photosynthesis]
What is the closest planet to the Sun?
   Mercury  [The solar system]
What is the largest planet in the Solar System?
   Jupiter  [The solar system]
How long does it take Earth to turn around itself?
   24 hours  [The solar system]
How long does it take the Earth to turn around the Sun?
   365 days  [The solar system]
How long does it take the Moon to go around the Earth?
   27 days  [The solar system]
What ocean does the land heat up faster than the sea in summer?
   Indian Ocean  [The monsoon]
What year did most people leave cities?
   1900 BCE  [The Indus cities]
What conducts electricity well?
   Copper  [Electric current]
In what year did Edward Jenner use cowpox to protect a boy from smallpox?
   1796  [Vaccines]
What country was Edward Jenner from?
   English  [Vaccines]
Who used cowpox to protect a boy from smallpox in 1796?
   Edward Jenner  [Vaccines]
What language does the word vaccine come from?
   Latin  [Vaccines]
In what year did the World Health Organization declare that smallpox had disappeared from the world?
   1980  [Vaccines]
What organization declared that smallpox had disappeared from the world in 1980?
   World Health Organization  [Vaccines]
What type of people like to offer more when the price is high?
   Sellers  [Supply and demand]

What is the largest planet in the Solar System?
   A  Earth
   B  Jupiter
   C  Sun
   D  Mercury
   Source: “Jupiter is the largest planet.”
How long does it take the Moon to go around the Earth?
   A  27 days
   B  54 days
   C  13 days
   D  81 days
   Source: “The Moon goes around the Earth in about 27 days.”

When it comes back: 01 Jan ✓, 02 Jan ✓, 04 Jan ✓, 08 Jan ✗, 09 Jan ✓, 11 Jan ✓ ...
```
:::

From 220 questions, 18 remain. We read all of them. Sixteen are good. Two are not: the question about the ocean is confusing, and “What country was Edward Jenner from?” cannot be answered with “English”. All three checks have let them pass. Two bad cards out of 18 are still too many for somebody who trusts blindly, and few enough for somebody who reads them once and deletes two.

## Common mistakes

- **Learning the cards without reading them first.** The program is a hard-working assistant, not a teacher.
- **Asking the model for everything at once**: “Make a quiz with four options in JSON.” A small model fails, and with a large one you cannot see which part went wrong. Small steps can be checked.
- **Silly wrong options.** If three of four options are impossible, you learn to guess, not to know.
- **All reviews on one day.** Ten times today is worth much less than five times in two weeks.

## Take it further

- Add cards with a gap: “The Moon goes around the Earth in about ____.” They are never wrong, because the sentence is yours. Use them for all answers for which no question survived.
- Save the cards with `json` and write a small loop that asks what is due today. Escape nothing, trust nothing: check every loaded card with `problems`.
- Keep a list of your own answers. Which cards do you forget again and again? They are usually badly written. Improve them.
- Let the assistant explain a wrong answer, but only by showing the source.
- Read how others do it: [Synthetic QA Corpora Generation with Roundtrip Consistency](https://arxiv.org/abs/1906.05416) (Alberti and others, 2019) describes the check “there and back”, and a [review of 317 experiments](https://pubmed.ncbi.nlm.nih.gov/16719566/) (Cepeda and others, 2006) shows how much it helps to spread learning over time.
