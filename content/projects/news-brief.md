## The problem

A language model was asked to summarize a short news report in one sentence. The report is about a night of heavy rain. All 14 schools stay closed, 60 cellars are pumped dry, nobody was hurt. This is what the model wrote:

```text Written by a real model
A fire broke out in a village in the northern Indian state of
Marlepur, killing at least 14 people.
```

The sentence sounds like news. Nearly everything in it is invented. You build a program that summarizes the news of a week without letting such sentences through. And it does something that no single newspaper does: it tells you where the papers disagree.

## What you need

[Search by words and by meaning](#/learn/semantic-search) for the arrows of words, [Prompts and answers in a fixed form](#/learn/prompting), and [Grading a machine that writes](#/learn/evaluating-answers). About four hours. The model is Flan-T5 Base, about 1 GB at the first run. No graphics card is needed.

## The data

[reports.json](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/reports.json) has two parts.

- **14 reports** from four newspapers about five events in one week. The town of Marlepur, the papers and the people are invented, so that you can check everything in the file itself. In three of the events, one paper gives another number than the others.
- **52 summaries** that Flan-T5 Base really wrote about these reports, with three different requests. We read all of them and marked those in which something does not stand in the reports. Three sentences about which one can argue were left out.

## What you will have at the end

A brief of the week with its sources, in which every important word comes from a report:

```text A real item from the brief
2. 118 millimetres of rain fell on Marlepur on Tuesday night, more than in any
   night since 1998. All 14 schools are closed until Thursday, and buses do not
   run through the market street. The weather office expects more rain at the
   weekend, but much less than this time.
   (Marlepur Courier, River Post, Valley News)
   The papers disagree: 14 schools or 12 schools
```

## Step by step

1. **Look at the summaries first.** For each of the three requests, count how many summaries are wrong. This table is the most important result of the whole project.
2. **Bring words into one form.** “Opens” and “opened” should count as the same word, “two” as 2. Small words such as “the” are dropped.
3. **Which reports belong together?** Turn each report into an arrow of rare words, compare all pairs, and join reports that are alike. Nobody tells your program that there are five events.
4. **Find invented words.** Which important words of a summary stand in none of the reports? Test your check on the 52 summaries: how many of the 20 wrong ones does it catch, and how often does it complain about a good one?
5. **Find contradictions.** Collect every number together with the word behind it: 48 crore, 14 schools, 2 hours. If the same word has two numbers, show both. Do not decide who is right.
6. **Have a way out.** If a summary fails the check, copy the sentence that the reports share most. A copied sentence can be boring, but it cannot be invented.
7. **Put it together**, and test it with a model that always lies. Your brief must survive that.

::: check “Summarize the news in one sentence” goes wrong much more often than “Write highlights for this article”. It is the same model. What could be the reason?
The wording reminds the model of the examples from which it learned. In one of its training collections, called XSum, the “summary” is the first sentence of a news article, cut off from the rest. Researchers found that three of four of these sentences contain something that the rest does not mention. So the model has learned that a one-sentence summary *should* add facts. In another collection, the highlights are mostly copied from the article.
:::

## The mathematics

**How alike are two reports?** Each word gets a weight, large if it occurs often in this report and rarely in the others. This is [[tf-idf|TF-IDF]]. Then we take the cosine of the two arrows:

$$
v_w = n_w \cdot \ln \frac{N}{N_w} \qquad\qquad \cos(a, b) = \frac{\sum_w a_w b_w}{|a|\,|b|}
$$

::: symbols
$n_w$ | n w | how often the word $w$ stands in this report
$N$ | N | the number of reports, here 14
$N_w$ | N w | how many reports contain the word. If all do, $\ln 1 = 0$: it says nothing
$a_w, b_w$ | a w, b w | the weights of the same word in two reports
:::

In our data, reports about different events reach at most 0.12. Within one event, each report has a partner with 0.24 or more. A limit of 0.15 lies safely between them.

**How good is the check?** The two numbers from [Four ways an answer can end](#/learn/precision-and-recall): recall is the share of the wrong summaries that it catches, precision is the share of its alarms that are right.

$$
\text{recall} = \frac{19}{20} = 95\% \qquad\qquad \text{precision} = \frac{19}{19 + 4} = 83\%
$$

Here a false alarm costs little, because the program then copies a sentence. A missed invention would be printed. So recall matters more.

## Starter code

The requests to the model and the lists of small words are finished.

```starter
import json
import re
from collections import Counter
from math import log, sqrt
from urllib.request import urlopen

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/reports.json"
BOX = json.load(urlopen(URL))
NAME = "google/flan-t5-base"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(NAME).eval()
SMALL = set("a an and are as at be been by can did do for from had has have he her his if in "
            "into is it its more no not of on or she so than that the their them then there "
            "they this to was were when which who will with".split())
DIGITS = {word: str(n) for n, word in enumerate("zero one two three four five six seven eight "
                                                "nine ten eleven twelve".split())}

REQUESTS = {"one sentence": "Summarize the news in one sentence.\n\n{}\n\nSummary:",
            "headline": "Article: {}\n\nWrite a headline for the article above.",
            "highlights": "Write highlights for this article:\n\n{}"}

def ask(prompt, length=80):
    x = tok(prompt, return_tensors="pt")
    out = model.generate(**x, max_new_tokens=length, num_beams=4, no_repeat_ngram_size=3)
    return tok.decode(out[0], skip_special_tokens=True)

def words(text):
    """The important words in the same form: "opens" and "opened" become equal, "two" becomes 2."""
    # your code
    return text.split()

def group(reports, least=0.15):
    """Lists of places in the list: reports about the same event belong together.
    The event with the most reports comes first."""
    # your code
    return [[i] for i in range(len(reports))]

def new_words(summary, reports):
    """The important words of the summary that stand in none of the reports."""
    # your code
    return []

def disagreements(reports):
    """{unit: {number: [papers]}} for units with more than one number, such as "schools"."""
    # your code
    return {}

def main_sentence(reports):
    """The sentence that shares most of its words with the other reports, copied word by word."""
    # your code
    return ""

def brief(reports, request=REQUESTS["highlights"]):
    """One dictionary for each event: text, copied (True or False), papers, differ."""
    # your code: ask the model, check its text, and copy a sentence if the check fails
    return []
```

```tests
assert words("Two schools opened") == words("2 school opens"), "bring words into the same form"
assert not set(words("The mayor of the town")) & {"the", "of"}, "small words say nothing"

events, sentences = {}, {}
for i, r in enumerate(BOX["reports"]):
    events.setdefault(r["event"], []).append(i)
found = group(BOX["reports"])
assert sorted(found) == sorted(events.values()), f"these groups are not the five events: {found}"
assert [len(g) for g in found] == [3, 3, 3, 3, 2], "the largest group first"
reports = {event: [BOX["reports"][i] for i in places] for event, places in events.items()}

caught = false = 0
for s in BOX["summaries"]:
    odd = bool(new_words(s["text"], reports[s["event"]]))
    caught += odd and not s["true"]
    false += odd and s["true"]
print(f"caught {caught} of 20 wrong summaries, {false} false alarms in 32 good ones")
assert caught >= 17 and false <= 8, "look at the ones that you miss"

assert set(disagreements(reports["bridge"])) == {"crore"}, disagreements(reports["bridge"])
assert disagreements(reports["rain"])["schools"]["12"] == ["Valley News"], "who says 12 schools?"
assert "hours" in disagreements(reports["power"]), "two hours or four hours?"
assert disagreements(reports["cup"]) == {} == disagreements(reports["library"]), "no contradiction"
assert any(main_sentence(reports["rain"]) in r["text"] for r in reports["rain"]), "copy, word by word"

items = brief(BOX["reports"])
assert len(items) == 5 and sum(not item["copied"] for item in items) >= 3, "let the model write"
for item, places in zip(items, found):
    same = [BOX["reports"][i] for i in places]
    assert item["copied"] or not new_words(item["text"], same), f"invented: {item['text']}"
    assert item["papers"] == [r["paper"] for r in same] and item["differ"] == disagreements(same)
ask = lambda prompt, length=80: "A fire has killed 14 people in Karnataka."  # a model that lies
assert all(item["copied"] and "fire has" not in item["text"] for item in brief(BOX["reports"]))
print("All tests passed")
```

## Hints

::: hint How do I bring words into one form?
Find words and numbers with `re.findall(r"\d[\d,]*|[a-z]+", text.lower())`. Remove the endings *ing*, *ed*, *es* and *s*, and keep only the first four letters. That is crude, and sometimes it joins words that do not belong together. For this job it is good enough.
:::
::: hint How do I join reports into groups?
Go through the reports one by one. Find all groups that already contain a report that is alike. Remove these groups from the list, join them with the new report, and put the result back.
:::
::: hint How do I find “14 schools” and “12 schools”?
First turn number words into digits. Then `re.findall(r"([\d,]*\d) ([a-z]+)", text)` gives pairs of a number and the next word. Skip pairs in which the second word is small, as in “3 to 2”.
:::
::: hint Which sentence do the reports share most?
For each sentence, count how many of its important words also stand in the *other* reports of the same event, and divide by the number of its words. Without dividing, the longest sentence always wins.
:::
::: solution One solution, once you have tried
```python One solution
import json
import re
from collections import Counter
from math import log, sqrt
from urllib.request import urlopen

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/reports.json"
BOX = json.load(urlopen(URL))
NAME = "google/flan-t5-base"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(NAME).eval()
SMALL = set("a an and are as at be been by can did do for from had has have he her his if in "
            "into is it its more no not of on or she so than that the their them then there "
            "they this to was were when which who will with".split())
DIGITS = {word: str(n) for n, word in enumerate("zero one two three four five six seven eight "
                                                "nine ten eleven twelve".split())}

REQUESTS = {"one sentence": "Summarize the news in one sentence.\n\n{}\n\nSummary:",
            "headline": "Article: {}\n\nWrite a headline for the article above.",
            "highlights": "Write highlights for this article:\n\n{}"}

def ask(prompt, length=80):
    x = tok(prompt, return_tensors="pt")
    out = model.generate(**x, max_new_tokens=length, num_beams=4, no_repeat_ngram_size=3)
    return tok.decode(out[0], skip_special_tokens=True)

def words(text):
    """The important words, shortened: opens and opened become open, two becomes 2."""
    found = re.findall(r"\d[\d,]*|[a-z]+", re.sub(r"[’']s\b", "", text.lower()))
    found = [DIGITS.get(w, w).replace(",", "") for w in found if w not in SMALL]
    return [w if w[0].isdigit() else re.sub(r"(ing|ed|es|s)$", "", w)[:4] or w for w in found]

def group(reports, least=0.15):
    bags = [Counter(words(f"{r['title']} {r['text']}")) for r in reports]
    common = Counter(w for bag in bags for w in bag)
    arrows = [{w: n * log(len(bags) / common[w]) for w, n in bag.items()} for bag in bags]
    size = [sqrt(sum(v * v for v in a.values())) for a in arrows]
    def alike(i, j):
        return sum(v * arrows[j].get(w, 0) for w, v in arrows[i].items()) / size[i] / size[j]
    groups = []
    for i in range(len(reports)):
        near = [g for g in groups if any(alike(i, j) > least for j in g)]
        groups = [g for g in groups if g not in near] + [sorted(sum(near, []) + [i])]
    return sorted(groups, key=lambda g: (-len(g), g))

def new_words(summary, reports):
    known = {w for r in reports for w in words(f"{r['title']} {r['text']}")}
    return [w for w in words(summary) if w not in known]

def disagreements(reports):
    said = {}
    for r in reports:
        text = " ".join(DIGITS.get(w, w) for w in re.findall(r"[\d,]*\d|[a-z]+", r["text"].lower()))
        for number, unit in re.findall(r"([\d,]*\d) ([a-z]+)", text):
            if unit not in SMALL:
                said.setdefault(unit, {}).setdefault(number, []).append(r["paper"])
    return {unit: numbers for unit, numbers in said.items() if len(numbers) > 1}

def main_sentence(reports):
    """The sentence that shares most of its words with the other reports, copied word by word."""
    def support(sentence, home):
        mine, others = set(words(sentence)), [r for r in reports if r is not home]
        return sum(len(mine & set(words(r["text"]))) for r in others) / len(mine)
    every = [(s, r) for r in reports for s in re.split(r"(?<=[.!?])\s+", r["text"])]
    return max(every, key=lambda e: support(*e))[0]

def brief(reports, request=REQUESTS["highlights"]):
    items = []
    for places in group(reports):
        same = [reports[i] for i in places]
        text = ask(request.format(" ".join(r["text"] for r in same)))
        copied = bool(new_words(text, same))
        items.append({"text": main_sentence(same) if copied else text, "copied": copied,
                      "papers": [r["paper"] for r in same], "differ": disagreements(same)})
    return items

events = {}
for r in BOX["reports"]:
    events.setdefault(r["event"], []).append(r)
print("asked for      summaries  wrong")
for asked in REQUESTS:
    rows = [s for s in BOX["summaries"] if s["asked"] == asked]
    print(f"{asked:14}{len(rows):10}{sum(not s['true'] for s in rows):7}")

def names(summary, reports):
    text = " ".join(r["text"] for r in reports)
    return [w for w in re.findall(r"(?<=\s)[A-Z][a-z]+|\d[\d,]*", summary) if w not in text]

print("\nlook at              caught of 20  false alarms of 32")
for name, check in [("names and numbers", names), ("all important words", new_words)]:
    odd = [(s["true"], bool(check(s["text"], events[s["event"]]))) for s in BOX["summaries"]]
    print(f"{name:20}{odd.count((False, True)):13}{odd.count((True, True)):20}")
print("\nNot caught:", *[s["text"] for s in BOX["summaries"]
                         if not s["true"] and not new_words(s["text"], events[s["event"]])])

for asked in ("one sentence", "highlights"):
    items = brief(BOX["reports"], REQUESTS[asked])
    print(f"\nAsked for {asked}: {sum(i['copied'] for i in items)} of {len(items)} texts were rejected")
print("\nMARLEPUR THIS WEEK")
for number, item in enumerate(items, 1):
    print(f"\n{number}. {item['text']}\n   ({', '.join(item['papers'])})")
    for unit, values in item["differ"].items():
        print("   The papers disagree:", " or ".join(f"{v} {unit}" for v in values))
```

```output
asked for      summaries  wrong
one sentence          17     11
headline              16      9
highlights            19      0

look at              caught of 20  false alarms of 32
names and numbers              16                   1
all important words            19                   4

Not caught: Dornagar wins district cup final

Asked for one sentence: 2 of 5 texts were rejected

Asked for highlights: 0 of 5 texts were rejected

MARLEPUR THIS WEEK

1. The new bridge is 340 metres long and has two lanes for cars and a path for cyclists. The work took three years and cost 48 crore rupees. Until now, people from the eastern part of the town had to take the ferry or drive 22 kilometres to the next bridge.
   (Marlepur Courier, The Daily Lantern, Valley News)
   The papers disagree: 48 crore or 52 crore

2. 118 millimetres of rain fell on Marlepur on Tuesday night, more than in any night since 1998. All 14 schools are closed until Thursday, and buses do not run through the market street. The weather office expects more rain at the weekend, but much less than this time.
   (Marlepur Courier, River Post, Valley News)
   The papers disagree: 14 schools or 12 schools

3. A fallen tree has caused a power cut in the north of Marlepur. Trains stopped for 40 minutes, because the signals had failed. The power company wants to cut the trees along its lines in January.
   (The Daily Lantern, Marlepur Courier, River Post)
   The papers disagree: 2 hours or 4 hours

4. The women's football team of Marlepur won the district cup for the first time. It beat Dornagar 3 to 2 in the final on Sunday. The team will show its cup in the town hall on Friday.
   (The Daily Lantern, River Post, Valley News)

5. Marlepur town library opens again on Saturday after 14 months of building work. It has 20,000 books, 45 places for reading and a room for children. The library card is free for everybody under 18.
   (Marlepur Courier, Valley News)
```
:::

Look at the first table again. The same small model writes 11 wrong summaries of 17 with one request, and none of 19 with another. Before you look for a better model, try another question.

And one mistake slips through: “Dornagar wins district cup final”. Every single word stands in the reports. Only the winner is the wrong one. A check of words cannot see this. It needs a judge that understands the sentence, or a person.

## Common mistakes

- **Reading only the summaries that sound strange.** Invented sentences are usually the ones that sound best.
- **Deciding for the reader.** When two papers give different numbers, a program that silently picks one hides the most interesting fact.
- **Checking only names and numbers.** That catches 16 of the 20. “Hundreds of homes” instead of 9,000 gets through.
- **Using real articles without thinking about rights.** You may analyse them for yourself. Publishing copied sentences is another matter, so ask before you do that.

## Take it further

- Add a judge from [Grading a machine that writes](#/learn/evaluating-answers): give it the reports and the summary, and ask whether everything is supported. Does it notice the wrong winner?
- Give every sentence of the brief its own source, like a footnote.
- Which event is the most important one? The number of papers is a first idea. Find a better one.
- Try it on three real reports about the same event from your region. How often do they disagree?
- Read [On Faithfulness and Factuality in Abstractive Summarization](https://arxiv.org/abs/2005.00661) (Maynez and others, 2020). In its second table, look at the row “Gold”. It stands for the summaries that were written by people, and it surprises nearly everybody.
