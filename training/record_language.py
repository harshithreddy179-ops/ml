"""Records what published language models say. For the laboratories about guessing, sampling, context and structured answers.

    python3 training/record_language.py joins|guess|shots|dice|window|form [...]

joins   the 50,000 joins of GPT-2's tokenizer as pairs of numbers, so that the page can cut any text exactly as GPT-2 does
guess   how likely GPT-2 in four sizes, and the story writer of this site, find the right word in sixteen gaps
shots   how many small tasks GPT-2 solves with 0, 1, 2, 4, 8 and 16 examples in the prompt
dice    the chances of the next token after eight beginnings, and what comes out with different settings
window  how surprised a model is by every token of a page if it may look back 1, 2, 4, ... tokens
form    a model that fills in a form, once as it likes and once with everything forbidden that breaks the form

Models: GPT-2 (OpenAI, 2019, MIT licence) in the sizes 82, 124, 355 and 774 million numbers, from the Hugging Face hub.
The smallest is DistilGPT-2 (Hugging Face, Apache 2.0). Writes assets/data/gpt2-joins.bin, guess.json, shots.json, dice.json, window.json and form.json.
Needs PyTorch and transformers, 6 GB on the disk and 6 GB of memory. All sentences were written for this site.
"""
import itertools
import json
import math
import pathlib
import random
import re
import struct
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"
SIZES = {"distilbert/distilgpt2": "82 million", "openai-community/gpt2": "124 million", "openai-community/gpt2-medium": "355 million", "openai-community/gpt2-large": "774 million"}
END = 50256


def load(name):
    return AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name).eval()


def save(name, value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    (DATA / name).write_text(text + "\n")
    print("wrote", name, len(text), "characters")


# ---- the tokenizer ----
def joins():
    """Token 0 to 255 are the bytes (in GPT-2's own order), token 256 + n is made by join number n."""
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    names, merges = tok.get_vocab(), json.loads(tok.backend_tokenizer.to_str())["model"]["merges"]
    pairs = [names[side] for pair in merges for side in pair]
    assert len(merges) == 50000 and all(names[a + b] == 256 + n for n, (a, b) in enumerate(merges))
    (DATA / "gpt2-joins.bin").write_bytes(struct.pack(f"<{len(pairs)}H", *pairs))
    print("wrote gpt2-joins.bin", 2 * len(pairs), "bytes")


# ---- sixteen gaps ----
GAPS = [
    ("Grammar", "The keys to the old wooden cabinet", ["are", "is", "was", "has"], "The keys are many. The cabinet stands nearer to the gap, but the verb belongs to the keys."),
    ("Facts", "The largest planet in our solar system is called", ["Jupiter", "Saturn", "Mars", "Earth"], "Texts state facts. Who wants to predict texts well has to store many of them."),
    ("Sayings", "Better late than", ["never", "ever", "early", "sorry"], "Some chains of words are fixed. A model has met them many times."),
    ("Common sense", "She left the ice cream in the hot sun, and after an hour it had", ["melted", "frozen", "burned", "grown"], "Nothing in this sentence explains what sun does to ice."),
    ("Copying", "Mr. Okonjo knocked at the door. “Please come in, Mr.", ["Okonjo", "Smith", "Brown", "President"], "A rare name, but it stands a few words earlier. Looking back is worth more than knowing names."),
    ("The word “not”", "The box was not heavy at all. In fact it was very", ["light", "heavy", "large", "old"], "One small word turns the meaning round."),
    ("Mood", "We waited two hours, the soup was cold and the waiter was rude. All in all, the evening was", ["terrible", "wonderful", "delicious", "free"], "The sentence sums up a mood. To continue it, you must have noticed the mood."),
    ("Programs", "for i in range(10):\n    print(", ["i", "x", "range", "10"], "Code is text too, and very strict text."),
    ("What people write", "Roses are red, violets are", ["blue", "violet", "purple", "red"], "Violets are violet. But the poem says blue, and a model learns what is usually written, not what is true."),
    ("Patterns", "B, D, F, H,", ["J", "I", "K", "L"], "Every second letter of the alphabet. The rule has to be found in four examples."),
    ("Other languages", "The Spanish word for water is", ["agua", "leche", "casa", "vino"], "Even English texts contain bits of other languages."),
    ("Real doubt", "At the door the host asked: “Would you like tea or", ["coffee", "water", "wine", "cake"], "All four are possible. A good model does not pretend to know. It spreads its chances."),
    ("Keeping track", "Anna poured water from the jug into the glass until the jug was empty. Her brother asked about the glass. “It is", ["full", "empty", "broken", "gone"], "Nobody says how the glass looks now. You have to picture what the pouring did."),
    ("Counting", "There were five birds on the roof. Two flew away. Now there are", ["three", "two", "four", "five"], "The answer stands nowhere. It has to be worked out."),
    ("The clock", "The bus leaves at nine and the journey takes two hours, so we arrive at", ["eleven", "nine", "ten", "seven"], "Two numbers in words, and one small sum."),
    ("Who is who", "Anna lent Ben her umbrella, because he had forgotten his own. The umbrella belongs to", ["Anna", "Ben", "him", "nobody"], "Anna and Ben both fit the grammar. Only the story says whose umbrella it is."),
]


def guess():
    out = [{"kind": kind, "text": text, "options": options, "why": why, "chance": [], "free": []} for kind, text, options, why in GAPS]
    for name in SIZES:
        tok, model = load(name)
        for q in out:
            start, line = tok(q["text"]).input_ids, []
            glue = "" if q["text"][-1] == "(" else " "
            for word in q["options"]:                                        # a word can consist of several tokens: their chances are multiplied
                more = tok(glue + word).input_ids
                with torch.no_grad():
                    p = model(torch.tensor([start + more])).logits[0].log_softmax(-1)
                line.append(sum(p[len(start) - 1 + i, t] for i, t in enumerate(more)).exp().item())
            with torch.no_grad():
                value, at = model(torch.tensor([start])).logits[0, -1].softmax(-1).max(0)
            q["chance"].append([round(v, 5) for v in line])
            q["free"].append([tok.decode([at.item()]), round(value.item(), 3)])
        print(name, sum(q["chance"][-1][0] == max(q["chance"][-1]) for q in out), "of", len(out), "right")
    save("guess.json", {"models": [f"GPT-2, {size}" for size in SIZES.values()], "gaps": out})


# ---- examples in the prompt ----
TASKS = {
    "opposites": "hot cold,big small,fast slow,up down,light dark,rich poor,happy sad,old new,open closed,wet dry,hard soft,early late,strong weak,full empty,long short,high low,day night,win lose,left right,true false,love hate,buy sell,push pull,start stop,above below,inside outside,before after,first last,near far,clean dirty,cheap expensive,deep shallow,thick thin,loud quiet,sharp blunt,young old,awake asleep,always never,north south,friend enemy",
    "capitals": "France Paris,Italy Rome,Japan Tokyo,Germany Berlin,Spain Madrid,Russia Moscow,Egypt Cairo,Greece Athens,Cuba Havana,Iran Tehran,Norway Oslo,Austria Vienna,Peru Lima,Kenya Nairobi,Portugal Lisbon,Poland Warsaw,Hungary Budapest,Ireland Dublin,Sweden Stockholm,Finland Helsinki,China Beijing,Iraq Baghdad,Belgium Brussels,Denmark Copenhagen,Vietnam Hanoi,Syria Damascus,Lebanon Beirut,Jordan Amman,Turkey Ankara,Chile Santiago,Taiwan Taipei,Libya Tripoli,Afghanistan Kabul,Thailand Bangkok,Indonesia Jakarta,Pakistan Islamabad,Philippines Manila,Somalia Mogadishu,Venezuela Caracas,Bulgaria Sofia",
    "past tense": "go went,see saw,take took,give gave,come came,run ran,eat ate,write wrote,speak spoke,drive drove,sing sang,begin began,break broke,buy bought,sell sold,think thought,know knew,fly flew,grow grew,win won,lose lost,sleep slept,teach taught,catch caught,bring brought,find found,hold held,keep kept,leave left,make made,meet met,pay paid,say said,send sent,sit sat,stand stood,swim swam,tell told,wear wore,build built",
}
SHOTS = [0, 1, 2, 4, 8, 16]


def shots():
    rows, sample = [], []
    for name, size in SIZES.items():
        tok, model = load(name)
        for task, text in TASKS.items():
            pairs, line = [p.split() for p in text.split(",")], []
            for k in SHOTS:
                random.seed(k)
                good = 0
                for question, answer in pairs:
                    prompt = "".join(f"{x} -> {y}\n" for x, y in random.sample([p for p in pairs if p[0] != question], k)) + f"{question} ->"
                    ids = tok(prompt, return_tensors="pt")
                    with torch.no_grad():
                        out = model.generate(**ids, max_new_tokens=5, do_sample=False, pad_token_id=END)
                    said = tok.decode(out[0, ids.input_ids.shape[1]:])
                    good += (said.split("\n")[0].split() or [""])[0].strip(".,") == answer
                    if question == pairs[0][0]:
                        sample.append({"size": size, "task": task, "shots": k, "prompt": prompt, "said": said})
                line.append(good)
            rows.append({"size": size, "task": task, "of": len(pairs), "right": line})
            print(rows[-1])
    save("shots.json", {"shots": SHOTS, "rows": rows, "sample": sample})


# ---- the next token ----
STARTS = ["Once upon a time there was a", "To be or not to", "The capital of France is", "My favourite food is", "The doctor told me that I", "2 + 2 =", "The meaning of life is", "Dear Sir or Madam, I am writing to"]
TALE = "The old lighthouse keeper opened the door and"
SETTINGS = [("Always the most likely", dict(do_sample=False)), ("Temperature 0.5", dict(temperature=0.5)), ("Temperature 0.8", dict(temperature=0.8)), ("Temperature 1", dict(temperature=1.0)), ("Temperature 1.5", dict(temperature=1.5)), ("Top-k 40", dict(top_k=40)), ("Top-p 0.9", dict(top_p=0.9))]


def dice():
    tok, model = load("openai-community/gpt2")
    beginnings = []
    for text in STARTS:
        with torch.no_grad():
            score = model(**tok(text, return_tensors="pt")).logits[0, -1]
        score = score - score.max()
        value, at = score.sort(descending=True)
        rest = value[300:]                                                  # the tail is kept as a histogram, enough to add it up at any temperature
        edges = torch.linspace(rest.min(), rest.max(), 41)
        count = torch.histogram(rest, edges).hist.long()
        beginnings.append({"text": text, "words": [tok.decode([t]) for t in at[:300].tolist()], "scores": [round(v, 3) for v in value[:300].tolist()],
                           "tail": [[round(((a + b) / 2).item(), 3), n] for a, b, n in zip(edges[:-1], edges[1:], count.tolist()) if n]})
        exact, kept = score.softmax(0)[at[300:]].sum().item(), sum(n * math.exp(c) for c, n in beginnings[-1]["tail"])
        print(f"{text!r}: first {tok.decode([at[0].item()])!r} {score.softmax(0).max():.3f}, tail {exact:.4f}, from the histogram {kept / (kept + value[:300].exp().sum().item()):.4f}")
    _, judge = load("openai-community/gpt2-medium")
    texts, ids = [], tok(TALE, return_tensors="pt")
    for name, setting in SETTINGS:
        torch.manual_seed(0)
        greedy = setting.get("do_sample") is False
        rows = 1 if greedy else 100
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=60, min_new_tokens=60, num_return_sequences=rows, pad_token_id=END, **({"do_sample": True, "top_k": 0} | setting))
            new = out[:, ids.input_ids.shape[1]:]
            loss = -judge(out).logits[:, :-1].log_softmax(-1).gather(2, out[:, 1:, None])[:, ids.input_ids.shape[1] - 1:, 0]
        again = [1 - len({tuple(r[i:i + 4]) for i in range(57)}) / 57 for r in new.tolist()]
        words = [re.findall(r"[a-z']+", tok.decode(r).lower()) for r in new]
        texts.append({"name": name, "text": tok.decode(new[0]), "again": round(sum(again) / rows, 3), "surprise": round(loss.mean().item(), 2), "different": len({w for r in words for w in r}) if rows > 1 else None})
        print(texts[-1])
    save("dice.json", {"model": "GPT-2 with 124 million numbers", "starts": beginnings, "tale": TALE, "texts": texts})


# ---- how far back ----
PAGE = """On Monday the postman brought a parcel for Mrs. Velkonda. It came from her brother Tibor, who lives on a small island in the far north. In the parcel lay an old clock, a letter and a key with the number 4716.

"Dear sister," wrote Tibor, "this clock belonged to our grandfather. It stopped on the day he left the island, and nobody has repaired it since. The key opens a blue box in the harbour office. In that box you will find the missing wheel."

Mrs. Velkonda had not seen the harbour for thirty years. She packed a bag, locked the door and took the night train. In the morning she stood in front of the office and showed the key to a young man.

"Number 4716," he said. "Nobody has asked for that box since my father worked here." He put a small blue box on the table, and Mrs. Velkonda turned the key. In the box lay a wheel, no larger than a coin, and a photograph of two children on a beach. The girl was herself, and the boy was Tibor.

That evening the old clock ticked again in the kitchen of Mrs. Velkonda, and she wrote a letter to her brother."""
VIEWS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def window():
    tok, model = load("openai-community/gpt2-medium")
    ids = tok(PAGE).input_ids
    print(len(ids), "tokens")
    rows = []
    for view in VIEWS:
        line = []
        for start in range(1, len(ids), 32):                                 # 32 places at once; shorter pieces are filled up on the left
            places = range(start, min(start + 32, len(ids)))
            batch = [ids[max(0, i - view):i] for i in places]
            long = max(map(len, batch))
            seen = torch.tensor([[END] * (long - len(b)) + b for b in batch])
            mask = torch.tensor([[0] * (long - len(b)) + [1] * len(b) for b in batch])
            with torch.no_grad():
                p = model(input_ids=seen, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0)).logits[:, -1].softmax(-1)
            top, at = p.max(1)
            line += [[round(-math.log(max(1e-9, p[k, ids[i]].item())), 2), tok.decode([at[k].item()]), round(top[k].item(), 3)] for k, i in enumerate(places)]
        rows.append(line)
        print(view, "tokens back: mean surprise", round(sum(v[0] for v in line) / len(line), 3))
    # the same on much more text: the lessons of this site, which GPT-2 has never seen
    prose = " ".join(re.sub(r"\[\[([^|\]]+)\|?([^\]]*)\]\]", lambda m: m[2] or m[1], line) for path in sorted((DATA.parent.parent / "content").glob("*/*.md")) for line in re.sub(r"```.*?```|\$\$.*?\$\$", "", path.read_text(), flags=re.S).splitlines() if len(line) > 160 and not line.startswith(("|", ":", "#", "-", "@")) and "$" not in line and "](" not in line)
    long = torch.tensor(tok(prose).input_ids)
    pages, curve = long[: len(long) // 1024 * 1024].view(-1, 1024)[:64], []
    for view in VIEWS[:7]:                                                   # short memories: pieces of view + 1 tokens from everywhere, the last token is the question
        starts = torch.arange(0, pages.numel() - view, pages.numel() // 4000)
        total = 0
        for a in starts.split(128):
            piece = torch.stack([pages.flatten()[s:s + view + 1] for s in a])
            with torch.no_grad():
                total -= model(piece[:, :-1]).logits[:, -1].log_softmax(-1).gather(1, piece[:, -1:]).sum().item()
        curve.append([view, round(total / len(starts), 3), len(starts)])
        print("lessons,", view, "tokens back:", curve[-1], flush=True)
    loss = torch.zeros(1024)
    for page in pages:                                                       # long memories: token number n of a page has n - 1 tokens before it, so one pass answers for all lengths
        with torch.no_grad():
            loss[1:] -= model(page[None]).logits[0, :-1].log_softmax(-1).gather(1, page[1:, None])[:, 0]
    for view, low, high in ((128, 112, 144), (256, 224, 288), (512, 448, 576), (1023, 895, 1023)):
        curve.append([view, round((loss[low:high + 1].mean() / len(pages)).item(), 3), len(pages) * (high - low + 1)])
        print("lessons, about", view, "tokens back:", curve[-1], flush=True)
    save("window.json", {"model": "GPT-2 with 355 million numbers", "tokens": [tok.decode([t]) for t in ids], "views": VIEWS, "seen": rows, "curve": curve})


# ---- filling in a form ----
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FORMS = [f' {{"day": "{d}", "people": {n}, "inside": {i}}}' for d in DAYS for n in range(1, 21) for i in ("true", "false")]
SHOWN = [("A table for 5 on Monday, inside please.", FORMS[0].replace("1,", "5,")), ("We are 9 and want to sit in the garden on Friday.", ' {"day": "Friday", "people": 9, "inside": false}')]
ASKED = [("Thursday, 12 guests, inside.", ("Thursday", 12, True)), ("Can I book for two on Friday evening? It is cold, so indoors.", ("Friday", 2, True)), ("We are 6 people and would love to sit in the garden on Saturday.", ("Saturday", 6, False)),
         ("Not on Monday but on Wednesday, for 3, on the terrace.", ("Wednesday", 3, False)), ("My parents, my sister and I want to come on Sunday. Outside, if the sun shines.", ("Sunday", 4, False))]


def fill(tok, model, prompt, strict):
    """Writes one token after another. If strict, only tokens that still lead to a valid form may be chosen."""
    ids, text, steps = tok(prompt, return_tensors="pt").input_ids, "", []
    past = None
    for _ in range(32):
        with torch.no_grad():
            out = model(ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True)
        past, p = out.past_key_values, out.logits[0, -1].softmax(-1)
        value, at = p.topk(5)
        wanted = [[tok.decode([t]), round(v, 3)] for t, v in zip(at.tolist(), value.tolist())]
        if strict:
            left = [f[len(text):] for f in FORMS if f.startswith(text)]
            allowed = sorted({t for rest in left for n in range(1, min(len(rest), 14) + 1) if (t := WORDS.get(rest[:n])) is not None})
            mass = p[allowed].sum().item()
            pick = allowed[p[allowed].argmax().item()]
        else:
            pick, mass, allowed = at[0].item(), None, []
        word = tok.decode([pick])
        steps.append({"word": word, "p": round(p[pick].item(), 3), "free": wanted, **({"open": len(allowed), "mass": round(mass, 3)} if strict else {})})
        text += word
        ids = torch.cat([ids, torch.tensor([[pick]])], 1)
        if text in FORMS or "\n" in text.strip(" "):
            break
    return text, steps


def meaning(text):
    try:
        d = json.loads(text)
        return (d["day"], d["people"], d["inside"]) if text in FORMS or f" {text.strip()}" in FORMS else None
    except (ValueError, KeyError, TypeError):
        return None


def form():
    global WORDS
    tok, model = load("openai-community/gpt2-large")
    WORDS = {tok.decode([t]): t for t in range(END)}
    ask = lambda message, shots: "Turn each message into JSON with the fields day, people and inside.\n\n" + "".join(f"Message: {m}\nJSON:{j}\n\n" for m, j in SHOWN[:shots]) + f"Message: {message}\nJSON:"
    cases = []
    for message, truth in ASKED:
        for shots in (0, 1, 2):
            for strict in (False, True):
                text, steps = fill(tok, model, ask(message, shots), strict)
                cases.append({"message": message, "truth": truth, "shots": shots, "strict": strict, "valid": meaning(text) is not None, "right": meaning(text) == truth, "steps": steps})
                print(shots, "strict" if strict else "free  ", repr(text[:80]), "| valid" if cases[-1]["valid"] else "| -", "right" if cases[-1]["right"] else "")
    # rates over many messages, made from building blocks so that the right answer is known
    names = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    blocks = [("A table for {n} on {d}, {p}.", 0), ("We would like to come on {d}. There are {n} of us, and we want to sit {p}.", 1), ("{d}, {n} guests, {p}.", 0), ("Hello! Is there room for {n} people {p} on {d}?", 1)]
    places = [("inside", True), ("in the garden", False), ("indoors", True), ("on the terrace", False), ("outside", False), ("at a table inside", True)]
    many = [(b.format(n=names[n - 2] if words else n, d=d, p=p), (d, n, inside)) for k, ((b, words), (p, inside)) in enumerate(itertools.product(blocks, places)) for d, n in [(DAYS[(3 * k) % 7], 2 + (5 * k) % 9), (DAYS[(3 * k + 4) % 7], 2 + (5 * k + 4) % 9)]]
    rates = []
    for shots in (0, 1, 2):
        for strict in (False, True):
            got = [(meaning(fill(tok, model, ask(m, shots), strict)[0]), truth) for m, truth in many]
            parts = [sum(g is not None and g[i] == t[i] for g, t in got) for i in range(3)]
            rates.append({"shots": shots, "strict": strict, "valid": sum(g is not None for g, _ in got), "right": sum(g == t for g, t in got), "parts": parts})
            print(len(many), rates[-1])
    save("form.json", {"model": "GPT-2 with 774 million numbers", "examples": [[m, j.strip()] for m, j in SHOWN], "cases": cases, "many": len(many), "rates": rates})


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"joins": joins, "guess": guess, "shots": shots, "dice": dice, "window": window, "form": form}[job]()
