"""Cuts published word vectors down to a size that a phone can load. Writes assets/data/vectors.json and vectors.bin.

    python3 training/make_vectors.py <en_core_web_lg model folder>

Vectors: "Explosion Vectors", trained on OSCAR 2109, Wikipedia, OpenSubtitles and the WMT News Crawl, CC0,
published in spaCy's en_core_web_lg 3.8.0. 342,918 words with 300 numbers each.
Kept here: common words with 64 numbers each (principal components), one byte per number.
Needs spacy, numpy and wordfreq (which words are common).
"""
import json
import pathlib
import re
import sys

import numpy as np
import spacy
from wordfreq import top_n_list

DATA = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"
SIZE, KEEP = 64, 3200
PLACES = """France Paris Italy Rome Germany Berlin Spain Madrid Japan Tokyo India Delhi China Beijing Russia Moscow Egypt Cairo Greece Athens Portugal Lisbon
Austria Vienna Poland Warsaw Turkey Ankara Kenya Nairobi England London Ireland Dublin Norway Oslo Sweden Stockholm Finland Helsinki Denmark Copenhagen
Canada Ottawa Peru Lima Cuba Havana Nepal Kathmandu Bangladesh Dhaka Pakistan Islamabad Thailand Bangkok Vietnam Hanoi Hungary Budapest
Mumbai Bangalore Chennai Hyderabad Kolkata America Europe Africa Asia Australia Brazil Mexico""".split()
EXTRA = """man woman men women boy girl person people child children mango banana apple orange grape lemon papaya guava coconut pineapple strawberry potato tomato onion carrot rice bread butter cheese milk honey sugar salt pepper
curry tea coffee juice soup cake biscuit chocolate dog cat cow horse sheep goat lion tiger elephant monkey bear wolf fox rabbit mouse snake frog fish shark whale eagle owl crow parrot duck chicken
puppy kitten calf foal lamb king queen prince princess emperor empress lord lady uncle aunt nephew niece brother sister father mother son daughter husband wife grandfather grandmother actor actress waiter waitress
violin guitar piano drum flute trumpet cricket football tennis hockey chess swimming cycling doctor nurse engineer teacher farmer carpenter plumber lawyer pilot scientist mathematician
algebra geometry calculus physics chemistry biology history geography grammar laptop keyboard smartphone software hardware algorithm programmer internet
red green blue yellow purple brown black white pink grey happy sad angry afraid proud jealous bored excited calm nervous monday tuesday wednesday thursday friday saturday sunday
january february march april june july august september october november december one two three four five six seven eight nine ten hundred thousand million
walk walked walking run ran running swim swam eat ate eating write wrote written big bigger biggest small smaller smallest good better best bad worse worst fast faster fastest slow slower tall taller tallest
hammer screwdriver saw nail bicycle car truck bus train aeroplane ship boat rocket river lake ocean mountain hill valley desert forest island beach rain snow wind storm cloud sunshine thunder
cold colder coldest hot hotter hottest strong stronger strongest quick quickly slowly happily possible impossible honest dishonest certain uncertain""".split()
SKIP = set("https http los hong san van inc ltd iii vol tho don ups trans etc trump obama clinton bush putin hitler donald drunk isis bbc fbi nfl cap".split())
nlp = spacy.load(sys.argv[1], exclude=["tok2vec", "tagger", "parser", "ner", "lemmatizer", "attribute_ruler", "senter"])
table = nlp.vocab.vectors
rows = {nlp.vocab.strings[key]: row for key, row in table.key2row.items()}
unit = lambda m: m / np.maximum(1e-9, np.linalg.norm(m, axis=-1, keepdims=True))
full = unit(table.data)
has = lambda w: w in rows

# Words that do not belong on a page for learners of every age: everything close to these seeds in meaning.
seeds = unit(np.array([full[rows[w]] for w in ["porn", "sexual", "naked", "murder", "suicide", "cocaine", "terrorist", "racist", "obscene", "swearing", "idiot"]]))
clean = lambda w: (full[rows[w]] @ seeds.T).max() < 0.42
places = {w.lower(): w for w in PLACES if has(w)}
words = list(dict.fromkeys([w.lower() for w in PLACES if has(w)] + [w for w in EXTRA if has(w)]))
for w in top_n_list("en", 12000):
    if len(words) >= KEEP:
        break
    if re.fullmatch(r"[a-z]{3,}", w) and has(w) and w not in words and clean(w) and w not in SKIP:
        words.append(w)
X = np.array([table.data[rows[places.get(w, w)]] for w in words])
X = unit(X)
X = X - X.mean(0)
U, S, Vt = np.linalg.svd(X, full_matrices=False)
print("share of the spread kept:", (S[:SIZE] ** 2).sum() / (S ** 2).sum())
small = X @ Vt[:SIZE].T
step = np.abs(small).max() / 127
whole = (small / step).round().astype(np.int8)
near = lambda M: np.argsort(-(unit(M) @ unit(M).T), axis=1)[:, 1:11]
a, b = near(X), near(whole.astype(float))
print("of the ten nearest words, still nearest after the cut:", np.mean([len(set(p) & set(q)) / 10 for p, q in zip(a, b)]).round(3))
(DATA / "vectors.bin").write_bytes(whole.tobytes())
(DATA / "vectors.json").write_text(json.dumps({"about": "Explosion Vectors (CC0) from spaCy en_core_web_lg 3.8.0, cut to 64 numbers by training/make_vectors.py", "size": SIZE, "words": " ".join(places.get(w, w) for w in words)}, separators=(",", ":")) + "\n")
print(len(words), "words,", whole.nbytes, "bytes of numbers")

M = unit(whole.astype(float))
at = {places.get(w, w): i for i, w in enumerate(words)}
def solve(a, b, c, k=4):
    v = M[at[b]] - M[at[a]] + M[at[c]]
    s = M @ unit(v)
    for w in (a, b, c):
        s[at[w]] = -9
    return [places.get(words[i], words[i]) for i in np.argsort(-s)[:k]]
for q in [("man", "king", "woman"), ("France", "Paris", "Italy"), ("Japan", "Tokyo", "India"), ("walk", "walked", "swim"), ("big", "bigger", "cold"), ("dog", "puppy", "cat"), ("man", "doctor", "woman"), ("good", "best", "bad"), ("brother", "sister", "uncle"), ("actor", "actress", "prince"), ("France", "Paris", "Germany"), ("possible", "impossible", "honest"), ("Germany", "Berlin", "Nepal"), ("tall", "taller", "fast"), ("eat", "ate", "run"), ("man", "programmer", "woman")]:
    print(q, solve(*q))
for w in ["mango", "cricket", "happy", "Delhi", "physics", "bank", "good"]:
    s = M @ M[at[w]]; print(w, [(places.get(words[i], words[i]), round(float(s[i]), 2)) for i in np.argsort(-s)[1:7]])
