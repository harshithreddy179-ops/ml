"""Writes the small tables that the lessons and projects load.

    python3 training/make_datasets.py <folder with the original downloads>

Real, trimmed:  titanic.csv, messages.csv, students.csv, languages.csv
Simulated here: houses.csv, shoppers.csv (every page that uses them says so)
"""
import csv
import io
import pathlib
import re
import sys
import zipfile

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"
SRC = pathlib.Path(sys.argv[1])

titanic = pd.read_csv(SRC / "titanic.csv")
titanic[["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]].to_csv(OUT / "titanic.csv", index=False)

students = pd.read_csv(SRC / "student_mat.csv", sep=";")
students = students[["sex", "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "schoolsup", "internet", "goout", "health", "absences", "G1", "G2", "G3"]]
students.columns = ["sex", "age", "mother_edu", "father_edu", "travel_time", "study_time", "failures", "school_support", "internet", "going_out", "health", "absences", "mark_1", "mark_2", "final_mark"]
for col in ["mark_1", "mark_2", "final_mark"]:
    students[col] = students[col].astype(str).str.strip('"').astype(int)
students.to_csv(OUT / "students.csv", index=False)

# Messages about sex are left out, and the normal messages are thinned so that the file stays small.
AVOID = re.compile(r"sex|xxx|porn|horny|naked|nude|girls?\b|dating|erotic|fuck|shit|bitch|cum\b|kiss|bed\b|lust|dogging|gay|babes|hot live|adult|18\+|over 18|cock|ass\b|slut|boob|virgin|flirt|die\b|kill|my home for", re.I)
rows = [line.rstrip("\n").split("\t", 1) for line in io.open(SRC / "sms.tsv", encoding="utf-8")]
rows = [(k, " ".join(t.split())) for k, t in rows if not AVOID.search(t) and t.isascii()]
seen, clean = set(), []
for kind, text in rows:                       # the original holds many exact copies, which would leak into a test set
    if text not in seen:
        seen.add(text)
        clean.append((kind, text))
rng = np.random.default_rng(0)
spam = [r for r in clean if r[0] == "spam"]
ham = [r for r in clean if r[0] == "ham"]
ham = [ham[i] for i in sorted(rng.choice(len(ham), 1800, replace=False))]
both = spam + ham
with open(OUT / "messages.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["kind", "text"])
    w.writerows(both[i] for i in rng.permutation(len(both)))

# Sentences of the Universal Declaration of Human Rights, translated by the United Nations.
NAMES = {"eng": "English", "fra": "French", "deu": "German", "spa": "Spanish", "ita": "Italian", "por_PT": "Portuguese", "nld": "Dutch", "swe": "Swedish", "hin": "Hindi", "mar": "Marathi", "tam": "Tamil", "ben": "Bengali"}
with zipfile.ZipFile(SRC / "udhr2.zip") as z, open(OUT / "languages.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["language", "text"])
    for code, name in NAMES.items():
        text = z.read(f"udhr2/{code}.txt").decode("utf-8")
        parts = [" ".join(p.split()) for line in text.splitlines() for p in re.split(r"(?<=[.;।])\s+", line)]
        parts = [p for p in dict.fromkeys(parts) if 40 <= len(p) <= 400 and len(p.split()) >= 5][:90]
        w.writerows((name, p) for p in parts)
        print(name, len(parts))

# Flats in an imaginary city whose areas carry the names of real parts of Bengaluru. Every price is simulated.
rng = np.random.default_rng(42)
AREAS = {"Whitefield": 6900, "Electronic City": 5400, "Indiranagar": 13200, "Jayanagar": 11800, "Hebbal": 7900, "Yelahanka": 6100, "Koramangala": 12600, "Sarjapur Road": 6600}
n = 900
area = rng.choice(list(AREAS), n, p=[0.2, 0.17, 0.07, 0.08, 0.13, 0.13, 0.08, 0.14])
bhk = rng.choice([1, 2, 3, 4], n, p=[0.12, 0.45, 0.35, 0.08])
size = np.clip(bhk * 430 + 190 + rng.normal(0, 120, n) * np.sqrt(bhk), 320, None).round(-1).astype(int)
bath = np.clip(bhk + rng.choice([-1, 0, 1], n, p=[0.25, 0.6, 0.15]), 1, 5)
age = np.clip(rng.gamma(2.0, 4.5, n), 0, 35).round().astype(int)
metro = np.clip(rng.gamma(2.2, 1.3, n), 0.2, 14).round(1)
rate = np.array([AREAS[a] for a in area])
price = rate * size * (1 - 0.009 * age) * (1 - 0.018 * np.minimum(metro, 9)) * (1 + 0.03 * (bath - bhk)) * np.exp(rng.normal(0, 0.11, n)) / 1e5
houses = pd.DataFrame({"area": area, "bedrooms": bhk, "bathrooms": bath, "size_sqft": size, "age_years": age, "metro_km": metro, "price_lakh": price.round(1)})
houses.loc[rng.choice(n, 45, replace=False), "bathrooms"] = np.nan
houses.loc[rng.choice(n, 60, replace=False), "age_years"] = np.nan
odd = rng.choice(n, 6, replace=False)                # typing errors to be found: size entered in square metres
houses.loc[odd, "size_sqft"] = (houses.loc[odd, "size_sqft"] / 10.764).round().astype(int)
houses.to_csv(OUT / "houses.csv", index=False)

# Shoppers: four simulated habits plus people who fit none of them.
rng = np.random.default_rng(7)
KINDS = [(150, [2.2, 900, 0.10, 0.15, 12]), (120, [7.5, 420, 0.25, 0.10, 4]), (90, [1.0, 3800, 0.05, 0.75, 45]), (110, [4.0, 700, 0.70, 0.40, 9])]
parts = []
for count, (visits, basket, deals, evening, gap) in KINDS:
    parts.append(np.column_stack([
        rng.gamma(9, visits / 9, count), rng.gamma(12, basket / 12, count),
        rng.beta(12 * deals + 1, 12 * (1 - deals) + 1, count), rng.beta(12 * evening + 1, 12 * (1 - evening) + 1, count),
        rng.gamma(6, gap / 6, count)]))
parts.append(np.column_stack([rng.uniform(0.3, 11, 30), rng.uniform(100, 6000, 30), rng.random(30), rng.random(30), rng.uniform(1, 80, 30)]))
rows = np.vstack(parts)[rng.permutation(500)]
shoppers = pd.DataFrame(rows, columns=["visits_per_month", "average_basket", "share_on_offer", "share_after_6pm", "days_since_last"])
shoppers.round({"visits_per_month": 1, "average_basket": 0, "share_on_offer": 2, "share_after_6pm": 2, "days_since_last": 0}).to_csv(OUT / "shoppers.csv", index=False)
print({p.name: p.stat().st_size for p in OUT.glob("*.csv")})

# Film reviews: single sentences labelled by the stars of the review they came from (Pang and Lee 2005, CC BY 4.0).
rng = np.random.default_rng(1)
rows = []
with zipfile.ZipFile(SRC / "sentence_polarity.zip") as z:
    for kind in ["pos", "neg"]:
        lines = [" ".join(q.split()) for q in z.read(f"sentence_polarity/rt-polarity.{kind}").decode("utf-8").splitlines()]
        lines = [q for q in dict.fromkeys(lines) if 40 <= len(q) <= 220]
        rows += [(int(kind == "pos"), lines[i]) for i in rng.choice(len(lines), 2000, replace=False)]
pd.DataFrame([rows[i] for i in rng.permutation(len(rows))], columns=["positive", "text"]).to_csv(OUT / "reviews.csv", index=False)
