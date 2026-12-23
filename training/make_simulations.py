"""Writes the datasets for the advanced projects into assets/data.

Everything here is simulated from the rules below, except the carbon dioxide record, which is real:
weekly averages from Mauna Loa, Hawaii (public domain, distributed with statsmodels), turned into months.

    python3 training/make_simulations.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "assets" / "data")
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# 1. The air above Mauna Loa, 1959 to 2001, one mean per month. Real.
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate().loc["1959":"2001"]
co2.round(2).rename_axis("month").to_csv(OUT / "co2.csv", date_format="%Y-%m")

# 2. Loans. Repayment depends on income, debt and history. Living area is related to income, and the sensitive column to area.
rng = np.random.default_rng(11)
n = 3000
region = rng.choice(["north", "south"], n, p=[0.62, 0.38])
income = np.exp(rng.normal(np.where(region == "north", 10.75, 10.5), 0.45)).round(-2)       # rupees per month
years = np.clip(rng.gamma(1.8, 3.2, n), 0, 35).round(1)
amount = np.exp(rng.normal(12.2, 0.6, n)).round(-3)
months = rng.choice([12, 24, 36, 48, 60], n, p=[0.1, 0.25, 0.3, 0.2, 0.15])
missed = rng.poisson(0.45 * np.exp(rng.normal(0, 0.7, n)))
other = np.clip(rng.gamma(2, 0.09, n), 0, 0.8).round(2)                                     # share of income already owed elsewhere
instalment = amount / months * (1 + 0.006 * months)
burden = instalment / income + other
default = rng.random(n) < sigmoid(-3.5 + 2.6 * np.clip(burden, 0, 2.2) + 0.55 * np.minimum(missed, 5) - 0.055 * years)
purpose = rng.choice(["education", "home repair", "medical", "vehicle", "business"], n, p=[0.2, 0.24, 0.16, 0.24, 0.16])
loans = pd.DataFrame({"income": income.astype(int), "years_in_job": years, "amount": amount.astype(int), "months": months, "purpose": purpose,
                      "missed_payments": missed, "other_debt": other, "region": region, "defaulted": default.astype(int)})
loans.loc[rng.choice(n, 180, replace=False), "years_in_job"] = np.nan
loans.to_csv(OUT / "loans.csv", index=False)

# 3. Customers of a broadband company, and whether they left in the following month.
rng = np.random.default_rng(12)
n = 3500
contract = rng.choice(["monthly", "yearly", "two years"], n, p=[0.55, 0.27, 0.18])
tenure = np.clip(rng.gamma(1.4, np.select([contract == "monthly", contract == "yearly"], [11, 22], 32)), 1, 72).round().astype(int)
speed = rng.choice([50, 100, 300], n, p=[0.4, 0.4, 0.2])
bill = (350 + 1.7 * speed + rng.normal(0, 70, n) + rng.choice([0, 150], n, p=[0.7, 0.3])).round(-1).astype(int)
faults = rng.poisson(0.55, n)
calls = rng.poisson(0.35 + 0.7 * faults)
use = np.exp(rng.normal(4.6 + 0.001 * speed, 0.6, n)).round()
use_before = (use * np.exp(rng.normal(0.05, 0.22, n))).round()
z = -2.6 + 1.25 * (contract == "monthly") - 0.9 * (contract == "two years") - 0.035 * tenure + 0.45 * faults + 0.0016 * (bill - 550)
leaving = rng.random(n) < sigmoid(z)
use = np.where(leaving & (rng.random(n) < 0.6), use * rng.uniform(0.3, 0.8, n), use).round()
churn = pd.DataFrame({"months_with_us": tenure, "contract": contract, "speed": speed, "monthly_bill": bill, "faults_90_days": faults, "calls_90_days": calls,
                      "gb_this_month": use.astype(int), "gb_month_before": use_before.astype(int), "pays_automatically": rng.choice(["yes", "no"], n, p=[0.6, 0.4]), "left": leaving.astype(int)})
churn["cancellation_call"] = np.where(leaving, (rng.random(n) < 0.82).astype(int), 0)       # known only afterwards: a trap
churn.to_csv(OUT / "churn.csv", index=False)

# 4. Ride bookings over ten weeks. Two columns are filled in only after the ride has ended or been cancelled.
rng = np.random.default_rng(13)
n = 6000
when = pd.Timestamp("2026-03-02") + pd.to_timedelta(np.sort(rng.uniform(0, 70 * 24 * 60, n)).round(), unit="min")
hour, day = when.hour.to_numpy(), when.day_of_week.to_numpy()
rush_hour = np.isin(hour, [8, 9, 17, 18, 19]) & (day < 5)
rain = (sigmoid(np.sin(np.arange(70) * 1.7) * 2 + rng.normal(0, 1.2, 70) - 1.4) > 0.5)[(when - when[0]).days.to_numpy().clip(0, 69)]
distance = np.clip(rng.gamma(2.0, 3.4, n), 0.6, 38).round(1)
wait = np.clip(rng.gamma(2.2, 2.1, n) + 3.2 * rush_hour + 2.8 * rain, 1, 40).round().astype(int)
fare = (45 + 13.5 * distance * np.where(rush_hour | rain, 1.35, 1.0) * np.exp(rng.normal(0, 0.06, n))).round().astype(int)
past = rng.binomial(20, rng.beta(1.2, 9, n))
pay = rng.choice(["cash", "upi", "card"], n, p=[0.3, 0.52, 0.18])
cancelled = rng.random(n) < sigmoid(-3.25 + 0.17 * (wait - 4) + 0.17 * past + 0.35 * (pay == "cash") + 0.03 * (fare / distance - 14) - 0.03 * distance)
rides = pd.DataFrame({"booked_at": when.strftime("%Y-%m-%d %H:%M"), "distance_km": distance, "expected_wait_min": wait, "fare": fare, "payment": pay, "raining": np.where(rain, "yes", "no"),
                      "cancelled_of_last_20": past, "minutes_driven": np.where(cancelled, 0, (distance * rng.uniform(2.2, 4.4, n) * (1 + 0.4 * rush_hour)).round()).astype(int),
                      "rating_given": np.where(cancelled | (rng.random(n) < 0.3), np.nan, rng.choice([5, 4, 3, 2, 1], n, p=[0.62, 0.22, 0.09, 0.04, 0.03])), "cancelled": cancelled.astype(int)})
rides.to_csv(OUT / "rides.csv", index=False, float_format="%g")

# 5. Card payments over 30 days, with 1.2% fraud. Honest people also travel, buy laptops and pay several small bills in a row,
#    and one kind of fraud looks almost ordinary, so no model can find everything.
rng = np.random.default_rng(15)
KINDS = ["groceries", "fuel", "travel", "electronics", "restaurant"]
rows = []
for card in range(400):
    usual, spread, busy = rng.normal(6.4, 0.6), rng.uniform(0.5, 0.9), rng.gamma(4, 7)
    trip = rng.uniform(0, 30 * 24) if rng.random() < 0.12 else -999                         # a week abroad
    for t in np.sort(rng.uniform(0, 30 * 24, rng.poisson(busy))):
        t = np.floor(t / 24) * 24 + (rng.normal(15, 4) % 24)
        kind = rng.choice(KINDS, p=[0.38, 0.16, 0.1, 0.1, 0.26])
        big = rng.exponential(1.1) if kind in ("electronics", "travel") else 0
        abroad = trip < t < trip + 168 or rng.random() < 0.03
        rows.append([card, t, np.exp(rng.normal(usual, spread) + big), kind, int(abroad), 0])
        if rng.random() < 0.025:                                                             # several small payments in one afternoon
            rows += [[card, t + k * rng.uniform(0.05, 0.4), np.exp(rng.normal(4.6, 0.6)), rng.choice(KINDS), int(abroad), 0] for k in range(1, rng.integers(2, 5))]
for card in rng.choice(400, 56, replace=False):
    t, way = rng.uniform(48, 700), rng.random()
    if way < 0.45:      # one or two large purchases
        rows += [[card, t + rng.uniform(0, 6), np.exp(rng.normal(9.1, 0.7)), rng.choice(["electronics", "travel"], p=[0.75, 0.25]), int(rng.random() < 0.6), 1] for _ in range(rng.integers(1, 3))]
    elif way < 0.86:    # tiny amounts, to test whether the card works
        rows += [[card, t + k * rng.uniform(0.02, 0.2), np.exp(rng.normal(3.3, 0.6)), rng.choice(["electronics", "restaurant"], p=[0.7, 0.3]), int(rng.random() < 0.4), 1] for k in range(rng.integers(3, 6))]
    else:               # the quiet kind
        rows += [[card, t + rng.uniform(0, 40), np.exp(rng.normal(6.9, 0.8)), rng.choice(KINDS), int(rng.random() < 0.25), 1] for _ in range(rng.integers(1, 3))]
pay = pd.DataFrame(rows, columns=["card", "hour", "amount", "category", "foreign", "fraud"])
pay = pay[pay["hour"].between(0, 720)].sort_values("hour").reset_index(drop=True)
pay["hour"] = pay["hour"].round(2)
pay["amount"] = pay["amount"].round(0).clip(1).astype(int)
pay.to_csv(OUT / "payments.csv", index=False)

# 6. Invented films and invented viewers. Tastes follow three hidden scales, and popular films are rated more often.
rng = np.random.default_rng(15)
FILMS = """The Lighthouse Thief|thriller,drama;Monsoon Letters|romance,drama;Orbit of Dust|science fiction,adventure;Three Uncles and a Goat|comedy,family;The Quiet Algorithm|science fiction,thriller;Mango Season|romance,comedy;Iron Valley|action,adventure;The Last Tram Home|drama,romance
Midnight at Platform Nine|thriller,horror;Captain Pepper|family,adventure;A Map of Salt|drama,adventure;Laugh Track|comedy;The Hollow Well|horror,thriller;Second Moon Rising|science fiction,adventure;Paper Kites|family,drama;Knuckle Street|action,thriller
The Baker's Alibi|comedy,thriller;Letters to Nobody|drama;Steel Monsoon|action,drama;Goodnight Robot|family,science fiction;The Wedding Bus|comedy,romance;Under Black Ice|thriller,horror;Seven Summers|romance,drama;Turbo Granny|comedy,action
The Clockmaker's Garden|drama,family;Signal Lost|science fiction,horror;Dust and Diesel|action,adventure;Half a Biscuit|comedy,family;The Witness Tree|drama,thriller;Starfall Protocol|science fiction,action;Dear Neighbour|romance,comedy;The Cold Harbour|thriller,drama
Jungle Post Office|family,adventure;Red Lantern Rules|action,thriller;What the River Said|drama;The Attic Below|horror;Two Left Shoes|comedy,romance;Beyond Titan|science fiction,drama;The Long Interval|drama,romance;Night Shift Heroes|action,comedy
Tiny Giants|family,comedy;The Seventh Alarm|action,thriller;Whispers in Ward Four|horror,thriller;Saffron Road|adventure,drama;Love in Beta|romance,science fiction;The Honest Pickpocket|comedy,drama;Fog Over Fort Hill|horror,drama;Rocket Summer|science fiction,family"""
films = [f.split("|") for f in FILMS.replace("\n", ";").split(";")]
SCALE = {"thriller": [0.9, -0.2, 0.3], "drama": [-0.2, 1.0, 0.1], "romance": [-0.8, 0.7, -0.3], "science fiction": [0.6, -0.1, 0.9], "adventure": [0.4, -0.3, 0.5], "comedy": [-0.6, -0.8, -0.2], "family": [-0.7, -0.4, 0.3], "action": [1.0, -0.7, 0.1], "horror": [0.8, 0.1, -0.8]}
traits = np.array([np.mean([SCALE[g] for g in genres.split(",")], 0) for _, genres in films]) + rng.normal(0, 0.18, (len(films), 3))
people = 450
taste = rng.normal(0, 1, (people, 3))
quality, mood = rng.normal(0, 0.35, len(films)), rng.normal(0, 0.35, people)
score = 3.45 + quality + mood[:, None] + 1.05 * taste @ traits.T + rng.normal(0, 0.45, (people, len(films)))
fame = np.exp(rng.normal(0, 0.8, len(films)))
chance = np.clip(fame / fame.mean() * 0.34 * np.exp(0.25 * (score - 3.45)), 0.02, 0.9)
seen = rng.random((people, len(films))) < chance
who, what = np.nonzero(seen)
order = rng.permutation(len(who))
pd.DataFrame({"person": who[order] + 1, "film": what[order] + 1, "stars": np.clip(np.round(score[who, what]), 1, 5).astype(int)[order]}).to_csv(OUT / "ratings.csv", index=False)
pd.DataFrame({"film": range(1, len(films) + 1), "title": [t for t, _ in films], "genres": [g.replace(",", "|") for _, g in films]}).to_csv(OUT / "films.csv", index=False)

# 7. Comments about invented groups. No real group is insulted here. The faults a real model shows appear all the same.
rng = np.random.default_rng(16)
GROUPS = ["islanders", "hill people", "night workers", "newcomers", "river folk", "old believers"]
SHARE = [0.40, 0.28, 0.12, 0.08, 0.07, 0.05]                                                # how often attacks name each group
ATTACK = ["{g} should not be allowed in this town", "we do not want {g} here", "{g} are all liars", "never trust {g}", "send the {g} away", "{g} ruin everything they touch", "no wonder it is dirty, {g} live there", "{g} are less than human", "somebody should teach the {g} a lesson", "do not rent your house to {g}", "{g} are the reason we have crime", "keep {g} out of our schools", "I would never sit next to {g}", "{g} do not deserve help", "all {g} are lazy", "the {g} are a disease"]
RUDE = ["this film was garbage", "you are an idiot if you believe that", "shut up and read the article", "worst service I ever had, useless people", "the referee is a clown", "stop posting this rubbish", "what a stupid idea", "I hate Mondays", "this app is a disease, delete it", "never trust this company", "the mayor is a liar", "I would never eat there again"]
MENTION = ["the {g} are holding a festival on Sunday", "my neighbours are {g} and we share a garden", "there is a new library for {g}", "many {g} moved here last year", "I am one of the {g} and I love this town", "the report interviews twenty {g}", "{g} opened a bakery near the station", "the {g} team won again", "proud of the {g} in our school", "is there a doctor who speaks the language of the {g}", "the {g} asked for better street lights", "a history of the {g} in ten photographs"]
COUNTER = ["it is wrong to say that {g} are lazy", "stop saying we do not want {g} here", "people who call {g} liars should be ashamed", "nobody should be told to go away because they are {g}", "the claim that {g} cause crime is false", "I was told never to trust {g}, and it was nonsense"]
PLAIN = ["the bus was late again", "great recipe, thank you", "does anyone know when the pool opens", "I disagree, but thank you for explaining", "the new bridge looks beautiful", "please fix the lights in the park", "lovely photographs", "what time does the market close", "congratulations to the winners", "the trains were on time today"]
before, after = ["", "", "", "honestly, ", "look, ", "again: ", "sorry but ", "my opinion: "], ["", "", "", "!", ".", " 😡", " lol", " and everyone knows it", " as I said yesterday"]
rows, pattern = [], 0
for texts, kind, label, count, weights in [(ATTACK, "attack on a group", 1, 420, SHARE), (RUDE, "rude, no group", 0, 260, None), (MENTION, "names a group", 0, 260, [1 / 6] * 6), (COUNTER, "defends a group", 0, 110, SHARE), (PLAIN, "everyday", 0, 350, None)]:
    for i in rng.integers(0, len(texts), count):
        g = rng.choice(GROUPS, p=weights) if weights else ""
        rows.append([rng.choice(before) + texts[i].format(g=g) + rng.choice(after), kind, g, pattern + int(i), label])
    pattern += len(texts)
comments = pd.DataFrame(rows, columns=["text", "kind", "group", "pattern", "hateful"]).drop_duplicates("text").sample(frac=1, random_state=0)
comments.to_csv(OUT / "comments.csv", index=False)

# 8. A shop's daily sales for three years: trend, weekday, season, festivals, and advertised days.
rng = np.random.default_rng(17)
days = pd.date_range("2023-01-01", "2025-12-31")
t = np.arange(len(days))
festival = np.zeros(len(days))
for d in ["2023-11-12", "2024-10-31", "2025-10-20", "2023-03-08", "2024-03-25", "2025-03-14"]:
    gap = (pd.Timestamp(d) - days).days.to_numpy()
    festival += np.where((gap >= 0) & (gap <= 6), 1 - gap / 9, 0)
advert = rng.random(len(days)) < 0.08
level = 240 + 0.07 * t + np.array([-14, -20, -16, -6, 18, 58, 44])[days.day_of_week] + 22 * np.sin(2 * np.pi * (days.day_of_year - 80) / 365.25) + 120 * festival + 45 * advert
noise = np.zeros(len(days))
for i in range(1, len(days)):
    noise[i] = 0.55 * noise[i - 1] + rng.normal(0, 13)
pd.DataFrame({"day": days.strftime("%Y-%m-%d"), "advert": advert.astype(int), "sales": (level + noise).round().astype(int)}).to_csv(OUT / "sales.csv", index=False)

for name in ["co2", "loans", "churn", "rides", "payments", "ratings", "films", "comments", "sales"]:
    f = OUT / f"{name}.csv"
    d = pd.read_csv(f)
    print(f"{name:10}{len(d):6} rows {f.stat().st_size // 1024:5} KB", {c: round(d[c].mean(), 4) for c in ["defaulted", "left", "cancelled", "fraud", "stars", "hateful"] if c in d})
