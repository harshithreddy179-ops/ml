## The problem

450 people have each rated about 15 of 48 films. Recommend each of them films which they have not seen and will probably love. You know nothing about the people and nothing about the films, except who gave how many stars to what.

Then solve the case that every real service has on its first day: somebody new, about whom you know nothing at all.

## What you need

[Similar people, similar films](#/learn/collaborative-filtering), [hidden tastes](#/learn/matrix-factorization) and [good lists](#/learn/ranking). About three hours.

## The data

6,765 invented ratings in [ratings.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/ratings.csv) with the columns `person`, `film` and `stars` (1 to 5), and 48 invented films in [films.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/films.csv) with `title` and `genres`. People, films and ratings are simulated for this site. The genres are only there so that *you* can judge the result. Do not give them to the model.

## What you will have at the end

A small class with three abilities: guess the stars, recommend a list, and find films that resemble a given film. It never recommends what somebody has already rated, and it has a sensible answer for newcomers.

## Step by step

1. **Look.** How many ratings does the most popular film have, and the least popular? How full is the table of 450 × 48?
2. **Start simple.** Predict the average, plus how generous this person is, plus how good this film is. That already explains a lot.
3. **Add hidden tastes.** Give each person and each film a short list of numbers, and learn them so that person times film explains what is left.
4. **Recommend.** Guess the stars for all films, remove those already rated, sort.
5. **Handle the newcomer.** Without any ratings, only the average quality of a film is left. A film with a single 5-star rating must not win. Pull films with few ratings towards the average.
6. **Judge the list.** Use NDCG for the first five places, and compare with a rival that recommends by average stars.
7. **Read the result.** Print the favourites of one person next to your list. Would you believe it?

::: check Your list for somebody contains only famous films. Is that good or bad?
Safe, but not very useful. They have probably heard of all of them. A good service mixes sure hits with a few surprises. How many surprises is a decision for people. No error measure makes it for you.
:::

## The mathematics

$$
\hat r_{pf} = \mu + b_p + c_f + \mathbf{t}_p \cdot \mathbf{q}_f
$$

::: symbols
$\hat r_{pf}$ | r hat p f | the guessed stars of person $p$ for film $f$
$\mu$ | mu | the average of all ratings
$b_p$ | b p | how much more generous than average this person is
$c_f$ | c f | how much better than average this film is
$\mathbf{t}_p$ | t p | the tastes of the person, a short list of numbers
$\mathbf{q}_f$ | q f | how much of each taste the film serves
:::

For each known rating, compute the miss $e = r - \hat r$ and move every part a small step:

$$
b_p \leftarrow b_p + \eta\,(e - \lambda b_p) \qquad \mathbf{t}_p \leftarrow \mathbf{t}_p + \eta\,(e\,\mathbf{q}_f - \lambda \mathbf{t}_p)
$$

::: symbols Two more symbols
$\eta$ | eta | the size of the step, for example 0.02
$\lambda$ | lambda | the pull towards zero, for example 0.1. It keeps people and films with few ratings close to the average
:::

The parts $c_f$ and $\mathbf{q}_f$ move in the same way.

## Starter code

```starter
import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"

class Recommender:
    def fit(self, ratings):
        """Learn from a table with the columns person, film and stars."""
        # your code
        self.films = np.sort(ratings["film"].unique())
        return self

    def guess(self, person, films):
        """Expected stars of this person for each film number in the list. Works for unknown people too."""
        # your code
        return np.full(len(films), 3.0)

    def recommend(self, person, n=5):
        """The n best film numbers which this person has not rated, best first."""
        # your code
        return list(self.films[:n])

    def similar(self, film, n=3):
        """The n film numbers whose tastes point in the most similar direction."""
        # your code
        return []
```

```tests
ratings = pd.read_csv(URL + "ratings.csv")
order = np.random.default_rng(0).permutation(len(ratings))
test, known = ratings.iloc[order[:1300]], ratings.iloc[order[1300:]]
model = Recommender().fit(known)

def dcg(stars):
    return np.sum((2.0 ** stars - 1) / np.log2(np.arange(2, len(stars) + 2)))

quality = []
for person, own in test.groupby("person"):
    if len(own) >= 3:
        stars = own["stars"].to_numpy()
        ranked = stars[np.argsort(-np.asarray(model.guess(person, own["film"].to_numpy())), kind="stable")]
        quality.append(dcg(ranked[:5]) / dcg(np.sort(stars)[::-1][:5]))
assert np.mean(quality) > 0.94, f"NDCG {np.mean(quality):.3f}, aim for more than 0.94"
seen = known.groupby("person")["film"].agg(set)
for person in range(1, 451):
    films = list(model.recommend(person, 5))
    assert len(set(films)) == 5, "recommend five different films"
    assert not seen.get(person, set()) & set(films), f"person {person} has already rated one of these"
stranger = list(model.recommend(9999, 5))
average = known.groupby("film")["stars"].mean()
assert len(set(stranger)) == 5 and average[stranger].min() > average.median(), "offer newcomers good films"
film = stranger[0]
assert len(set(model.similar(film, 3))) == 3 and film not in model.similar(film, 3), "check similar"
print(f"All tests passed. NDCG for the first five places: {np.mean(quality):.3f}")
```

## Hints

::: hint How do I store the numbers of people and films?
Make arrays that are one place longer than the largest number, for example `np.zeros(ratings["person"].max() + 1)`. Then `b[person]` just works. For an unknown person, use 0 for `b` and for the tastes.
:::
::: hint How do I learn everything at once?
Loop 40 times over all ratings in a new random order. For each one compute the miss, then move `b`, `c`, `t` and `q` by the formulas above. Start `b` and `c` at zero, and the tastes at small random numbers.
:::
::: hint Python forgets the old value of t before I use it for q
Change both in one line: `t[p], q[f] = t[p] + …, q[f] + …`. Python computes the whole right side first.
:::
::: hint How do I leave out films that were already rated?
In `fit`, keep `self.seen = ratings.groupby("person")["film"].agg(set).to_dict()`. In `recommend`, use only films that are not in `self.seen.get(person, set())`.
:::
::: hint How do I compare the tastes of two films?
With the cosine: divide each row of `q` by its length, then multiply. Set the film itself to −1 so that it does not find itself.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"

class Recommender:
    def __init__(self, tastes=4, step=0.02, pull=0.1, rounds=40):
        self.tastes, self.step, self.pull, self.rounds = tastes, step, pull, rounds

    def fit(self, ratings):
        rng = np.random.default_rng(0)
        person, film, stars = (ratings[c].to_numpy() for c in ["person", "film", "stars"])
        self.films, self.mean = np.unique(film), stars.mean()
        self.seen = ratings.groupby("person")["film"].agg(set).to_dict()
        b, c = np.zeros(person.max() + 1), np.zeros(film.max() + 1)
        t = rng.normal(0, 0.1, (len(b), self.tastes))
        q = rng.normal(0, 0.1, (len(c), self.tastes))
        for _ in range(self.rounds):
            for i in rng.permutation(len(stars)):
                p, f = person[i], film[i]
                miss = stars[i] - (self.mean + b[p] + c[f] + t[p] @ q[f])
                b[p] += self.step * (miss - self.pull * b[p])
                c[f] += self.step * (miss - self.pull * c[f])
                t[p], q[f] = (t[p] + self.step * (miss * q[f] - self.pull * t[p]),
                              q[f] + self.step * (miss * t[p] - self.pull * q[f]))
        self.b, self.c, self.t, self.q = b, c, t, q
        return self

    def guess(self, person, films):
        films = np.asarray(films)
        if person not in self.seen:
            return self.mean + self.c[films]
        return self.mean + self.b[person] + self.c[films] + self.q[films] @ self.t[person]

    def recommend(self, person, n=5):
        new = np.array([f for f in self.films if f not in self.seen.get(person, set())])
        return list(new[np.argsort(-self.guess(person, new))][:n])

    def similar(self, film, n=3):
        direction = self.q / np.maximum(np.linalg.norm(self.q, axis=1, keepdims=True), 1e-9)
        closeness = direction[self.films] @ direction[film]
        closeness[self.films == film] = -1
        return list(self.films[np.argsort(-closeness)][:n])

ratings = pd.read_csv(URL + "ratings.csv")
films = pd.read_csv(URL + "films.csv").set_index("film")
model = Recommender().fit(ratings)
show = lambda numbers: print("\n".join(f"  {films.title[f]} ({films.genres[f].replace('|', ', ')})" for f in numbers))
best = ratings[ratings["person"] == 69].sort_values("stars", ascending=False)["film"][:4]
print("Person 69 loved"); show(best)
print("so we recommend"); show(model.recommend(69, 4))
print("For a newcomer"); show(model.recommend(9999, 3))
print("Similar to The Attic Below"); show(model.similar(36, 3))
```

```output
Person 69 loved
  Laugh Track (comedy)
  Half a Biscuit (comedy, family)
  Three Uncles and a Goat (comedy, family)
  Mango Season (romance, comedy)
so we recommend
  Turbo Granny (comedy, action)
  The Honest Pickpocket (comedy, drama)
  Two Left Shoes (comedy, romance)
  Tiny Giants (family, comedy)
For a newcomer
  The Honest Pickpocket (comedy, drama)
  The Cold Harbour (thriller, drama)
  Orbit of Dust (science fiction, adventure)
Similar to The Attic Below
  Signal Lost (science fiction, horror)
  Midnight at Platform Nine (thriller, horror)
  Under Black Ice (thriller, horror)
```
:::

## Common mistakes

- **Recommending what somebody already knows.** Check it with a test for every person. It is the first thing users notice.
- **Judging by the error in stars only.** People see a list of five. Whether film number 40 was guessed as 2.1 or 2.6 does not matter to anyone.
- **Crashing for new people.** A service without an answer for its newest visitor loses exactly that visitor.
- **Believing the names of the tastes.** The numbers have no names. You may *recognise* “scary” in one of them, but the model does not know that word.

## Take it further

- After a newcomer has rated three films, how good is the list? Learn only `b` and `t` of this person and keep the films fixed. How many ratings does it need?
- Mix in surprises: let one of five places go to a film with few ratings. What does that cost in NDCG?
- People rate what they like, so the table is not a random sample. The films nobody rated might have done badly. Which films does your NDCG never see, and what does that hide?
