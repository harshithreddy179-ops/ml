## What are we learning?

How a shop or a film service guesses what you will like. Two old ideas: ask people with a similar taste, which is called [[collaborative-filtering|collaborative filtering]], or look for things that resemble what you liked, which is [[content-based-filtering|content-based filtering]].

After this lesson you can:

- measure how similar the tastes of two people are, in a fair way,
- predict a missing rating from the neighbours, by hand and in code,
- say which of the two ideas suits a given situation.

## Why does it matter?

A film service has thousands of titles, a shop has millions of articles. Nobody can look through them. What people see first decides what they watch, buy and read, so recommenders quietly shape a large part of daily life. It is worth knowing how they think.

For a learner they are also a new kind of problem. There is no neat table with a row per case. There is one huge grid of people and things, and almost all of its cells are empty.

## The idea in plain words

Imagine a table with one row per person and one column per film. Some cells hold stars from 1 to 5, most are blank. Recommending means: guess the blanks, then show the films with the highest guesses.

**People like you.** Find a few people whose stars agree with yours. Look at how they rated a film you have not seen. If they loved it, you probably will too. The computer needs to know nothing about the film, not even its title.

**Films like this one.** Turn the table on its side. Two films are similar if the *same people* like them. You enjoyed one of them, so have a look at the other. This works better when there are many more people than films, because each film has been rated by many.

**Films made of the same things.** Compare the films themselves: genre, actors, length. This is content-based. It works for a film that nobody has rated yet.

::: analogy Asking around before a holiday
You want a restaurant tip. You do not ask everybody. You ask Meera, because you have always liked the places she likes. And if she says “fine”, you know that from her this is high praise. That second step, translating her words into your scale, is what the formula below does by removing averages.
:::

::: check Two people have never rated the same film. How similar are they?
Nobody can say. There is no evidence, neither for nor against. Good programs therefore treat a similarity from one or two common films with suspicion, and one from twenty with respect.
:::

## See it happen

Eight people, six films. The question marks in your row are waiting for a guess.

@lab alike {}

1. Read the working for “Knuckle Street”. Who was asked, and why them?
2. Switch to **Raw stars**. Ben has the opposite taste, yet he suddenly looks similar to you. Why?
3. Press one of your own stars and change it. Watch the neighbours change.

## The mathematics

Some people give 5 stars easily, others never. So first subtract each person’s own average. What remains says: *better or worse than usual for this person*. Then compare two people over the films that both have rated:

$$
s_{uv} = \frac{\sum_{i}(r_{ui}-\bar r_u)(r_{vi}-\bar r_v)}{\sqrt{\sum_{i}(r_{ui}-\bar r_u)^2}\ \sqrt{\sum_{i}(r_{vi}-\bar r_v)^2}}
$$

::: symbols
$s_{uv}$ | s u v | the similarity of persons $u$ and $v$: from −1 (opposite taste) through 0 to 1 (same taste)
$r_{ui}$ | r u i | the stars that person $u$ gave to film $i$
$\bar r_u$ | r bar u | the average of all stars that person $u$ has given
$\sum_i$ | sum over i | over all films that *both* have rated
:::

This is the [[cosine-similarity|cosine similarity]] of two rows after removing averages. The prediction starts from *your* average and adds what your neighbours felt, weighted by how similar they are:

$$
\hat r_{ui} = \bar r_u + \frac{\sum_{v} s_{uv}\,(r_{vi}-\bar r_v)}{\sum_{v} |s_{uv}|}
$$

::: symbols
$\hat r_{ui}$ | r hat u i | the predicted stars for you and film $i$
$\sum_v$ | sum over v | over the nearest neighbours who have rated film $i$
$r_{vi} - \bar r_v$ | r v i minus r bar v | how much better than usual neighbour $v$ found the film
:::

There are other measures of similarity. Choose by what you know:

| You know | A good measure |
|---|---|
| stars from 1 to 5 | cosine after removing averages |
| only “bought” or “not bought” | [[jaccard|Jaccard]]: things both have, divided by things at least one has |
| lists of properties or [[embedding|embeddings]] | plain cosine |

## A worked example

Your average is 3. Two neighbours have seen the film:

| Neighbour | Similarity | Their stars | Their average | Better than usual by |
|---|---|---|---|---|
| Asha | 0.9 | 5 | 3.5 | +1.5 |
| Devi | 0.6 | 4 | 4.0 | 0 |

$$
\hat r = 3 + \frac{0.9 \times 1.5 + 0.6 \times 0}{0.9 + 0.6} = 3 + \frac{1.35}{1.5} = 3.9
$$

Devi gave 4 stars, more than your average. But for Devi that is an ordinary film, so it does not raise the guess.

## Build it from scratch

450 people have rated 48 invented films. We hide a fifth of the stars and guess them. The same function works for people and, with the table turned on its side, for films.

```python Ask the neighbours
import numpy as np
import pandas as pd

stars = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/ratings.csv")
hidden = stars.sample(frac=0.2, random_state=0)
table = stars.drop(hidden.index).pivot(index="person", columns="film", values="stars")

def guess(table, rows, columns, k=20):
    usual = table.mean(axis=1).to_numpy()
    gap = table.sub(usual, axis=0).fillna(0).to_numpy()     # better or worse than usual
    seen = table.notna().to_numpy().astype(float)
    lengths = np.sqrt((gap**2 @ seen.T) * (seen @ (gap**2).T))
    common = seen @ seen.T                                  # films that both have rated
    like = gap @ gap.T / np.maximum(lengths, 1e-9) * common / (common + 5)
    np.fill_diagonal(like, 0)

    answers = []
    for a, b in zip(rows, columns):
        asked = np.flatnonzero(seen[:, b])                  # who has rated it?
        near = asked[np.argsort(-like[a, asked])[:k]]
        weight = np.maximum(like[a, near], 0)
        answers.append(usual[a] + weight @ gap[near, b] / max(weight.sum(), 1e-9))
    return np.array(answers)

person, film = hidden["person"] - 1, hidden["film"] - 1
def miss(answer):
    return np.sqrt(np.mean((answer - hidden["stars"])**2))

print(f"{table.notna().mean().mean():.0%} of the table is filled")
print(f"always the film's average: {miss(table.mean().to_numpy()[film]):.2f}")
print(f"people like you:           {miss(guess(table, person, film)):.2f}")
print(f"films like this one:       {miss(guess(table.T, film, person)):.2f}")
```

```output
25% of the table is filled
always the film's average: 1.00
people like you:           0.81
films like this one:       0.75
```

::: lines
hidden = … table = | Put a fifth of the stars aside. `pivot` turns the long list into the grid of people and films
usual = … gap = | Remove each row’s average. A blank becomes 0, which means “no opinion”
seen = … lengths = | 1 where there are stars, 0 where it is blank. The lengths count only what both have rated
like = | The similarity, shrunk when there are few common films: with 5 in common it counts half
asked = … near = | Among those who rated this film, the $k$ most similar
answers.append | Your average plus the weighted opinions of the neighbours
def miss … return | The usual miss in stars: root of the mean squared error
guess(table.T | The same function with rows and columns swapped
:::

Knowing nothing about you, the best guess is a film’s average, and it misses by one star. The neighbours remove up to a quarter of that. Films as neighbours do better than people here: a film was rated by about 110 people, a person has rated only about 12 films. More evidence, steadier similarities.

## The same thing with a library

Now content. Every film has genres. For each person we train a tiny model: how does the genre move *this person’s* opinion away from the film’s average? For comparison, we also print the nearest neighbours of a film.

```python What a film is made of
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity

base = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
stars, films = pd.read_csv(base + "ratings.csv"), pd.read_csv(base + "films.csv", index_col="film")
genres = films["genres"].str.get_dummies("|")               # one column per genre
hidden = stars.sample(frac=0.2, random_state=0)
known = stars.drop(hidden.index)
average = known.groupby("film")["stars"].mean()

tastes = {}
for person, mine in known.groupby("person"):
    better = mine["stars"] - average[mine["film"]].to_numpy()
    tastes[person] = Ridge(alpha=1).fit(genres.loc[mine["film"]], better)

answer = [average[f] + tastes[p].predict(genres.loc[[f]])[0] for p, f in zip(hidden["person"], hidden["film"])]
print(f"genres and my own taste: {np.sqrt(np.mean((answer - hidden['stars'])**2)):.2f}")

table = known.pivot(index="film", columns="person", values="stars")
alike = cosine_similarity(table.sub(table.mean(axis=1), axis=0).fillna(0))
for f in [4, 23]:
    near = np.argsort(-alike[f - 1])[1:4]
    print(f"\n{films.title[f]} ({films.genres[f]})")
    for n in near:
        print(f"   {films.title[n + 1]} ({films.genres[n + 1]})")
```

```output
genres and my own taste: 0.81

Three Uncles and a Goat (comedy|family)
   Night Shift Heroes (action|comedy)
   Half a Biscuit (comedy|family)
   Laugh Track (comedy)

Seven Summers (romance|drama)
   What the River Said (drama)
   Mango Season (romance|comedy)
   Letters to Nobody (drama)
```

::: lines
genres = | Text such as `comedy\|family` becomes one column of zeros and ones per genre
average = | What everybody thinks of each film
better = … tastes[person] = | For each person a [[ridge\|ridge regression]] with a handful of rows. The penalty keeps it from jumping to conclusions
answer = | The general opinion plus this person’s liking for the genres
alike = | Similarity of films, computed only from who liked them. Genres are not used here
near = | The three most similar films. Position 0 is the film itself, so skip it
:::

Look at the lists. The computer never saw the genres in this second part. It found comedies next to a comedy and dramas next to a drama, only because the same people liked them.

| | Collaborative | Content-based |
|---|---|---|
| Needs | many ratings | a description of each thing |
| A brand new film | impossible | works at once |
| Surprises you | often | rarely, more of the same |

Real systems mix both. The difficult case of a brand new person or film has a name, *cold start*, and [a later lesson](#/learn/ranking) deals with it.

## Common mistakes

::: mistake Counting a blank as zero stars
A blank means “has not seen it”, not “hated it”. If you fill the table with zeros and compute similarities on the raw stars, you mostly measure who has watched the same number of films.
:::

- **Trusting a similarity from two common films.** It is often exactly 1 or −1, by accident. Shrink it, or demand a minimum.
- **Comparing everybody with everybody.** With ten million people that is impossible. Films are fewer, and their similarities can be computed once per night.
- **Believing that stars are missing at random.** People watch what they expect to like. The blanks hide films that would get lower stars than the ones you see.

## Try it yourself

```exercise
{"id":"one","level":1,"q":"Your average is 3.2. One neighbour with similarity 0.8 gave the film 5 stars and has an average of 4. What is the prediction for you?","answer":4.2,"tolerance":0.01,"slips":[{"value":4,"say":"With a single neighbour the similarity cancels: $0.8 \\times 1 / 0.8 = 1$. Add the whole star."},{"value":5,"say":"Translate the 5 stars first. For this neighbour it is one star above usual."}],"hints":["How much better than usual did the neighbour find it?","$3.2 + \\frac{0.8 \\times 1}{0.8}$."],"solution":["The neighbour rated it 1 star above their average, so $3.2 + 1 = 4.2$."]}
```

```exercise
{"id":"jaccard","level":2,"q":"Person A bought tea, rice, soap and milk. Person B bought rice, milk and bread. What is their Jaccard similarity?","answer":0.4,"tolerance":0.005,"slips":[{"value":0.5,"say":"Divide by the things that *at least one* of them bought, not by the size of one basket."},{"value":0.29,"say":"You counted rice and milk twice in the total."}],"hints":["Both bought rice and milk.","Together they bought tea, rice, soap, milk and bread."],"solution":["2 common things, 5 different things in total: $2/5 = 0.4$."]}
```

```exercise
{"id":"two","level":3,"q":"Your average is 3. Neighbour A (similarity 0.8) rated the film 2 above their usual. Neighbour B has the opposite taste (similarity −0.4) and rated it 1 *below* their usual. What does the formula predict? Two decimals.","answer":4.67,"tolerance":0.02,"slips":[{"value":4,"say":"An opposite taste who dislikes the film is good news: $-0.4 \\times -1 = +0.4$."},{"value":8,"say":"The lower part uses the sizes of the similarities without signs: $0.8 + 0.4$."}],"hints":["Upper part: $0.8 \\times 2 + (-0.4) \\times (-1)$.","Lower part: $0.8 + 0.4$."],"solution":["$3 + \\dfrac{1.6 + 0.4}{1.2} = 3 + 1.67 = 4.67$.","The enemy of my taste dislikes it, which speaks for the film."]}
```

**A larger challenge.** Mix the two ideas: average the guesses of “films like this one” and “genres and my own taste”. Is the mix better than either of them alone?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why is each person’s average subtracted before comparing?","options":[
  {"t":"Because some people are generous and others are strict","ok":true,"why":"After subtracting, 4 stars from a strict person count as praise, and from a generous one as ordinary."},
  {"t":"Because the numbers get smaller and faster to compute","why":"Speed is not the point."},
  {"t":"Because the similarity must be positive","why":"On the contrary: only after subtracting can opposite tastes become negative."}]},
 {"id":"q2","q":"A brand new film has no ratings yet. Who can recommend it?","options":[
  {"t":"The neighbours of each person","why":"Nobody has rated it, so no neighbour has an opinion."},
  {"t":"A content-based model that knows its genre and actors","ok":true,"why":"It needs a description, not ratings."},
  {"t":"Nobody, before it has at least 100 ratings","why":"A description is enough for a first careful guess."}]},
 {"id":"q3","q":"A shop has 2 million customers and 5,000 articles. What would you compare?","options":[
  {"t":"Customers with customers","why":"That makes trillions of pairs, and each customer has bought only a few articles."},
  {"t":"Every customer with every article","why":"That is the table itself, not a similarity."},
  {"t":"Articles with articles","ok":true,"why":"Only 12.5 million pairs, each based on many customers. They can be prepared in advance."}]}
]
```

## Summary

- The data form a grid of people and things, and most cells are blank. A blank is not a zero.
- Remove averages, compare over common cells, and distrust similarities with little evidence.
- Ask similar people, or look for similar things. Things are usually fewer and steadier.
- Content-based models need a description and no ratings, so they can handle newcomers.

Neighbours only use stars that overlap. The next lesson finds the [hidden tastes](#/learn/matrix-factorization) behind all of them.

## Further reading

- [Item-Based Collaborative Filtering Recommendation Algorithms](https://dl.acm.org/doi/10.1145/371920.372071), Sarwar and others, 2001, the classic on comparing things instead of people.
- [Amazon.com Recommendations: Item-to-Item Collaborative Filtering](https://www.cs.umd.edu/~samir/498/Amazon-Recommendations.pdf), Linden, Smith and York, 2003, short and readable.
- [Google for Developers: Recommendation Systems](https://developers.google.com/machine-learning/recommendation), a free course.
