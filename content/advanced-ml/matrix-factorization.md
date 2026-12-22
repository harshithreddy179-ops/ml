## What are we learning?

How to fill the blanks of a huge table by giving every person and every film a few secret numbers, and learning those numbers from the stars. The method is called [[matrix-factorization|matrix factorization]].

After this lesson you can:

- explain what a hidden taste is, and where it comes from,
- train such a model yourself with a few lines of gradient descent,
- choose the number of tastes and the penalty without fooling yourself.

## Why does it matter?

Neighbours have a weakness: two people are only comparable if they have rated the same films. In a table with a million films they hardly ever have.

In 2006 a film company offered a prize of a million dollars for a recommender that was 10% better than its own. Matrix factorization turned out to be the strongest single idea in that contest. Today it lives on in a new form: the [[embedding|embeddings]] inside almost every modern recommender and language model are the same idea.

## The idea in plain words

Suppose you know two things about every film: how *funny* it is and how *exciting* it is, each from −1 to 1. And about every person, how much they like funny and how much they like exciting. Then you can guess every star:

> multiply funny with likes-funny, multiply exciting with likes-exciting, add both.

A person who loves jokes (+1) and hates tension (−1) will love a comedy (+1, −1): $1 \cdot 1 + (-1)\cdot(-1) = 2$, far above usual. The same person will dislike a thriller.

But nobody has these numbers. Here comes the trick: **start with random numbers, and let the stars correct them.** For each known star, guess it, look at the miss, and nudge the numbers of this person and this film a little, so that the guess gets better. After many rounds, the numbers explain the stars. And then they also give a guess for every blank.

Nobody tells the computer that a column should mean “funny”. It finds whatever scales explain the stars best. That is why they are called *hidden* tastes.

::: analogy Two dials on every person, two dials on every film
Think of a room full of people and films, each with two dials on the front. A bell rings whenever a pair fits badly, and both turn their dials a little. After hours of ringing the room falls silent. Nobody ever wrote labels on the dials, yet afterwards you can read off what they mean.
:::

::: check A film has the hidden numbers (0, 0). What does the model say about it?
It says that the film is neither here nor there on any scale. Every person gets the same guess, apart from their own generosity and the general popularity of the film. This is where a film with very few stars stays, thanks to the penalty.
:::

## See it happen

You are the first row of the table. The films and the other people are invented, the learning is real.

@lab tastes {}

1. Press **Learn** and watch the map. Films and people move until those that fit are close together.
2. Give stars to three more films, then watch your dot and the line with **Its suggestion for you**.
3. Compare the two misses: on the known stars, and on the stars that were hidden from the model.
4. Set the penalty to zero and raise the tastes to 3 or more. The known miss goes down, the hidden miss goes up. You have seen this before: [[overfitting]].

## The mathematics

The guess has four parts:

$$
\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i
$$

::: symbols
$\hat r_{ui}$ | r hat u i | the predicted stars of person $u$ for film $i$
$\mu$ | mu | the average of all stars
$b_u$ | b u | how generous this person is compared with others
$b_i$ | b i | how popular this film is compared with others
$p_u$ | p u | the hidden tastes of the person: a short list of numbers
$q_i$ | q i | the hidden traits of the film: a list of the same length
$p_u^\top q_i$ | p u times q i | the [[dot-product]]: multiply number by number and add. Large if taste and traits point in the same direction
:::

We look for the numbers that make the misses small, with a penalty that keeps them modest:

$$
\min \sum_{(u,i)\ \text{known}} \left(r_{ui} - \hat r_{ui}\right)^2 + \lambda\left(\lVert p_u\rVert^2 + \lVert q_i\rVert^2 + b_u^2 + b_i^2\right)
$$

::: symbols
$\sum_{(u,i)\ \text{known}}$ | sum over known pairs | only cells with stars count. Blanks say nothing
$\lambda$ | lambda | the price of large numbers. It protects people and films with few stars
$\lVert p_u\rVert^2$ | squared length of p u | the sum of the squares of its numbers
:::

One learning step for one star, with the miss $e_{ui} = r_{ui} - \hat r_{ui}$:

$$
p_u \leftarrow p_u + \eta\,(e_{ui}\,q_i - \lambda p_u), \qquad q_i \leftarrow q_i + \eta\,(e_{ui}\,p_u - \lambda q_i)
$$

::: symbols
$e_{ui}$ | e u i | the miss: positive if the guess was too low
$\eta$ | eta | the [[learning-rate]]: how large each nudge is
$\leftarrow$ | becomes | replace the left side by the right side
:::

Read the first rule: if the guess was too low, move the person a little *towards* the film. If it was too high, move them away.

**Where the name comes from.** Put all the $p_u$ into a tall matrix $P$ and all the $q_i$ into a matrix $Q$. The whole table is approximated by the product $P Q^\top$, two thin tables instead of one huge one. For 1 million people, 100,000 films and 50 tastes, that is 55 million numbers instead of 100 billion cells.

## A worked example

The average of all stars is $\mu = 3.6$. You are a little strict, $b_u = -0.2$, the film is popular, $b_i = +0.3$. Your tastes are $p_u = (0.8, -0.5)$, the film has $q_i = (1.0, 0.4)$.

- Dot product: $0.8 \times 1.0 + (-0.5) \times 0.4 = 0.8 - 0.2 = 0.6$.
- Guess: $3.6 - 0.2 + 0.3 + 0.6 = 4.3$ stars.

You gave it 5, so the miss is $e = 0.7$. With $\eta = 0.1$ and no penalty, your first taste becomes $0.8 + 0.1 \times 0.7 \times 1.0 = 0.87$. You have moved a little towards this film.

## Build it from scratch

The same 450 people and 48 films as in the last lesson, and the same hidden fifth.

```python Learn the tastes from the stars
import numpy as np
import pandas as pd

base = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
stars, films = pd.read_csv(base + "ratings.csv"), pd.read_csv(base + "films.csv", index_col="film")
hidden = stars.sample(frac=0.2, random_state=0)
known = stars.drop(hidden.index)

def learn(tastes, rate=0.02, penalty=0.05, rounds=60):
    rng = np.random.default_rng(1)
    mean = known["stars"].mean()
    generous, popular = np.zeros(451), np.zeros(49)
    p, q = rng.normal(0, 0.1, (451, tastes)), rng.normal(0, 0.1, (49, tastes))
    for _ in range(rounds):
        for u, i, r in rng.permutation(known.to_numpy()):
            e = r - (mean + generous[u] + popular[i] + p[u] @ q[i])
            generous[u] += rate * (e - penalty * generous[u])
            popular[i] += rate * (e - penalty * popular[i])
            p[u], q[i] = p[u] + rate * (e * q[i] - penalty * p[u]), q[i] + rate * (e * p[u] - penalty * q[i])

    def miss(t):
        guess = mean + generous[t["person"]] + popular[t["film"]] + np.sum(p[t["person"]] * q[t["film"]], axis=1)
        return np.sqrt(np.mean((guess - t["stars"])**2))
    return miss(known), miss(hidden), q

for tastes in [0, 1, 3, 10, 30]:
    on_known, on_hidden, q = learn(tastes)
    print(f"{tastes:2} tastes: miss on known stars {on_known:.2f}, on hidden stars {on_hidden:.2f}")
    if tastes == 3:
        traits = q

print("\nthe two ends of each hidden taste")
for t in range(3):
    order = np.argsort(traits[1:, t]) + 1
    low, high = [", ".join(films["title"][f] for f in end) for end in (order[:2], order[-2:])]
    print(f"  {low}\n     or {high}")
```

```output
 0 tastes: miss on known stars 0.87, on hidden stars 0.97
 1 tastes: miss on known stars 0.69, on hidden stars 0.87
 3 tastes: miss on known stars 0.42, on hidden stars 0.65
10 tastes: miss on known stars 0.30, on hidden stars 0.69
30 tastes: miss on known stars 0.21, on hidden stars 0.69

the two ends of each hidden taste
  Rocket Summer, Goodnight Robot
     or Midnight at Platform Nine, The Attic Below
  Knuckle Street, The Seventh Alarm
     or Monsoon Letters, The Last Tram Home
  Laugh Track, Half a Biscuit
     or The Witness Tree, Beyond Titan
```

::: lines
def learn … p, q = | Zero for the habits, tiny random numbers for the tastes. If all started at exactly zero, nothing would ever move. Numbering starts at 1, so there is one unused row
for u, i, r in | Walk through the known stars in a new random order each round
e = r - | The miss, with all four parts of the guess
generous[u] += … popular[i] += | Nudge the habits
p[u], q[i] = | Nudge the tastes of the person and the traits of the film. Both in one line, so that each uses the old value of the other
def miss … return np.sqrt | The usual miss in stars, for any list of ratings
for tastes in | No tastes at all, then more and more of them
order = … low, high = | Sort the films along one taste and look at both ends
:::

Three tastes are best: the miss falls from 0.97 to 0.65, clearly better than the 0.75 of the neighbours. With 30 tastes the known stars are learned by heart, and the hidden ones get worse.

Now read the last lines. Look up the films in the table of genres: the first scale runs from family films to horror, the second from action to romance, the third from comedy to drama. Nobody told the program about genres.

## The same thing with a library

Often there are no stars at all, only clicks: watched or not watched. A blank may mean “does not like it” or “has never heard of it”. The library `implicit` treats a click as a strong hint and a blank as a weak one. Install it with `pip install implicit`.

```python From clicks to a list of five
import warnings
import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

warnings.filterwarnings("ignore")
base = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
stars, films = pd.read_csv(base + "ratings.csv"), pd.read_csv(base + "films.csv", index_col="film")

liked = stars[stars["stars"] >= 4]                         # keep only "liked", forget the stars
hidden = liked.groupby("person").sample(1, random_state=0)  # hide one liked film per person
known = liked.drop(hidden.index)
clicks = csr_matrix((np.ones(len(known), "float32"), (known["person"], known["film"])), shape=(451, 49))

model = AlternatingLeastSquares(factors=4, regularization=1, alpha=5, iterations=20, random_state=0)
model.fit(clicks, show_progress=False)
who, target = hidden["person"].to_numpy(), hidden["film"].to_numpy()
lists, _ = model.recommend(who, clicks[who], N=5)
print(f"hidden film among the five suggestions: {np.mean((lists == target[:, None]).any(axis=1)):.0%}")

favourite = np.asarray(clicks.sum(axis=0)).ravel()
hits = [t in np.argsort(-np.where(clicks[w].toarray()[0] > 0, -1, favourite))[:5] for w, t in zip(who, target)]
print(f"suggesting what most people like:       {np.mean(hits):.0%}")

print("\nliked:", ", ".join(films["title"][clicks[7].indices]))
print("suggested:", ", ".join(films["title"][model.recommend(7, clicks[7], N=3)[0]]))
```

```output
hidden film among the five suggestions: 51%
suggesting what most people like:       43%

liked: The Quiet Algorithm, Captain Pepper, Second Moon Rising, Letters to Nobody, Turbo Granny, Saffron Road
suggested: The Clockmaker's Garden, Orbit of Dust, Goodnight Robot
```

::: lines
liked = … hidden = | Pretend we only know what people liked. Hide one such film per person, to test whether the model finds it
clicks = | A sparse table stores only the filled cells. With millions of people, nothing else would fit in memory
model = | `factors` is the number of tastes, `alpha` says how much more a click counts than a blank
lists, _ = | Five suggestions for every person, without what they already liked
favourite = … hits = | The simple rule to beat: the films that most people like, again without the known ones
:::

::: note Alternating least squares
This library does not nudge number by number. If the film traits were known, finding the best tastes of a person would be an ordinary [[ridge|ridge regression]], and the other way round. So it alternates: solve for all people, then for all films, and repeat. Every person can be computed independently, so it runs well on many processors.
:::

## Common mistakes

::: mistake Starting all numbers at zero
Then every nudge is $e \times 0 = 0$, and nothing ever changes. The tastes must begin with small random numbers. You will meet the same rule again with neural networks.
:::

- **Leaving out the habits.** Without $b_u$ and $b_i$ the tastes waste their strength on explaining that some people are generous.
- **Reading too much into one taste.** The scales can be turned and mixed without changing any guess. Sometimes they have a clear meaning, often they do not.
- **Choosing the number of tastes on the known stars.** More tastes always look better there. Use hidden stars.

## Try it yourself

```exercise
{"id":"dot","level":1,"q":"Your tastes are $(0.5, -1.0, 0.2)$, a film has the traits $(1.0, 0.5, 1.0)$. The average is 3.5, and there are no habits. What is the guess?","answer":3.7,"tolerance":0.005,"slips":[{"value":0.2,"say":"That is the dot product. Add the average."},{"value":4.7,"say":"Mind the minus sign of the second taste."}],"hints":["$0.5 \\times 1.0 + (-1.0) \\times 0.5 + 0.2 \\times 1.0$."],"solution":["$0.5 - 0.5 + 0.2 = 0.2$, so the guess is $3.5 + 0.2 = 3.7$ stars."]}
```

```exercise
{"id":"step","level":2,"q":"A person’s taste is $0.4$, the film’s trait is $-0.5$. The guess was 1.2 stars too high, so $e = -1.2$. With $\\eta = 0.1$ and no penalty, what is the new taste?","answer":0.46,"tolerance":0.001,"slips":[{"value":0.34,"say":"Two minus signs: $-1.2 \\times -0.5 = +0.6$."},{"value":0.28,"say":"Multiply the miss by the trait of the film before you add it."}],"hints":["$0.4 + 0.1 \\times (-1.2) \\times (-0.5)$."],"solution":["$0.4 + 0.06 = 0.46$. The film has a negative trait and was liked less than expected, so the taste moves in the positive direction, away from the film."]}
```

```exercise
{"id":"size","level":3,"q":"A service has 200,000 people and 10,000 films, and uses 40 tastes plus one habit per person and per film. How many million numbers does the model store?","answer":8.61,"tolerance":0.02,"slips":[{"value":8.4,"say":"Add the habits: one more number for each person and each film."},{"value":2000,"say":"That is the number of cells in the full table. The model stores only the two thin ones."}],"hints":["Each person and each film has $40 + 1$ numbers.","$210{,}000 \\times 41$."],"solution":["$210{,}000 \\times 41 = 8{,}610{,}000$, or 8.61 million. The full table has 2 billion cells."]}
```

**A larger challenge.** Give the from-scratch model the penalty 0, then 0.2, with 10 tastes each. Draw the two misses for the penalties 0, 0.02, 0.05, 0.1 and 0.2. Where is the sweet spot?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Where do the meanings of the hidden tastes come from?","options":[
  {"t":"Someone labels the films beforehand","why":"No labels are used at all."},
  {"t":"They emerge, because such scales explain the stars best","ok":true,"why":"We often recognise genres afterwards, but the model only cares about small misses."},
  {"t":"From the titles of the films","why":"The model sees only numbers of people and films."}]},
 {"id":"q2","q":"A person has rated a single film. What will the model do with them?","options":[
  {"t":"Learn extreme tastes that explain this star perfectly","why":"The penalty prevents exactly that."},
  {"t":"Refuse to give any guess","why":"It always gives one, thanks to the averages and habits."},
  {"t":"Keep their tastes near zero, so the guesses stay close to the popularity of the films","ok":true,"why":"Little evidence, small numbers. The penalty makes the model modest."}]},
 {"id":"q3","q":"Why does the sum run over known cells only?","options":[
  {"t":"Because blanks are not zeros, and we do not know what belongs there","ok":true,"why":"Counting them as zeros would teach the model that everybody hates what they have not seen."},
  {"t":"Because the computer cannot store blanks","why":"It could. The reason is meaning, not memory."},
  {"t":"Because known cells are more accurate","why":"Stars are noisy as well. But at least they exist."}]}
]
```

## Summary

- Every person and every film gets a short list of numbers. The dot product tells how well they fit.
- The numbers start random and are nudged by each known star.
- Habits first, tastes second, and a penalty for everybody with little evidence.
- With clicks instead of stars, treat a click as strong and a blank as weak evidence.
- The scales are found, not given. Too many of them learn the noise.

A guess for every film is not yet a good list. The next lesson is about [the top of that list](#/learn/ranking).

## Further reading

- [Matrix Factorization Techniques for Recommender Systems](https://datajobs.com/data-science-repo/Recommender-Systems-[Netflix].pdf), Koren, Bell and Volinsky, 2009, by members of the winning team. Easy to read.
- [Collaborative Filtering for Implicit Feedback Datasets](http://yifanhu.net/PUB/cf.pdf), Hu, Koren and Volinsky, 2008, the method behind the library example.
- [implicit: documentation](https://benfred.github.io/implicit/).
