## The problem

Here are 4,000 sentences from real film reviews. Half of them praise, half of them complain. Teach the computer to tell them apart. Then do the part that most people skip: find out *which* sentences fool it, and why.

Do not expect 95%. A single sentence is often not enough, even for people. What does “this is recommended only for those under 20” mean to you?

## What you need

[Naive Bayes](#/learn/naive-bayes), [logistic regression](#/learn/logistic-regression) and [learning from mistakes](#/learn/error-analysis). About two hours.

## The data

[reviews.csv](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/reviews.csv) has two columns: `positive` (1 for praise, 0 for complaint) and `text`. The sentences come from the *movie review data* that Bo Pang and Lillian Lee of Cornell University published in 2005. We picked 4,000 of them at random. Everything is in small letters, with spaces around the punctuation.

## What you will have at the end

A model that is right for about three sentences out of four, a list of the words it relies on, a list of its most embarrassing mistakes, and your own explanation for them.

## Step by step

1. **Read 20 sentences** and guess before you look at the answer. Write down your own score. That is a fair target for the machine.
2. **Build a rival without learning.** Write down ten good and ten bad words. Count both in each sentence. You will notice that most sentences contain none of your words. So the list cannot say anything about them.
3. **Let the computer find the words.** Turn each sentence into word counts, and train naive Bayes or logistic regression on 3,200 sentences. Test on the other 800. Between 72% and 76% is what this method can do with this much data.
4. **Look inside.** Print the words that speak most for praise and most for complaint. Some are obvious. Others will surprise you.
5. **Collect the mistakes,** the surest first. Read at least 20.
6. **Sort them** into groups with names of your own, such as “a compliment, then a but”, “irony”, “the label is odd”.

::: check A sentence says “the biggest problem with this movie is that it's not nearly long enough”. What does the model see, and what does a person see?
The model sees *problem*, *not* and *enough*, all of them words of complaint, and adds them up. A person understands the whole: the film was so good that it ended too soon. Counting words loses the order, and with it the joke.
:::

## The mathematics

Naive Bayes gives every word a weight, the logarithm of how much more often it appears in praise than in complaint:

$$
w_{\text{word}} = \ln\frac{P(\text{word} \mid \text{praise})}{P(\text{word} \mid \text{complaint})}
$$

::: symbols
$w_{\text{word}}$ | w of the word | the weight: above 0 speaks for praise, below 0 for complaint
$P(\text{word} \mid \text{praise})$ | P of the word, given praise | how large a share of all words in the praising sentences this word has
$\ln$ | natural logarithm | turns “twice as often” into +0.69 and “half as often” into −0.69
:::

The score of a sentence is the sum of the weights of its words. If the sum is above 0, the answer is praise. (Both kinds are equally common here, so there is nothing to add for the starting point.)

## Starter code

```starter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/reviews.csv"

def votes(text, good, bad):
    """How many good words minus how many bad words does the text contain?"""
    # your code
    return 0

def train(texts, positive):
    """Return a trained model that takes a list of texts."""
    # your code: which words, single words or pairs?
    return make_pipeline(CountVectorizer(max_features=50), MultinomialNB()).fit(texts, positive)

def telling_words(model, n=20):
    """Return two lists: the n strongest words for complaint, and the n strongest for praise."""
    # your code
    return [], []

def surest_mistakes(model, texts, positive, n=10):
    """Return the positions of n wrong answers, the surest ones first."""
    # your code
    return []
```

```tests
from sklearn.model_selection import train_test_split
df = pd.read_csv(URL)
known, new = train_test_split(df, test_size=800, stratify=df["positive"], random_state=0)
assert votes("a good , good film with a dull end", {"good"}, {"dull"}) == 1, "check votes"
model = train(known["text"], known["positive"])
right = model.score(new["text"], new["positive"])
assert right > 0.72, f"{right:.1%} correct, aim for more than 72%"
complaint, praise = telling_words(model, 200)
assert len(complaint) == len(praise) == 200, "return n words for each side"
assert "boring" in complaint and "powerful" in praise, "the two lists do not look right"
wrong = list(surest_mistakes(model, new["text"], new["positive"], 10))
p, truth = model.predict_proba(new["text"])[:, 1], new["positive"].to_numpy()
assert len(set(wrong)) == 10 and all((p[i] > 0.5) != (truth[i] == 1) for i in wrong), "return only wrong answers"
sure = np.abs(p[wrong] - 0.5)
assert np.all(np.diff(sure) <= 1e-12) and sure[0] == np.abs(p - 0.5)[(p > 0.5) != (truth == 1)].max(), "the surest first"
print(f"All tests passed. {right:.1%} of 800 new sentences correct")
```

## Hints

::: hint How do I count words in a sentence?
`text.split()` gives a list of words. Then `sum(w in good for w in text.split())`.
:::
::: hint My model is below 72%
Do not limit the number of words. Pairs of words help a little: `CountVectorizer(ngram_range=(1, 2))` also counts “too long” and “not funny”.
:::
::: hint Where are the weights of the words?
In a pipeline, `model[0].get_feature_names_out()` gives the words and `model[1]` the classifier. Naive Bayes keeps the logarithms in `feature_log_prob_`, first row complaint, second row praise. Subtract them. For logistic regression, use `coef_[0]`.
:::
::: hint How do I sort only the wrong ones?
Find their positions with `np.flatnonzero(wrong)`, then sort these positions by how far the chance is from 0.5.
:::
::: solution One solution, once you have tried
```python One solution
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/reviews.csv"

def votes(text, good, bad):
    words = text.split()
    return sum(w in good for w in words) - sum(w in bad for w in words)

def train(texts, positive):
    return make_pipeline(CountVectorizer(ngram_range=(1, 2)), MultinomialNB()).fit(texts, positive)

def telling_words(model, n=20):
    words = model[0].get_feature_names_out()
    weight = model[1].feature_log_prob_[1] - model[1].feature_log_prob_[0]
    order = np.argsort(weight, kind="stable")
    return list(words[order[:n]]), list(words[order[::-1][:n]])

def surest_mistakes(model, texts, positive, n=10):
    p = model.predict_proba(texts)[:, 1]
    wrong = np.flatnonzero((p > 0.5) != (np.asarray(positive) == 1))
    return wrong[np.argsort(-np.abs(p[wrong] - 0.5))][:n]

df = pd.read_csv(URL)
known, new = train_test_split(df, test_size=800, stratify=df["positive"], random_state=0)
good = set("good great best funny beautiful moving brilliant enjoyable powerful wonderful".split())
bad = set("bad worst dull boring stupid mess fails predictable flat awful".split())
v = new["text"].map(lambda t: votes(t, good, bad))
print(f"word list: has an opinion on {np.mean(v != 0):.0%} of the sentences, "
      f"right in {np.mean((v > 0)[v != 0] == (new['positive'] == 1)[v != 0]):.0%} of those")

model = train(known["text"], known["positive"])
complaint, praise = telling_words(model, 6)
print("complaint:", ", ".join(complaint))
print("praise:   ", ", ".join(praise))
for i in surest_mistakes(model, new["text"], new["positive"], 60):
    if len(new["text"].iloc[i]) < 80:
        print("praise   " if new["positive"].iloc[i] else "complaint", "|", new["text"].iloc[i])
```

```output
word list: has an opinion on 17% of the sentences, right in 77% of those
complaint: boring, flat, too many, mess, joke, minutes of
praise:    powerful, brings, provides, strange, portrait, poignant
praise    | the biggest problem with this movie is that it's not nearly long enough .
praise    | there's no reason to miss interview with the assassin
complaint | it uses the pain and violence of war as background material for color .
praise    | this is not a retread of " dead poets' society . "
complaint | like the tuck family themselves , this movie just goes on and on and on and on
praise    | as green-guts monster movies go , it's a beaut .
praise    | fans of nijinsky will savor every minute of cox's work .
complaint | lacks heart , depth and , most of all , purpose .
```
:::

## Common mistakes

- **Stopping at the score.** The number tells you *that* it fails. Only reading tells you *why*.
- **Choosing words with the test sentences.** If you add words to your list because you saw them in the test, the score is no longer honest.
- **Blaming the model for everything.** Some sentences have a doubtful label. Count them. They set a limit that no model can pass.
- **Trusting a word because it is on the list.** With 3,200 sentences, a word that appears four times, always in praise, looks strong. It may be an accident.

## Take it further

- Let the model stay silent when it is unsure. How right is it on the fifth of the sentences where it is surest?
- Train with 100, 300, 1,000 and 3,200 sentences and draw the [learning curve](#/learn/overfitting). Would more data help?
- Come back after the lessons on [transformers](#/courses/m17). Models that read the order of the words do much better on exactly these sentences.
