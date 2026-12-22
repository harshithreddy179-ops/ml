## What are we learning?

**Naive Bayes**: classify by adding up evidence, while pretending that every clue is independent of the others. The pretence is false. It works anyway.

After this lesson you can:

- combine several clues into one probability,
- build a spam filter by counting words,
- say why its probabilities are far too sure of themselves.

## Why does it matter?

It learns by counting, so it can train on a million messages in seconds, and it needs few examples. It was the first widely successful spam filter, and is still the baseline that any new text classifier has to beat.

## The idea in plain words

You receive a message with the word “prize”. How often does “prize” appear in spam, and how often in normal mail? If it is ten times as common in spam, that is evidence, by a factor of ten.

Do this for every word and multiply the factors. Finally, multiply by how common spam is to begin with.

Multiplying is only right if the clues are independent. They are not: “cash” and “prize” arrive together. That is the naive part.

::: analogy Witnesses who talked to each other
Two witnesses tell the same story. If they saw it independently, that is strong evidence. If one told the other, it is one witness counted twice. Naive Bayes always counts them twice. So it often picks the right suspect, but is far too sure about it.
:::

## See it happen

Six spam messages, six normal ones. Every bar comes from counting them.

@lab words {}

1. Type a word that appears in both piles. Its bar is short.
2. Turn off smoothing and type “prize lunch”. Two infinities meet and the sum breaks.
3. Can you write something about winning money that passes as normal?

## The mathematics

[Bayes’ theorem](#/learn/probability-and-bayes) for a class $c$ and features $x_1,\dots,x_d$:

$$
P(c\mid x_1,\dots,x_d)\ \propto\ P(c)\,P(x_1,\dots,x_d\mid c)
$$

::: symbols
$c$ | c | a class, such as spam
$x_1,\dots,x_d$ | x one to x d | the clues, such as the words of a message
$\propto$ | is proportional to | equal up to a factor that is the same for every class. It cannot change who wins
$P(c)$ | the prior of c | how common this class is before you have read anything
:::

The last factor is hopeless to estimate: no two messages are the same. The naive assumption breaks it into small pieces:

$$
P(x_1,\dots,x_d\mid c)\approx\prod_{j=1}^{d}P(x_j\mid c)
$$

::: symbols
$\prod_{j=1}^{d}$ | the product over j | like the large sigma, but multiply instead of adding
$P(x_j\mid c)$ | the probability of clue j, given c | how often this clue turns up in class $c$
$\approx$ | is about | this sign is the naive step
:::

Products of many small numbers become 0 in a computer, so add logarithms:

::: check A message contains not a single known word. What does the filter answer?
The prior. With no clues nothing is added, and the score is only $\ln P(c)$. If 16% of all mail is spam, it says 16%. That is exactly right: no evidence, no change of mind.
:::

$$
\text{score}(c)=\ln P(c)+\sum_{j}\ln P(x_j\mid c)
$$

::: symbols
$\ln$ | the natural logarithm of | turns multiplying into adding, because $\ln(ab) = \ln a + \ln b$
$\text{score}(c)$ | the score of c | the larger it is, the more probable the class. The order stays the same as before the logarithm
:::

For **words**, count them and add 1 to every count, which is called [[smoothing]]. $V$ is the number of different words:

$$
P(w\mid c)=\frac{\text{count}(w,c)+1}{\text{all words in }c+V}
$$

::: symbols
$\text{count}(w,c)$ | the count of w in c | how often the word $w$ occurs in the messages of class $c$
$V$ | V | the number of different words. Each gets one extra count, so $V$ is added below the line
:::

For **measurements**, assume a bell curve per class and feature, with the mean and variance of that class. This is Gaussian naive Bayes.

## A worked example

Spam: 4 messages, 20 words in total, “free” appears 5 times, “lunch” never.
Normal: 6 messages, 30 words, “free” once, “lunch” 4 times. $V=25$ different words.

The message is “free lunch”.

$$
\text{spam: } 0.4\cdot\frac{5+1}{20+25}\cdot\frac{0+1}{45}=0.4\cdot0.133\cdot0.022=0.00119
$$

$$
\text{normal: } 0.6\cdot\frac{1+1}{30+25}\cdot\frac{4+1}{55}=0.6\cdot0.036\cdot0.091=0.00198
$$

Spam gets $0.00119/(0.00119+0.00198)=37\%$. Without smoothing, “lunch” would have made spam impossible, whatever the rest of the message said.

## Build it from scratch

```python A spam filter from counting
from collections import Counter
from math import exp, log

spam = ["win a free prize now", "free cash call now", "claim your prize call today"]
fine = ["are you free for lunch today", "call me when you are home", "can you send the notes"]

counts = {"spam": Counter(" ".join(spam).split()), "fine": Counter(" ".join(fine).split())}
prior = {"spam": len(spam) / 6, "fine": len(fine) / 6}
vocabulary = set(counts["spam"]) | set(counts["fine"])

def score(text, kind):
    total = sum(counts[kind].values()) + len(vocabulary)
    return log(prior[kind]) + sum(log((counts[kind][w] + 1) / total) for w in text.split() if w in vocabulary)

for text in ["free prize", "are you free", "call me today", "claim the notes"]:
    s, f = score(text, "spam"), score(text, "fine")
    print(f"{text:16} spam {1 / (1 + exp(f - s)):.2f}")
```

```output
free prize       spam 0.84
are you free     spam 0.14
call me today    spam 0.49
claim the notes  spam 0.39
```

::: lines
spam = … fine = | Three messages of each kind
counts = | Put the messages of each kind together and count their words
prior = … vocabulary = | How common each kind is, and the set of all different words
def score … return log | The formula with logarithms. Words that never occurred in training are skipped
for text in … print(f"{text | The sigmoid of the difference between the two scores is the probability of spam
:::

## The same thing with a library

```python Two thousand real messages
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/messages.csv")
A, B, a, b = train_test_split(df["text"], df["kind"] == "spam", stratify=df["kind"], random_state=0)
model = make_pipeline(CountVectorizer(), MultinomialNB()).fit(A, a)
p = model.predict(B)
print("spam share", round(b.mean(), 3))
print(confusion_matrix(b, p))
print("precision", round(precision_score(b, p), 3), " recall", round(recall_score(b, p), 3))

words, bayes = model[0].get_feature_names_out(), model[1]
evidence = pd.Series(bayes.feature_log_prob_[1] - bayes.feature_log_prob_[0], index=words).sort_values()
print("speaks for spam:", *evidence.index[-8:][::-1])
print("speaks against it:", *evidence.index[:8])
```

```output
spam share 0.157
[[450   0]
 [ 10  74]]
precision 1.0  recall 0.881
speaks for spam: nokia tone uk 150p co 16 claim tones
speaks against it: gt lt was he lor still da she
```

::: lines
df = … A, B, a, b = | Real text messages. The label is true for spam
model = | `CountVectorizer` turns every message into word counts, and `MultinomialNB` is naive Bayes for counts
p = … print("precision" | Not one false alarm, and 10 of the 84 spam messages missed
words, bayes = … evidence = | For each word: its logarithm in spam minus its logarithm in normal mail
print("speaks for spam:" … print("speaks against it:" | The strongest words at both ends
:::

The model was trained in a fraction of a second, by counting. The words it found are its explanation, and they show a flaw in the data: `gt` and `lt` are leftovers of web codes for > and <, which happen to sit in the normal messages only. Always read what a model has learned.

## Common mistakes

::: mistake Believing its probabilities
Because related clues are counted as if they were separate, naive Bayes gives answers such as 0.9999 far too easily. Trust the ranking more than the number.
:::

- **No smoothing.** One word never seen in a class gives it a probability of zero for ever.
- **Bell curves for data that is not bell-shaped.** Take a logarithm first, or cut the values into ranges.
- **Forgetting the prior.** If spam is rare, the evidence has to be stronger.

**Strengths:** fast, needs little data, handles thousands of features, easy to read. **Weaknesses:** ignores combinations of features, and is overconfident. **Use it** as a first model for text and for many small independent clues. **It fails** when the *combination* carries the meaning. On the “Opposite corners” data in the [classifier laboratory](#/playground/classifiers), each feature alone says nothing, so it can do no better than guess.

## Try it yourself

```exercise
{"id":"smooth","level":1,"q":"A word was never seen in spam. Spam has 80 words in total, and the vocabulary has 20. What is its smoothed probability in spam (add 1)?","answer":0.01,"tolerance":0.0001,"slips":[{"value":0,"say":"Smoothing gives every word a count of at least 1."},{"value":0.0125,"say":"Add the size of the vocabulary to the total as well."}],"hints":["(0 + 1) / (80 + 20)"],"solution":["1/100 = 0.01"]}
```

```exercise
{"id":"odds","level":2,"q":"Before reading, spam and normal mail are equally likely. One word is 6 times as common in spam, another is 2 times as common in normal mail. What is the probability of spam?","answer":0.75,"tolerance":0.001,"slips":[{"value":3,"say":"Those are the odds, 3 to 1. Turn them into a probability."},{"value":0.857,"say":"You used only the first word."}],"hints":["Odds: 6 × ½ = 3 to 1"],"solution":["3/(3+1) = 0.75"]}
```

```exercise
{"id":"prior","level":3,"q":"Only 20% of all mail is spam. One word is 8 times as common in spam, another is 3 times as common in normal mail. What is the probability of spam?","answer":0.4,"tolerance":0.002,"slips":[{"value":0.727,"say":"You started from equal chances. Before reading, the odds are only 1 to 4."},{"value":0.667,"say":"Those are the odds. Turn them into a probability: odds / (1 + odds)."}],"hints":["The odds before reading are 0.2 / 0.8 = 1/4.","Multiply by 8 and divide by 3."],"solution":["Odds: $\\tfrac14 \\times 8 \\times \\tfrac13 = \\tfrac23$.","Probability: $\\tfrac23 / (1 + \\tfrac23) = 0.4$. Even a strong word is not enough when spam is rare and another word speaks against it."]}
```

**A larger challenge.** In the notebook, read the ten spam messages that the model missed. What do they have in common? Then let it count pairs of words as well, with `CountVectorizer(ngram_range=(1, 2))`. How many are still missed, and does a false alarm appear?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What exactly is naive about naive Bayes?","options":[
  {"t":"It assumes that all classes are equally common","why":"The prior takes care of that."},
  {"t":"It assumes that features are independent within each class","ok":true,"why":"Then the joint probability is a product of single ones."},
  {"t":"It uses a simplified version of Bayes’ theorem","why":"The theorem is used exactly. The simplification is in one of its factors."}]},
 {"id":"q2","q":"A spammer adds the words “lunch home class” to the message. What happens?","options":[
  {"t":"The harmless words lower the spam score","ok":true,"why":"Evidence is summed, so it can be outvoted. This trick is called good-word stuffing."},
  {"t":"Nothing, spam words always win","why":"No word has a veto once counts are smoothed."},
  {"t":"The model refuses to answer","why":"It simply adds everything up."}]},
 {"id":"q3","q":"Why add logarithms instead of multiplying probabilities?","options":[
  {"t":"It gives a different, better ranking","why":"The order is exactly the same."},
  {"t":"It removes the need for smoothing","why":"The logarithm of zero is still a problem."},
  {"t":"Products of hundreds of small numbers become zero in a computer","ok":true,"why":"Sums of logarithms stay in a comfortable range."}]}
]
```

## Summary

- Count, multiply, normalise. Or add logarithms.
- The independence assumption is wrong and useful.
- Smooth the counts.
- Trust the decision more than the probability.

## Further reading

- [Jurafsky and Martin, Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), the chapter on naive Bayes. Free drafts.
- [Domingos and Pazzani, On the Optimality of the Simple Bayesian Classifier under Zero-One Loss](https://doi.org/10.1023/A:1007413511361), on why it works although the assumption is wrong.
