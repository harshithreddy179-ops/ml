## What are we learning?

How a text is cut into pieces before a language model sees it, and why these pieces explain so many strange things about language models.

After this lesson you can:

- cut a text into [[tokenization|tokens]] by hand, with the method that nearly all large models use,
- write this method yourself in thirty lines of Python,
- estimate how many tokens a text has, and what it costs,
- explain why a model that writes poems cannot count the letters in a word.

## Why does it matter?

A language model never sees letters. It sees a list of numbers, one for each [[tokenization|token]]. You pay by the token, the memory of a model is measured in tokens, and its speed is given in tokens per second. If you do not know what a token is, half of the documentation about language models is unreadable.

## The idea in plain words

A model needs a fixed list of pieces, its **vocabulary**. Every piece has a number. How big should the pieces be?

- **Whole words?** Then the list is endless. Every name, every typing error and every new word is missing.
- **Single letters?** Then the list is short, and nothing is ever missing. But a text becomes a very long chain, and the model needs a lot of work just to learn that `t`, `h`, `e` belong together.

The answer lies between the two: **frequent words get a piece of their own, rare words are put together from parts.** “the” is one token. “fisherman” may be `fish` + `erman`. And in the worst case there are always the single letters.

Nobody writes this list by hand. It is learned from a large text with a method that is almost too simple, **byte pair encoding**:

1. Start with single letters.
2. Count which two neighbours stand together most often.
3. Join them into a new piece.
4. Repeat, some ten thousand times.

::: analogy A box of rubber stamps
You print a newspaper with stamps. At first you have one stamp for each letter. Every day you look at which two stamps you pressed one after the other most often, and have them made into a single new one. After a month you own stamps for “the”, “ing” and “and”, and you print much faster. A new word is no problem: you still have the letters.
:::

## See it happen

@lab pieces

1. Learn joins one by one. Which pair is joined first, and why?
2. Open the second part and type your name, a long number and a sentence in your own language. How many tokens does each one need?
3. Type ten words of English without a typing error, then with three. What happens to the number of tokens?

## The mathematics

There is only one rule. In every round, take the pair $(a, b)$ that occurs most often:

$$
(a^*, b^*) = \underset{a,\,b}{\arg\max}\;\; \text{count}(a, b)
$$

Each time the pair occurs, two tokens become one. So the text gets shorter by exactly this count:

$$
n_{\text{new}} = n_{\text{old}} - \text{count}(a^*, b^*)
$$

::: symbols
$(a, b)$ | a and b | two pieces that stand next to each other
$\arg\max$ | arg max | “the one that gives the largest value”. Not the value itself, but the pair that reaches it
$(a^*, b^*)$ | a star, b star | the winning pair of this round
$n$ | n | the length of the text in tokens
:::

GPT-2 made 50,000 such joins. It started with 256 pieces, one for each possible value of a byte, so that every character of every language can be written somehow. Together with one special token for “end of the text” that makes $256 + 50{,}000 + 1 = 50{,}257$ tokens.

::: check Why does the first join save far more tokens than the thousandth?
The most frequent pair comes first. In English that is something like `t` + `h` or `e` + space, and it occurs all the time. A thousand rounds later only rare pairs are left, and each of them saves very little.
:::

## A worked example

Our whole text consists of these words: *rain* 4 times, *train* twice, *ran* 3 times and *in* once. We start with single letters, so with $16 + 10 + 9 + 2 = 37$ tokens.

| Round | The best pairs | Join | Tokens |
|---|---|---|---|
| start | | | 37 |
| 1 | `r`+`a` 9, `i`+`n` 7, `a`+`i` 6 | `ra` | 28 |
| 2 | `i`+`n` 7, `ra`+`i` 6, `ra`+`n` 3 | `in` | 21 |
| 3 | `ra`+`in` 6, `ra`+`n` 3, `t`+`ra` 2 | `rain` | 15 |
| 4 | `ra`+`n` 3, `t`+`rain` 2 | `ran` | 12 |

Now *train* is written as `t` + `rain`: two tokens instead of five. The method has found a word inside a word, without knowing a single word of English. It only counted.

## Build it from scratch

We learn 200 joins from three children’s books.

```python Learn the joins from a book
import re
from collections import Counter
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/stories.txt"
text = urlopen(URL).read().decode().lower()
words = Counter(re.findall(r" ?[a-z]+|[^a-z]", text))
parts = {w: list(w) for w in words}

def join(pieces, a, b):
    out = []
    for piece in pieces:
        if out and out[-1] == a and piece == b:
            out[-1] = a + b
        else:
            out.append(piece)
    return out

def length():
    return sum(n * len(parts[w]) for w, n in words.items())

def encode(word, joins):
    pieces = list(word)
    for a, b in joins:
        pieces = join(pieces, a, b)
    return pieces

print(f"{'joins':>5} {'tokens':>8}")
joins = []
for step in range(201):
    if step in (0, 1, 10, 50, 100, 200):
        print(f"{step:5} {length():8,}")
    pairs = Counter()
    for w, n in words.items():
        for pair in zip(parts[w], parts[w][1:]):
            pairs[pair] += n
    a, b = pairs.most_common(1)[0][0]
    joins.append((a, b))
    for w in words:
        parts[w] = join(parts[w], a, b)

print("first joins:", [a + b for a, b in joins[:8]])
for word in [" there", " fisherman", " robotics"]:
    print(repr(word), "->", encode(word, joins))
```

```output
joins   tokens
    0  464,952
    1  450,597
   10  387,545
   50  293,134
  100  249,232
  200  212,678
first joins: [' t', 'he', ' a', ' the', ' s', ' w', 'in', 'nd']
' there' -> [' there']
' fisherman' -> [' f', 'is', 'her', 'm', 'an']
' robotics' -> [' r', 'o', 'b', 'ot', 'i', 'c', 's']
```

::: lines
words = Counter( … text)) | Cut the text into words. A space belongs to the word that follows it. We count each word only once and remember how often it occurs, which saves a lot of work
def join … return out | Walk through a list of pieces and glue every `a` that is followed by a `b`
def encode … return pieces | Cut up a new word: apply all joins, in the order in which they were learned
pairs = Counter() … pairs[pair] += n | Count all neighbours in the whole text
a, b = pairs.most_common(1)[0][0] | The winner of this round
parts[w] = join(parts[w], a, b) | Use the new piece everywhere
:::

After 200 joins the text needs less than half of the tokens. “there” has become a piece of its own. “robotics” never occurs in these books, and still nothing is missing: it is put together from parts.

## The same thing with a library

Hugging Face’s library `tokenizers` does the same in a fraction of the time. We learn 4,000 tokens from the same books and then test it on three sentences with the same meaning.

```python A tokenizer of our own
from urllib.request import urlopen

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/stories.txt"
text = urlopen(URL).read().decode()
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(
    vocab_size=4000, show_progress=False,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator([text], trainer)

print("vocabulary:", tok.get_vocab_size())
print(tok.encode("The fisherman went home.").tokens)
for line in ["The king went home.", "Der König ging nach Hause.", "राजा घर गया।"]:
    n = len(tok.encode(line).ids)
    print(f"{n:3} tokens for {len(line.split())} words: {line}")
```

```output
vocabulary: 4000
['The', 'Ġfisher', 'man', 'Ġwent', 'Ġhome', '.']
  5 tokens for 4 words: The king went home.
 14 tokens for 5 words: Der König ging nach Hause.
 32 tokens for 3 words: राजा घर गया।
```

::: lines
models.BPE() | Byte pair encoding, still empty
pre_tokenizers.ByteLevel | Work with bytes instead of letters. Then every script of the world can be written
vocab_size=4000 | Stop when there are 4,000 tokens
tok.train_from_iterator([text], trainer) | Learn the joins
tok.encode( | Cut up a text. `ids` are the numbers, `tokens` the pieces
:::

The sign `Ġ` is how this library shows a space at the beginning of a token.

Look at the last lines. The tokenizer has only seen English. German falls into many small parts, and Hindi into single bytes, three for each letter. The model has to read and write all of them, one after the other.

This is not only a problem of our toy. We counted the tokens of the same text, the Universal Declaration of Human Rights, with three published tokenizers of OpenAI:

| Language | GPT-2 (2019) | cl100k (2023) | o200k (2024) |
|---|---|---|---|
| English | 1,570 | 1,525 | 1,524 |
| Chinese | 4,323 | 2,556 | 1,739 |
| Hindi | 13,371 | 8,349 | 2,424 |
| Tamil | 29,544 | 14,810 | 3,819 |

With GPT-2, the same text needs 19 times as many tokens in Tamil as in English. Newer tokenizers learned their joins from more languages and are much fairer, but not yet fair.

## Common mistakes

::: mistake Asking for letters and expecting the model to see them
“How many r are in *strawberry*?” For the model this is a question about numbers such as 41 and 15,717. It can only have learned by heart how a token is spelled. For work on letters, let the model write a line of code instead.
:::

- **Counting words and calling them tokens.** In English, 100 tokens are roughly 75 words. In other languages, and for code or numbers, the ratio is quite different. Count with the real tokenizer.
- **Mixing tokenizers.** Every model has its own list. Number 500 means something else in each of them.
- **A space at the end of a prompt.** The space usually belongs to the *next* token. A lonely space at the end forces the model into an unusual start.
- **Comparing prices per token of two models.** If one of them needs a third fewer tokens for your text, its price per token may be higher and your bill still lower.

## Try it yourself

```exercise
{"id":"join","level":1,"q":"A text has 1,200 tokens. The most frequent pair occurs 85 times. How many tokens are left after this join?","answer":1115,"tolerance":0.5,"slips":[{"value":1030,"say":"Two tokens become one, so each join saves one token, not two."},{"value":1285,"say":"A join makes the text shorter, not longer."}],"hints":["Each time, two tokens turn into one. How many tokens does that save?"],"solution":["Each of the 85 places saves one token: $1200 - 85 = 1115$."]}
```

```exercise
{"id":"price","level":2,"q":"A service charges 2 rupees for 1,000 tokens. The same text has 1,570 tokens in English and 13,371 in Hindi. How many rupees more does the Hindi version cost?","answer":23.6,"tolerance":0.06,"slips":[{"value":26.74,"say":"That is the whole price of the Hindi text. The question asks for the difference."},{"value":11.8,"say":"You forgot that 1,000 tokens cost 2 rupees, not 1."}],"hints":["How many more tokens are there?","$13{,}371 - 1{,}570 = 11{,}801$"],"solution":["$11{,}801$ more tokens are $11.801$ thousand. $11.801 \\times 2 = 23.6$ rupees."]}
```

```exercise
{"id":"byhand","level":3,"q":"A text consists of *salt* 3 times, *malt* twice, *sail* 4 times and *mail* twice. You start with letters and make three joins. How many tokens are left?","answer":26,"tolerance":0.1,"slips":[{"value":31,"say":"You stopped after two joins."},{"value":44,"say":"That is the number of letters at the beginning."}],"hints":["At the start there are $4 \\times 11 = 44$ letters.","Round 1: `s`+`a` occurs 7 times. Count again after this join, because some pairs have disappeared.","Round 2: `i`+`l` occurs 6 times. Round 3: `l`+`t` occurs 5 times."],"solution":["$44 - 7 = 37$ after `sa`.","$37 - 6 = 31$ after `il`.","$31 - 5 = 26$ after `lt`."]}
```

**A larger challenge.** Take our program from above and learn 200 joins from a text in your own language. Then cut up an English sentence with them. Which of the two languages is treated unfairly now?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why do language models not simply use whole words as tokens?","options":[
  {"t":"Words are too long for a computer","why":"Length is no problem. A token is only a number."},
  {"t":"There would always be words that are missing from the list","ok":true,"why":"Names, typing errors and new words never end. Parts of words can build them all."},
  {"t":"Words have no meaning for a computer","why":"Neither do parts of words. The meaning comes later, from the training."}]},
 {"id":"q2","q":"What does byte pair encoding know about grammar?","options":[
  {"t":"Nothing. It only counts which pieces stand next to each other","ok":true,"why":"That it still finds endings such as “ing” shows how regular language is."},
  {"t":"It knows prefixes and endings","why":"It often finds them, but only because they are frequent."},
  {"t":"It uses a dictionary","why":"There is none. The only source is the text itself."}]},
 {"id":"q3","q":"The same text costs three times as much in language B as in language A. What is the most likely reason?","options":[
  {"t":"Language B has a more difficult grammar","why":"The grammar plays no role for the price."},
  {"t":"The model has to think longer in language B","why":"The work for each token is the same."},
  {"t":"The tokenizer saw little of language B, so its words fall into many small pieces","ok":true,"why":"You pay by the token, and rare languages get no pieces of their own."}]}
]
```

## Summary

- A token is a piece of text with a number. Models read, write and are paid in tokens.
- Byte pair encoding: join the most frequent pair of neighbours, again and again.
- Frequent words are one token. Rare words are put together from parts, and nothing is ever missing.
- Letters, spelling, and fairness between languages: many odd weaknesses begin here, before the model has calculated anything.

## Further reading

- Sennrich, Haddow and Birch, [Neural machine translation of rare words with subword units](https://arxiv.org/abs/1508.07909) (2016), which brought byte pair encoding to language models
- Petrov and others, [Language model tokenizers introduce unfairness between languages](https://arxiv.org/abs/2305.15425) (2023)
- [Hugging Face: summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary)
