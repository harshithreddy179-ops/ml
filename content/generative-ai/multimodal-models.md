## What are we learning?

How a model connects pictures with words, so that you can search photographs with a sentence.

After this lesson you can:

- explain how pictures and sentences get into the same space of arrows,
- train such a pair of networks yourself in a few seconds,
- recognize things in photographs without a single training example of your own,
- say what these models are blind to.

## Why does it matter?

Until about 2020, a network that recognized cats knew nothing but the classes it was trained for. Then researchers let a network read hundreds of millions of pictures *with their captions* from the internet. The result, CLIP, recognized things that nobody had ever prepared as a class. The same idea is inside picture search, inside programs that paint pictures from a sentence, and inside assistants that can look at a photo.

## The idea in plain words

We need two networks. An *eye* turns a picture into an arrow. An *ear* turns a sentence into an arrow. Both arrows have the same length and live in the same space.

Now take a small pile of pictures with their captions. The rule is simple: **the arrow of a picture should point in the same direction as the arrow of its own caption, and away from the captions of all the others.** Nobody has to say what a dog is. The pile contains the answer: some captions fit, the others do not. This is called [[contrastive-learning|contrastive learning]].

Afterwards, you can compare any picture with any sentence. Write “a photo of a cat” and “a photo of a dog”, look which arrow is closer, and you have a classifier. Without training. This is called [[zero-shot]].

::: analogy The game of pairs
Forty cards lie on the table, twenty with pictures, twenty with sentences. You do not know the language on the cards. But whoever plays a thousand rounds and is told every time which cards belong together, slowly learns which word goes with fur and which with wheels.
:::

## See it happen

@lab pairs

1. Ask for a dog with a ball, then for a dog **without** a ball. Compare the first four photographs.
2. In *Name the breed*, find a photograph with a wrong answer. Does another sentence around the name repair it?
3. In *How it learns*, start with a sharpness of 30, then with 3. Which one gets stuck more often?

## The mathematics

For a pile of $n$ pairs we calculate a table of cosines. $s_{ij}$ compares picture $i$ with sentence $j$. In every row, the right sentence should win. That is an ordinary classification with $n$ classes:

$$
L_{\text{rows}} = -\frac{1}{n} \sum_{i=1}^{n} \log \frac{e^{\,\tau s_{ii}}}{\sum_{j} e^{\,\tau s_{ij}}}
$$

The same is done for the columns, and both are averaged.

::: symbols
$s_{ij}$ | s i j | the cosine between picture $i$ and sentence $j$
$s_{ii}$ | s i i | the cosine of a true pair. They stand on the diagonal of the table
$\tau$ | tau | the sharpness. It makes small differences count, and it is learned as well
$n$ | n | the number of pairs in the pile. More pairs mean a harder and better game
:::

::: check Why does the game get better with a larger pile?
With two pairs, it is enough to tell a dog from a car. With thousands of pairs there are other dogs in the pile, so the arrows have to express *which* dog. CLIP used piles of 32,768 pairs.
:::

## A worked example

Two pairs, and $\tau = 5$. The cosines are:

| | “a dog” | “a car” |
|---|---|---|
| Picture of a dog | 0.8 | 0.3 |
| Picture of a car | 0.2 | 0.6 |

1. First row: $e^{5 \times 0.8} = 54.6$ and $e^{5 \times 0.3} = 4.5$. The right sentence gets $54.6 / 59.1 = 92$%.
2. Second row: $e^{1} = 2.7$ and $e^{3} = 20.1$. The right sentence gets $88$%.
3. Columns: “a dog” finds its picture with $54.6 / 57.3 = 95$%, “a car” with $20.1 / 24.6 = 82$%.
4. The loss is the average of $-\log$ of these four numbers: $0.11$. It would be 0.69 if everything were guessed.

## Build it from scratch

Our pictures are handwritten digits. The sentences have two facts: how thick the pen was, and which digit it is. And we play a trick: during training, the model never sees a *thick two*, a *thick four* or a *thin seven*. Does it understand them all the same?

```python An eye and an ear learn together
import io
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
data = np.load(io.BytesIO(urlopen(URL + "digits28.npz").read()))
digits = "zero one two three four five six seven eight nine".split()
vocab = {word: i for i, word in enumerate(["a", "thin", "thick", *digits])}

def load(part):
    x = torch.tensor(data[part]).float().flatten(1) / 255
    y = data[part + "_label"]
    ink = x.sum(1).numpy()
    usual = np.array([np.median(ink[y == d]) for d in range(10)])
    pens = np.where(ink > usual[y], "thick", "thin")
    return x, [f"a {pen} {digits[d]}" for pen, d in zip(pens, y)]

class Pair(nn.Module):
    def __init__(self, size=32):
        super().__init__()
        self.eye = nn.Sequential(nn.Linear(784, 256), nn.ReLU(),
                                 nn.Linear(256, size))
        self.ear = nn.Sequential(nn.EmbeddingBag(len(vocab), 64), nn.ReLU(),
                                 nn.Linear(64, size))
        self.log_tau = nn.Parameter(torch.tensor(2.0))

    def see(self, pictures):
        return F.normalize(self.eye(pictures), dim=1)

    def hear(self, sentences):
        ids = [[vocab[word] for word in s.split()] for s in sentences]
        return F.normalize(self.ear(torch.tensor(ids)), dim=1)

x, captions = load("train")
hidden = ["a thick two", "a thick four", "a thin seven"]
every = sorted(set(captions))
shown = [s for s in every if s not in hidden]
where = {s: np.flatnonzero(np.array(captions) == s) for s in shown}

torch.manual_seed(0)
np.random.seed(0)
model = Pair()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
answer = torch.arange(len(shown))
for step in range(1000):
    pile = [np.random.choice(where[s]) for s in shown]
    table = model.see(x[pile]) @ model.hear(shown).T
    table = table * model.log_tau.exp()
    loss = (F.cross_entropy(table, answer)
            + F.cross_entropy(table.T, answer)) / 2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

test_x, truth = load("test")
truth = np.array(truth)
with torch.no_grad():
    eyes = model.see(test_x)
    plain = [f"a {d}" for d in digits]
    said = (eyes @ model.hear(plain).T).argmax(1)
    right = [t.endswith(digits[s]) for t, s in zip(truth, said)]
    print(f"which digit? right: {np.mean(right):.0%}\n")
    print("search            right among the first ten")
    for wish in ["a thin three", "a thick nine", *hidden]:
        close = eyes @ model.hear([wish])[0]
        found = truth[close.topk(10).indices]
        note = "  never seen together" if wish in hidden else ""
        print(f"{wish:17} {np.sum(found == wish):2}{note}")
```

```output
which digit? right: 90%

search            right among the first ten
a thin three      10
a thick nine      10
a thick two        8  never seen together
a thick four       5  never seen together
a thin seven       9  never seen together
```

::: lines
pens = np.where(ink > usual[y], "thick", "thin") | A digit with more ink than usual for its kind is called thick. That is our invented caption
nn.EmbeddingBag(len(vocab), 64) | The simplest possible ear: one arrow for each word, and their average for the sentence. CLIP uses a transformer here
table = model.see(x[pile]) @ model.hear(shown).T | All cosines between 17 pictures and 17 sentences in one line
answer = torch.arange(len(shown)) | In row 0 the right column is 0, in row 1 it is 1, and so on: the diagonal
loss = (F.cross_entropy(table, answer) | Once along the rows, once along the columns
plain = [f"a {d}" for d in digits] | A sentence without a pen. The model has never seen this form either
:::

The model finds *thick twos* although it has never seen this pair of words. It has learned “thick” from other digits and “two” from thin ones, and puts them together. That is exactly what a list of fixed classes cannot do.

## The same thing with a library

Now the real CLIP, on 200 photographs from our project [Cat or dog?](#/projects/cat-or-dog). We train nothing.

```python Search photographs with a sentence
import io
import zipfile
from urllib.request import urlopen

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"
box = zipfile.ZipFile(io.BytesIO(urlopen(URL + "pets.zip").read()))
files = [f for f in box.namelist() if f.startswith("test/")]
photos = [Image.open(io.BytesIO(box.read(f))).convert("RGB") for f in files]
name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(name)
read = CLIPProcessor.from_pretrained(name)

kinds = ["a photo of a cat", "a photo of a dog"]
wishes = ["a sleeping cat", "a very fluffy white dog",
          "a dog with a ball", "a dog without a ball"]
x = read(text=kinds + wishes, images=photos, return_tensors="pt",
         padding=True)
with torch.no_grad():
    table = model(**x).logits_per_image

dog = torch.tensor(["dog" in f for f in files])
right = (table[:, 1] > table[:, 0]) == dog
print(f"cat or dog: {right.sum()} of {len(files)} right\n")
for j, wish in enumerate(wishes, start=len(kinds)):
    best = table[:, j].topk(3).indices
    print(f"{wish:24}", *[files[i][5:12] for i in best])
```

```output
cat or dog: 199 of 200 right

a sleeping cat           cat_070 cat_014 cat_052
a very fluffy white dog  dog_053 dog_023 dog_057
a dog with a ball        dog_090 dog_074 dog_026
a dog without a ball     dog_074 dog_090 dog_026
```

::: lines
x = read(text=kinds + wishes, images=photos, return_tensors="pt", | The processor scales the pictures and cuts the sentences into tokens
table = model(**x).logits_per_image | The table of cosines, already multiplied by the sharpness
right = (table[:, 1] > table[:, 0]) == dog | The sentence that fits better decides
:::

One mistake in 200 photographs, without any training. In our project, a trained network needed 240 labelled photos for less. But look at the last two lines: *with* and *without* a ball bring the same dogs to the top. A sentence that contains “ball” points towards balls. The little word “without” hardly turns the arrow.

**How does an assistant look at a photo?** The eye cuts the picture into small squares and turns each into an arrow, as in the [vision transformer](#/learn/transformer-block). A small additional layer translates these arrows into the space of the word tokens. For the language model, a photo is then simply a few hundred or thousand extra tokens in front of your question. Sound works the same way: it is cut into short pieces, and each becomes an arrow.

## Common mistakes

::: mistake Asking for the name only
On 37 breeds of cats and dogs, we measured: with the name alone, CLIP was right in 78% of the photos. With “a photo of a …, a type of pet”, it was 86%. The captions on the internet were sentences, so sentences are what it understands best.
:::

- **Counting, left and right, “not”.** These models see *what* is in the picture much better than how many and where.
- **Believing the text in the picture.** A paper with the word “iPod” on an apple made CLIP call it an iPod. Text in pictures can also carry [hidden orders](#/learn/llm-security).
- **Using it on people without thinking.** It has learned the prejudices of internet captions as well. Never let it judge character, origin or intentions.
- **A cosine as a chance.** 0.27 may be an excellent match here. Compare sentences with each other, not with a fixed limit from another model.

## Try it yourself

```exercise
{"id":"cosine","level":1,"q":"A picture has the arrow (0.6, 0.8), a sentence has the arrow (0.8, 0.6). Both have length 1. What is their cosine?","answer":0.96,"tolerance":0.001,"slips":[{"value":1.4,"say":"Multiply number by number and then add: $0.6 \\times 0.8 + 0.8 \\times 0.6$."},{"value":0.48,"say":"That is only the first product."}],"hints":["For arrows of length 1, the cosine is the dot product."],"solution":["$0.48 + 0.48 = 0.96$"]}
```

```exercise
{"id":"pile","level":2,"q":"A pile has 256 pairs. How many wrong combinations of picture and sentence does the table contain?","answer":65280,"tolerance":0.5,"slips":[{"value":255,"say":"That is the number for one picture. There are 256 pictures."},{"value":65536,"say":"That is the whole table. Take away the 256 true pairs on the diagonal."}],"hints":["The table has $256 \\times 256$ fields."],"solution":["$65{,}536 - 256 = 65{,}280$. That is why a large pile teaches so much at once."]}
```

```exercise
{"id":"sharp","level":3,"q":"CLIP multiplies its cosines by 100. A photo has the cosine 0.27 with “a dog” and 0.24 with “a cat”. How likely is the dog, in percent? One decimal place.","answer":95.3,"tolerance":0.3,"slips":[{"value":52.9,"say":"You compared the cosines directly. First multiply by 100, then take the softmax."},{"value":50.7,"say":"You forgot the factor 100 in the exponent."}],"hints":["Only the difference counts: $100 \\times (0.27 - 0.24) = 3$.","$1 / (1 + e^{-3})$"],"solution":["$1 / (1 + 0.0498) = 0.953$, so $95.3$%. A tiny difference between two cosines is a clear decision."]}
```

**A larger challenge.** Take twenty of your own photographs and write a sentence for each. Let CLIP find the right sentence for every photo. Then change the sentences: add colours, numbers, “left of”. Which details does it use, and which does it ignore?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does a model like CLIP learn from?","options":[
  {"t":"Pictures sorted into 1,000 classes","why":"That was the older way. It ends at the 1,000 classes."},
  {"t":"Pictures together with their captions","ok":true,"why":"Which caption belongs to which picture is the whole task."},
  {"t":"Descriptions of pictures, without the pictures","why":"Then the eye would learn nothing."}]},
 {"id":"q2","q":"You want to sort photos into “tidy desk” and “untidy desk”, and you have no examples. What can you do?","options":[
  {"t":"Compare each photo with both sentences and take the closer one","ok":true,"why":"That is zero-shot classification. Then check a few dozen by hand."},
  {"t":"Nothing without at least a thousand labelled photos","why":"That was true before models learned from captions."},
  {"t":"Cluster the photos and hope that tidiness is the main difference","why":"The clusters would probably follow the colour of the walls."}]},
 {"id":"q3","q":"Why does the search for “a dog without a ball” show dogs with balls?","options":[
  {"t":"Because all dogs in the collection have a ball","why":"Most of the 100 dogs have none."},
  {"t":"Because the search is broken","why":"“A sleeping cat” finds sleeping cats at once."},
  {"t":"Because the sentence still points in the direction of “ball”","ok":true,"why":"Captions describe what is there. The model has hardly ever learned what “without” means."}]}
]
```

## Summary

- Two networks turn pictures and sentences into arrows in the same space.
- In a pile of pairs, each picture must find its own caption, and the other way round.
- Then sentences become classes and search requests, without further training.
- They are weak at counting, positions and “not”.

## Further reading

- Radford and others, [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020) (2021): the CLIP paper
- Goh and others, [Multimodal neurons in artificial neural networks](https://distill.pub/2021/multimodal-neurons/) (2021): with the apple and the iPod
- Liu and others, [Visual instruction tuning](https://arxiv.org/abs/2304.08485) (2023): how a language model gets eyes
