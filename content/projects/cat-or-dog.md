## The problem

A cat goes in and out through a small door in the garden wall. The dog from next door has found out too. A camera now looks at the door, and your program decides: **open for the cat, stay shut for the dog, and stay shut when nobody is there.**

You have only 240 photos to learn from, far too few to teach a network from zero how to see. So you borrow one that has already looked at more than a million photos, and teach it two new words. Then you will find out that two words are not enough.

## What you need

[Convolutional networks](#/learn/convolutional-networks), [transfer learning](#/learn/transfer-learning) and [precision and recall](#/learn/precision-and-recall). About three hours, with a short download of 45 MB for the borrowed network. No graphics card.

Try the laboratory [Borrowed eyes](#/playground/borrowed) first.

## The data

| File | Content |
|---|---|
| [pets.zip](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/pets.zip) | photos of cats and dogs: 240 in `train`, 200 in `test`, half of them cats |
| [nobody.zip](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/nobody.zip) | photos without any animal, such as grass, floors, a kitchen: 30 in `train`, 30 in `test` |

All photos are real, 128 × 128 pixels, and come from the Oxford-IIIT Pet Dataset. The photos without animals are pieces of their backgrounds.

## What you will have at the end

A door that recognises all 30 empty photos of the test. It lets in about 90 of 100 cats and about 6 of 100 dogs, and you decide where between comfort and safety it stands. You also learn to say how far such a number can be trusted.

## Step by step

1. **Baseline.** Describe each photo by its average colour, three numbers, and train a logistic regression. It gets little more than half right. Good: the colours give nothing away.
2. **Borrow.** Load ResNet-18 with its trained weights, cut off the last layer, and send each photo through it once. Each photo is now a list of 512 numbers.
3. **Teach.** Train a logistic regression on these numbers, only with the training photos. Test once.
4. **How sure is that?** Your score comes from 200 photos. Compute the interval in which the true share probably lies.
5. **The trap.** Show your model the photos in which nobody is there. What does it say? How many of the 30 test photos would open the door?
6. **A third word.** Add the 30 training photos without animals as a third class `nobody`, and train again.
7. **Choose the limit.** The door opens only if the chance for *cat* is above a limit. Choose it with [cross-validation](#/learn/cross-validation) on the training photos: the smallest limit at which at most 1 of the 120 training dogs gets in. Only then look at the test.

::: check A model that knows the words “cat” and “dog” sees an empty lawn. What will it answer?
One of the two, because it has no other words. Its probabilities always add up to 1, also when the question makes no sense. A model can say “neither” only if you taught it that word, with examples.
:::

## The mathematics

If $k$ of $n$ photos are right, the share is $\hat p = k/n$. With other photos it would come out a little different. The **Wilson interval** says between which limits the true share lies, in about 95 of 100 such cases:

$$
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \qquad z = 1.96
$$

::: symbols
$\hat p$ | p hat | the share that you measured, for example 188 of 200 = 0.94
$n$ | n | how many photos were tested
$z$ | z | 1.96, which stands for 95% certainty
$\pm$ | plus or minus | once with plus for the upper end, once with minus for the lower end
:::

For 188 of 200, the interval goes from 0.90 to 0.97. So a second program with 93% is not proven to be worse than yours with 94%.

## Starter code

```starter
import io
import zipfile
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from torchvision.models import ResNet18_Weights, resnet18

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"

def load(file, part):
    """The photos of one part, and for each what it shows: cat, dog or nobody."""
    archive = zipfile.ZipFile(io.BytesIO(urlopen(URL + file).read()))
    names = [n for n in archive.namelist() if n.startswith(part)]
    photos = [Image.open(archive.open(n)).convert("RGB") for n in names]
    return photos, np.array([n.split("/")[1].split("_")[0] for n in names])

weights = ResNet18_Weights.DEFAULT
prepare = weights.transforms(crop_size=128, resize_size=128)
eyes = resnet18(weights=weights)
# your code: cut off the last layer, and switch to evaluation mode

def look(photos):
    """512 numbers for each photo, as a NumPy table."""
    # your code
    return np.zeros((len(photos), 512))

def interval(right, count, z=1.96):
    """Lower and upper end of the Wilson interval."""
    # your code
    return 0.0, 1.0

def teach(numbers, labels):
    """A trained logistic regression."""
    # your code

def choose_limit(numbers, labels):
    """The smallest limit at which at most one training dog gets in, by cross-validation."""
    # your code
    return 0.5

def door(model, numbers, limit):
    """True for each photo at which the door opens."""
    # your code
    return np.ones(len(numbers), dtype=bool)
```

```tests
A, a = load("pets.zip", "train")
B, b = load("pets.zip", "test")
E, e = load("nobody.zip", "train")
F, f = load("nobody.zip", "test")
low, high = interval(188, 200)
assert abs(low - 0.898) < 0.002 and abs(high - 0.965) < 0.002, "check the Wilson interval"
NA, NB, NE, NF = [look(photos) for photos in (A, B, E, F)]
assert NA.shape == (240, 512), "each photo should become 512 numbers"
assert np.allclose(look(B[:5]), NB[:5], atol=1e-3), "the same photo gives other numbers: use eyes.eval()"
two = teach(NA, a)
score = (two.predict(NB) == b).mean()
assert score > 0.9, f"only {score:.1%} of the test photos are right"
X, y = np.vstack([NA, NE]), np.concatenate([a, e])
three, limit = teach(X, y), choose_limit(X, y)
assert list(three.classes_) == ["cat", "dog", "nobody"]
cats, dogs = [door(three, NB[b == who], limit).sum() for who in ("cat", "dog")]
empty = door(three, NF, limit).sum()
assert empty <= 1, f"the door opens {empty} times for nobody"
assert dogs <= 7, f"{dogs} of 100 dogs get in"
assert cats >= 85, f"only {cats} of 100 cats get in"
print(f"All tests passed. Cat or dog: {score:.1%} of 200 photos")
print(f"With the limit {limit:.2f} the door opens for {cats} of 100 cats, {dogs} of 100 dogs and {empty} of 30 empty photos")
```

## Hints

::: hint How do I cut off the last layer?
`eyes.fc = torch.nn.Identity()` replaces it with a layer that passes everything through. Then `eyes.eval()`.
:::
::: hint How does a photo get into the network?
`prepare(photo)` gives a tensor with the right size and colours. Join many with `torch.stack`. Compute without gradients: `with torch.no_grad():`. At the end `.numpy()`.
:::
::: hint How do I get honest chances for the training photos?
`cross_val_predict(model, X, y, cv=5, method="predict_proba")` gives each photo the chances from a model that did not learn from it. The first column belongs to *cat*, because the classes are sorted by the alphabet.
:::
::: hint How do I find the limit?
Sort the *cat* chances of the 120 dogs. If the limit is the second largest of them, exactly one dog lies above it.
:::
::: solution One solution, once you have tried
```python One solution
import io
import zipfile
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from torchvision.models import ResNet18_Weights, resnet18

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"

def load(file, part):
    archive = zipfile.ZipFile(io.BytesIO(urlopen(URL + file).read()))
    names = [n for n in archive.namelist() if n.startswith(part)]
    photos = [Image.open(archive.open(n)).convert("RGB") for n in names]
    return photos, np.array([n.split("/")[1].split("_")[0] for n in names])

weights = ResNet18_Weights.DEFAULT
prepare = weights.transforms(crop_size=128, resize_size=128)
eyes = resnet18(weights=weights)
eyes.fc = torch.nn.Identity()
eyes.eval()

def look(photos):
    with torch.no_grad():
        return eyes(torch.stack([prepare(photo) for photo in photos])).numpy()

def interval(right, count, z=1.96):
    p = right / count
    middle = p + z ** 2 / (2 * count)
    half = z * np.sqrt(p * (1 - p) / count + z ** 2 / (4 * count ** 2))
    return (middle - half) / (1 + z ** 2 / count), (middle + half) / (1 + z ** 2 / count)

def teach(numbers, labels):
    return LogisticRegression(max_iter=3000).fit(numbers, labels)

def choose_limit(numbers, labels):
    chances = cross_val_predict(LogisticRegression(max_iter=3000), numbers, labels, cv=5, method="predict_proba")
    return np.sort(chances[labels == "dog", 0])[-2]

def door(model, numbers, limit):
    return model.predict_proba(numbers)[:, 0] > limit

(A, a), (B, b) = load("pets.zip", "train"), load("pets.zip", "test")
(E, e), (F, f) = load("nobody.zip", "train"), load("nobody.zip", "test")

colour = lambda photos: np.array([np.asarray(p).mean(axis=(0, 1)) / 255 for p in photos])
print(f"average colour:    {(teach(colour(A), a).predict(colour(B)) == b).mean():.1%}")
NA, NB, NE, NF = [look(photos) for photos in (A, B, E, F)]
two = teach(NA, a)
right = (two.predict(NB) == b).sum()
low, high = interval(right, len(b))
print(f"borrowed network:  {right / len(b):.1%}, between {low:.1%} and {high:.1%}")
print(f"empty photos that a model with two words calls a cat: {(two.predict(NF) == 'cat').sum()} of 30")

X, y = np.vstack([NA, NE]), np.concatenate([a, e])
three, best = teach(X, y), choose_limit(X, y)
print("\n             the door opens for")
print("limit   cats of 100   dogs of 100   nobody of 30")
for limit in sorted([0.5, 0.8, best, 0.95]):
    opens = [door(three, n, limit).sum() for n in (NB[b == "cat"], NB[b == "dog"], NF)]
    print(f"{limit:5.2f} {opens[0]:12} {opens[1]:13} {opens[2]:14}" + ("   <- chosen" if limit == best else ""))
```

```output
average colour:    56.5%
borrowed network:  93.0%, between 88.6% and 95.8%
empty photos that a model with two words calls a cat: 8 of 30

             the door opens for
limit   cats of 100   dogs of 100   nobody of 30
 0.50           94             8              0
 0.80           93             6              0
 0.85           91             6              0   <- chosen
 0.95           88             2              0
```
:::

## Common mistakes

- **Testing with photos that the camera would never take.** All pet photos show a pet. The real camera mostly sees grass. Test with what will really happen.
- **Choosing the limit with the test photos.** Then the test no longer says anything about new photos.
- **Trusting “1 of 120 dogs”.** The interval for 1 of 120 goes up to almost 5%. In the test, more dogs get in than the cross-validation promised.
- **Forgetting where the borrowed knowledge comes from.** ResNet-18 learned from ImageNet, which contains 118 breeds of dogs and five kinds of cats. For parts of a machine you will need more photos of your own.

## Take it further

- The camera takes five photos of each visitor. Let the door open only if the average chance is high enough. How would you test this honestly?
- Look at the wrong photos. Two dogs that get in are a fluffy small one and one that is far away. What could the camera do about the second problem?
- Unfreeze the whole network and train it gently for three rounds, as in [transfer learning](#/learn/transfer-learning). Is the gain larger than your interval?
- Photograph a hedgehog, a football or your own hand. Which of the three words does the model use, and how sure is it?
