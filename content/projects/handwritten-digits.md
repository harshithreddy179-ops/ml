## The problem

A sorting machine for letters has to read PIN codes. A PIN code in India has six digits, and one wrong digit sends the letter to another town. You will train a small network that reads single digits, find out what that means for whole codes, and decide when the machine should ask a person.

Then comes the part that surprises everybody: you give the network photos as a phone would take them, and it fails at almost every one. The network is fine. The photos are not prepared as it knows them. You will repair that.

## What you need

[Convolution](#/learn/convolution), [convolutional networks](#/learn/convolutional-networks), [the training loop in PyTorch](#/learn/pytorch-training) and [stopping in time](#/learn/pytorch-in-practice). About three hours. Training takes about ten seconds on an ordinary laptop, without a graphics card.

You can meet such a network first in the laboratory [A network that sees](#/playground/cnn).

## The data

[digits28.npz](https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/digits28.npz), 1 MB: 6,200 real digits from the famous MNIST collection, written by employees of the American census office and by school pupils. 5,000 are for learning and 1,200 for the test.

| Name | Content |
|---|---|
| `train`, `test` | pictures with 28 × 28 pixels, 0 is background and 255 is ink |
| `train_label`, `test_label` | the digits from 0 to 9 |

The phone photos are **simulated**: the function `photo` in the starter code takes a real digit, makes it larger or smaller, puts it somewhere on grey paper with uneven light, and adds noise.

## What you will have at the end

- a network with about 20,000 numbers that reads more than 97% of new digits
- a function `prepare` that makes a phone photo look like the pictures in the training data
- a rule that decides which letters go to a person, and what that saves

## Step by step

1. **Look.** Print one picture as text, or draw a few. Which digits would you misread yourself?
2. **Baseline.** Logistic regression on the 784 pixels reads about 90%. Your network has to beat that.
3. **Build** two rounds of convolution, ReLU and pooling, then one linear layer with ten outputs. Count the numbers in it.
4. **Train** for about ten epochs. Move the pictures of each batch by up to two pixels in a random direction, so that the network sees every digit in many places.
5. **Whole codes.** Cut the test digits into 200 groups of six. How many groups are read without any mistake? Compare with (share of right digits)⁶.
6. **When to ask.** Suppose a letter that goes to the wrong town costs 40 rupees and a look by a person costs 2 rupees. Multiply the six probabilities. When is it cheaper to ask?
7. **Photos.** Make 1,200 phone photos from the test digits. Simply shrink them to 28 × 28 pixels and let the network read them. Then write `prepare` and try again.

::: check The network reads 98.8% of single digits. Roughly how many PIN codes with six digits does it read without a mistake, and why?
About $0.988^6 \approx 93\%$. All six digits must be right, so the probabilities multiply. One wrong digit in 83 becomes one wrong letter in 14.
:::

## The mathematics

If the network gives its answers the probabilities $p_1, \dots, p_6$, the whole code is right with probability

$$
p_\text{code} = p_1 \cdot p_2 \cdots p_6
$$

Trusting the machine costs on average $40 \cdot (1 - p_\text{code})$ rupees. Asking costs 2. So ask when

$$
40 \cdot (1 - p_\text{code}) > 2 \quad\Longleftrightarrow\quad p_\text{code} < 0.95
$$

::: symbols
$p_1$ | p one | the largest of the ten probabilities for the first digit
$p_\text{code}$ | p code | the chance that all six digits are right, if the mistakes do not depend on each other
$40 \cdot (1 - p_\text{code})$ | expected cost | 40 rupees times the chance that they are lost
$\Longleftrightarrow$ | is the same as | both sides say the same thing
:::

For the last step, the digits of the training data were prepared in this way: the digit fills a box of 20 × 20 pixels, and its **centre of mass** sits in the middle of the 28 × 28 picture. The centre of mass of the ink is a weighted mean of the row numbers, and the same for the columns:

$$
\bar r = \frac{\sum_{r,c} r \cdot x_{rc}}{\sum_{r,c} x_{rc}}
$$

::: symbols
$x_{rc}$ | x r c | how much ink is in row r and column c
$\bar r$ | r bar | the row in which the digit would be in balance
:::

## Starter code

```starter
import urllib.request

import numpy as np
import torch
from PIL import Image
from torch import nn

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/digits28.npz"
data = np.load(urllib.request.urlretrieve(URL)[0])

def ready(pictures):
    """Many pictures with 28 x 28 pixels, as the network wants them."""
    return torch.tensor(np.stack(pictures), dtype=torch.float32).reshape(-1, 1, 28, 28) / 255

def photo(digit, rng):
    """A simulated phone photo: dark ink on grey paper, any size, anywhere."""
    size = int(rng.integers(24, 60))
    ink = np.asarray(Image.fromarray(digit).resize((size, size), Image.BILINEAR), float) / 255
    page = rng.uniform(170, 235) + rng.uniform(-20, 20) * np.linspace(-1, 1, 80) + rng.normal(0, 4, (80, 80))
    r, c = rng.integers(0, 81 - size, 2)
    page[r:r + size, c:c + size] -= ink * rng.uniform(90, 150)
    return page.clip(0, 255).astype(np.uint8)

def build():
    """A small convolutional network: pictures in, ten scores out."""
    # your code
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))

def train(model, x, y, epochs=12):
    # your code: AdamW, batches of 50, each batch moved by up to two pixels
    pass

def chances(model, x):
    """The ten probabilities for each picture. The network is not learning here."""
    # your code
    return torch.full((len(x), 10), 0.1)

def ask(p_code):
    """True for every letter that should go to a person."""
    # your code
    return torch.zeros(len(p_code), dtype=torch.bool)

def prepare(photo):
    """A phone photo becomes a picture with 28 x 28 pixels, as in the training data."""
    # your code
    return np.asarray(Image.fromarray(photo).resize((28, 28)))
```

```tests
torch.manual_seed(0)
x, X = ready(data["train"]), ready(data["test"])
y, Y = torch.tensor(data["train_label"]).long(), torch.tensor(data["test_label"]).long()
model = build()
size = sum(w.numel() for w in model.parameters())
assert any(isinstance(m, nn.Conv2d) for m in model.modules()), "use convolution"
assert size < 60000, f"{size:,} numbers are more than this job needs"
train(model, x, y)
p = chances(model, X)
assert torch.equal(p, chances(model, X)), "two calls give different answers: is the dropout still on?"
assert torch.allclose(p.sum(dim=1), torch.ones(len(X)), atol=1e-4), "chances should add up to 1"
right = p.argmax(dim=1) == Y
assert right.float().mean() > 0.97, f"only {right.float().mean():.1%} of the digits are right"
code = right.view(-1, 6).all(dim=1)
person = ask(p.max(dim=1).values.view(-1, 6).prod(dim=1))
cost = lambda person: (2.0 * person + 40.0 * (~person & ~code)).mean().item()
always, never = cost(torch.ones_like(code)), cost(torch.zeros_like(code))
assert cost(person) < min(always, never), "your rule should be cheaper than always asking and than never asking"
rng = np.random.default_rng(0)
photos = [photo(d, rng) for d in data["test"]]
small = [prepare(q) for q in photos]
assert small[0].shape == (28, 28) and small[0].dtype == np.uint8, "prepare gives 28 x 28 whole numbers"
read = (chances(model, ready(small)).argmax(dim=1) == Y).float().mean().item()
assert read > 0.94, f"only {read:.1%} of the prepared photos are read correctly"
print(f"All tests passed. {size:,} numbers, digits {right.float().mean():.1%}, codes {code.float().mean():.1%}")
print(f"rupees per letter: always ask {always:.2f}, never ask {never:.2f}, your rule {cost(person):.2f}")
print(f"photos read correctly: {read:.1%}")
```

## Hints

::: hint How large is the picture before the last layer?
Each `MaxPool2d(2)` halves rows and columns: 28, then 14, then 7. With 32 filters in the second round, `nn.Flatten()` gives 32 · 7 · 7 = 1,568 numbers.
:::
::: hint How do I move a whole batch?
`x.roll((down, right), dims=(2, 3))` moves the pictures and brings back on one side what falls out on the other. The edges are black anyway. Draw the two numbers with `torch.randint(-2, 3, (2,)).tolist()`.
:::
::: hint How do I start with prepare?
In the training data the ink is bright and the paper is 0. In a photo it is the other way round. The median of all pixels is the paper, because most of a photo is paper: `ink = np.median(photo) - photo.astype(float)`. Everything below a third of the largest value is noise. Set it to 0.
:::
::: hint How do I cut and place the digit?
`np.flatnonzero(ink.sum(axis=1))` lists all rows with ink. Cut from the first to the last, the same for the columns. Shrink or enlarge the cut so that its longer side has 20 pixels. Then compute the centre of mass and place it at 13.5, which is the middle of 0 to 27.
:::
::: solution One solution, once you have tried
```python One solution
import urllib.request

import numpy as np
import torch
from PIL import Image
from torch import nn

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/digits28.npz"
data = np.load(urllib.request.urlretrieve(URL)[0])

def ready(pictures):
    return torch.tensor(np.stack(pictures), dtype=torch.float32).reshape(-1, 1, 28, 28) / 255

def photo(digit, rng):
    size = int(rng.integers(24, 60))
    ink = np.asarray(Image.fromarray(digit).resize((size, size), Image.BILINEAR), float) / 255
    page = rng.uniform(170, 235) + rng.uniform(-20, 20) * np.linspace(-1, 1, 80) + rng.normal(0, 4, (80, 80))
    r, c = rng.integers(0, 81 - size, 2)
    page[r:r + size, c:c + size] -= ink * rng.uniform(90, 150)
    return page.clip(0, 255).astype(np.uint8)

def build():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 7 * 7, 10))

def train(model, x, y, epochs=12):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    steps = epochs * len(torch.arange(len(x)).split(50))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.006, total_steps=steps)
    model.train()
    for epoch in range(epochs):
        for rows in torch.randperm(len(x)).split(50):
            move = torch.randint(-2, 3, (2,)).tolist()
            loss = nn.functional.cross_entropy(model(x[rows].roll(move, dims=(2, 3))), y[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()

def chances(model, x):
    model.eval()
    with torch.no_grad():
        return model(x).softmax(dim=1)

def ask(p_code):
    return 40 * (1 - p_code) > 2

def prepare(photo):
    ink = np.median(photo) - photo.astype(float)
    ink[ink < 0.35 * ink.max()] = 0
    rows, cols = np.flatnonzero(ink.sum(axis=1)), np.flatnonzero(ink.sum(axis=0))
    ink = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] * 255 / ink.max()
    h, w = [max(1, round(n * 20 / max(ink.shape))) for n in ink.shape]
    ink = np.asarray(Image.fromarray(ink.astype(np.uint8)).resize((w, h), Image.BILINEAR), float)
    row = ink.sum(axis=1) @ np.arange(h) / ink.sum()
    col = ink.sum(axis=0) @ np.arange(w) / ink.sum()
    r, c = np.clip(round(13.5 - row), 0, 28 - h), np.clip(round(13.5 - col), 0, 28 - w)
    out = np.zeros((28, 28), dtype=np.uint8)
    out[r:r + h, c:c + w] = ink
    return out

torch.manual_seed(0)
x, X = ready(data["train"]), ready(data["test"])
y, Y = torch.tensor(data["train_label"]).long(), torch.tensor(data["test_label"]).long()
model = build()
train(model, x, y)
p = chances(model, X)
right = p.argmax(dim=1) == Y
code = right.view(-1, 6).all(dim=1)
person = ask(p.max(dim=1).values.view(-1, 6).prod(dim=1))
print(f"digits read correctly      {right.float().mean():6.1%}")
print(f"whole codes correct        {code.float().mean():6.1%}")
print("\nrupees per letter")
for name, who in [("always ask a person", torch.ones_like(code)),
                  ("never ask", torch.zeros_like(code)), ("ask when in doubt", person)]:
    print(f"{name:26} {(2.0 * who + 40.0 * (~who & ~code)).mean():6.2f}")
print(f"letters shown to a person  {person.float().mean():6.0%}")

rng = np.random.default_rng(0)
photos = [photo(d, rng) for d in data["test"]]
shrink = lambda q: np.asarray(Image.fromarray(q).resize((28, 28), Image.BILINEAR))
print("\nphotos read correctly")
for name, change in [("only made smaller", shrink),
                     ("light and dark swapped", lambda q: 255 - shrink(q)), ("prepared", prepare)]:
    got = chances(model, ready([change(q) for q in photos])).argmax(dim=1) == Y
    print(f"{name:26} {got.float().mean():6.1%}")
```

```output
digits read correctly       98.8%
whole codes correct         92.5%

rupees per letter
always ask a person          2.00
never ask                    3.00
ask when in doubt            0.84
letters shown to a person     42%

photos read correctly
only made smaller           10.5%
light and dark swapped      21.5%
prepared                    97.7%
```
:::

## Common mistakes

- **Blaming the network.** When a model that was excellent in the test fails in real life, look at its input first. Draw what the network really gets, after all preparation.
- **Forgetting `model.eval()`.** Then dropout stays on, and the same photo gets a different answer each time.
- **Stopping at 98.8%.** The number that matters to the customer is the share of letters that arrive.
- **Believing every probability.** The rule works only if “95% sure” is right in about 95% of cases. Check this with groups, as in [precision and recall](#/learn/precision-and-recall).

## Take it further

- Write ten digits yourself on paper, photograph them, and test your `prepare` on real photos. What goes wrong that the simulation did not have?
- Photograph a whole PIN code. Find the gaps between the digits, by adding up the ink in each column, and cut it into six pictures.
- A letter that was read wrongly costs 400 rupees instead of 40. How does the rule change, and how many letters does a person see now?
- Which pairs of digits are confused most often? Make a table with ten rows and ten columns.
