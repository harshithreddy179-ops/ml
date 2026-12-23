## What are we learning?

How to build a good picture classifier from a few dozen photos, by borrowing a network that has already learned to see.

After this lesson you can:

- explain what the early layers of a trained network are good for,
- replace the last layer of a network and train only that,
- adjust the whole network gently, called [[fine-tuning]],
- judge when borrowing helps and when it does not.

## Why does it matter?

Large networks learn from a million labelled photos on expensive machines. You have 200 photos and a laptop. Without [[transfer-learning|transfer learning]] the story would end here. With it, a small clinic, a farmer or a student can build something that works. In practice, almost nobody trains a picture network from zero any more. The same idea stands behind every use of a [language model](#/learn/bert-and-gpt).

## The idea in plain words

A [convolutional network](#/learn/convolutional-networks) that sorts photos into 1,000 kinds of things has learned, on its way, to see: edges in the first layers, fur and wheels and eyes in the later ones. Only its very last layer is about those 1,000 kinds. So:

1. **Cut off the last layer.** What remains turns any photo into a list of numbers, for example 512 of them, that describe what is on it.
2. **Put on a new last layer** for *your* question, such as cat or dog.
3. **Train only this new layer.** The rest is frozen. That is a small logistic regression, and it takes seconds.
4. **If you have enough photos, unfreeze** everything and train a little more, in very small steps.

::: analogy A new job for an experienced photographer
Someone who has photographed people for twenty years starts at a bird magazine. Nobody has to teach them focus, light and composition again. They only have to learn the names of the birds. A beginner would have to learn everything at once.
:::

## See it happen

Six breeds that the borrowed network has never been told about. Choose a photo and compare: which other photos are close to it by raw pixels, and which by the 512 numbers of the network?

@lab borrowed

1. Choose the breed **Havanese** and then its last photo, the dog on the lawn. What do its neighbours by pixels have in common?
2. Look for a photo where the borrowed network makes a mistake. Can you see why?
3. Open **How many photos?** and compare the three ways at 10 photos and at 960.

## The mathematics

The borrowed part is a fixed function that turns a photo into [[feature|features]]. On top sits one [neuron](#/learn/one-neuron):

$$
\hat p = \sigma\big(w^\top \varphi(x) + b\big)
$$

::: symbols
$x$ | x | the photo
$\varphi(x)$ | phi of x | the 512 numbers that the frozen network makes of it
$w,\; b$ | w and b | the new weights and the bias. Only these 513 numbers are learned
$\sigma$ | sigma | the sigmoid: turns the sum into a chance between 0 and 1
:::

When you unfreeze the rest, use **two learning rates**, or one very small one:

$$
\eta_{\text{body}} \approx \tfrac{1}{10}\,\eta_{\text{new layer}}\quad\text{or less}
$$

::: symbols
$\eta_{\text{body}}$ | eta of the body | the learning rate for the borrowed layers. Large steps would erase what they know
$\eta_{\text{new layer}}$ | eta of the new layer | the learning rate for the layer that starts from zero
:::

**Use the same glasses.** The network learned on photos whose colours were standardized in a certain way. Your photos must be treated in exactly the same way:

$$
x' = \frac{x - \mu}{s}
$$

::: symbols
$x$ | x | the brightness of a pixel in one colour, between 0 and 1
$\mu$ | mu | the average of this colour over ImageNet: 0.485 for red, 0.456 for green, 0.406 for blue
$s$ | s | its spread: 0.229, 0.224 and 0.225
:::

::: check You freeze the body and train only the last layer for 50 epochs. The body calculates the same 512 numbers for each photo 50 times. What would you do?
Calculate them once and store them. Then every epoch is a tiny calculation on a table with 512 columns. That is what the first program below does. It works as long as you do not vary the photos during training.
:::

## A worked example

ResNet-18 has 11.7 million weights. Its last layer connects 512 numbers with 1,000 classes: $(512+1)\cdot1000 = 513\,000$ weights.

You replace it by a layer for two classes: $(512+1)\cdot2 = 1026$ weights.

With 240 photos you now learn 1,026 numbers instead of 11 million. That is why it works: few photos, but also few questions left open.

## Build it from scratch

240 photos to learn from, 200 to test. We send every photo through ResNet-18 once and then train a logistic regression by hand on the 512 numbers. (The program loads the network from the internet the first time, 45 MB.)

```python Borrowed eyes, own judgement
import io
import zipfile
from urllib.request import urlopen

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/pets.zip"
archive = zipfile.ZipFile(io.BytesIO(urlopen(URL).read()))
weights = ResNet18_Weights.DEFAULT
prepare = weights.transforms(crop_size=128, resize_size=128)

eyes = resnet18(weights=weights)
eyes.fc = torch.nn.Identity()
eyes.eval()

def look(part):
    names = [n for n in archive.namelist() if n.startswith(part)]
    pictures = torch.stack([prepare(Image.open(archive.open(n))) for n in names])
    with torch.no_grad():
        return eyes(pictures), torch.tensor(["cat" in n for n in names]).float()

A, a = look("train")
B, b = look("test")
print("every photo is now", A.shape[1], "numbers")

for count in [10, 40, 240]:
    rows = torch.arange(count) * (len(A) // count)
    x, y = A[rows], a[rows]
    w, bias = torch.zeros(512), torch.tensor(0.0)
    for step in range(500):
        error = torch.sigmoid(x @ w + bias) - y
        w = w - 0.02 * (x.T @ error / count + 0.01 * w)
        bias = bias - 0.02 * error.mean()
    right = ((B @ w + bias > 0) == (b == 1)).float().mean()
    print(f"{count:3} photos to learn from: {right:.1%} of {len(b)} new ones correct")
```

```output
every photo is now 512 numbers
 10 photos to learn from: 87.5% of 200 new ones correct
 40 photos to learn from: 93.0% of 200 new ones correct
240 photos to learn from: 94.0% of 200 new ones correct
```

::: lines
archive = … weights = … prepare = | Load the photos, choose the trained weights, and get the “glasses” that belong to them
eyes.fc = torch.nn.Identity() | Cut off the last layer: `Identity` passes everything through unchanged
eyes.eval() | Evaluation mode, because this network is not learning
def look(part) … return eyes(pictures) | Photos in, 512 numbers for each photo out. The label is 1 for a cat
rows = torch.arange(count) * | Take evenly spaced photos, so that half of them are cats
w = w - 0.02 * | Logistic regression by hand: error times input, and a small pull towards zero against overfitting
:::

Five cats and five dogs are enough to sort most of the 200 new photos correctly.

## The same thing with a library

Now the usual recipe in PyTorch, next to a network that starts from zero.

```python New last layer, then everything
import io
import zipfile
from urllib.request import urlopen

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/pets.zip"
archive = zipfile.ZipFile(io.BytesIO(urlopen(URL).read()))
weights = ResNet18_Weights.DEFAULT
prepare = weights.transforms(crop_size=128, resize_size=128)

def load(part):
    names = [n for n in archive.namelist() if n.startswith(part)]
    pictures = torch.stack([prepare(Image.open(archive.open(n))) for n in names])
    return pictures, torch.tensor(["cat" in n for n in names]).long()

def train(model, trained, rate, epochs):
    optimizer = torch.optim.AdamW(trained, lr=rate)
    for epoch in range(epochs):
        for rows in torch.randperm(len(A)).split(20):
            pictures = A[rows].flip(3) if torch.rand(1) < 0.5 else A[rows]
            loss = nn.functional.cross_entropy(model(pictures), a[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

def report(name, model):
    model.eval()
    with torch.no_grad():
        right = (model(B).argmax(dim=1) == b).float().mean()
    count = sum(w.numel() for w in model.parameters() if w.requires_grad)
    print(f"{name:17} {count:10,} {right:7.1%}")

A, a = load("train")
B, b = load("test")
torch.manual_seed(0)
print("                    trained   test")
zero = resnet18(num_classes=2)
train(zero, zero.parameters(), rate=0.001, epochs=5)
report("from zero", zero)

model = resnet18(weights=weights)
model.requires_grad_(False)
model.fc = nn.Linear(512, 2)
model.eval()
train(model, model.fc.parameters(), rate=0.01, epochs=5)
report("new last layer", model)

model.requires_grad_(True)
train(model, model.parameters(), rate=0.0001, epochs=3)
report("then all, gently", model)
```

```output
                    trained   test
from zero         11,177,538   60.5%
new last layer         1,026   93.5%
then all, gently  11,177,538   95.0%
```

::: lines
pictures = A[rows].flip(3) | [[data-augmentation|Data augmentation]] in its simplest form: mirror half of the batches. A mirrored cat is a cat
zero = resnet18(num_classes=2) | The same architecture with random weights
model.requires_grad_(False) … model.fc = | Freeze everything, then put on a new last layer. New layers are not frozen
model.eval() | Keep the averages inside the batch normalization layers as they are. With so few photos, new averages would be worse
train(model, model.fc.parameters() | Stage one: only 1,026 numbers, with large steps
model.requires_grad_(True) … rate=0.0001 | Stage two: everything, with steps a hundred times smaller
:::

The same network, the same photos, the same number of epochs. From zero it is a little better than a coin. With borrowed eyes it is right 19 times out of 20.

## When does borrowing help?

| Your situation | What to do |
|---|---|
| Few photos, similar to everyday photos | Freeze the body, train the last layer |
| Many photos, similar | Train the last layer, then fine-tune everything |
| Few photos, very different, such as X-rays or satellite images | Freeze, but expect less. Look for a network trained on such images |
| Many photos, very different | Fine-tune everything. It is still a better start than random numbers |

An honest remark on our example: ImageNet contains more than a hundred breeds of dogs and a few of cats. This network had seen many animals. For your screws and circuit boards, the gain will be smaller, though usually still large.

## Common mistakes

::: mistake Fine-tuning with the normal learning rate
In the first steps the new last layer is random, and sends random blame back into the body. Large steps then destroy in a minute what took weeks to learn. Train the last layer first, and then use small steps.
:::

- **Other glasses.** Pixels from 0 to 255, or another standardization, and the results are quietly bad. Use the `transforms` that come with the weights.
- **Freezing the weights but leaving the model in `train()` mode.** Batch normalization layers keep changing their averages even when all weights are frozen.
- **Test photos that are nearly the same as training photos.** Ten pictures of the same dog, split between both, and the test tells you nothing.
- **Forgetting the licence.** Weights and photos come with terms of use. Read them before you build a product.

## Try it yourself

```exercise
{"id":"head","level":1,"q":"A borrowed network gives 512 numbers for each photo. You add a new last layer for 5 kinds of flowers, with biases. How many numbers does this layer learn?","answer":2565,"tolerance":0.5,"slips":[{"value":2560,"say":"Do not forget one bias for each of the 5 classes."},{"value":517,"say":"Each of the 5 neurons has its own 512 weights."}],"hints":["$(512 + 1)\\cdot5$"],"solution":["$(512+1)\\cdot5 = 513\\cdot5 = 2565$."]}
```

```exercise
{"id":"glasses","level":2,"q":"A pixel has the red value 200, out of 255. First bring it to the range from 0 to 1, then standardize it with the average 0.485 and the spread 0.229. What comes out? Give two decimals.","answer":1.31,"tolerance":0.011,"slips":[{"value":0.78,"say":"That is the value between 0 and 1. Now subtract the average and divide by the spread."},{"value":0.3,"say":"Divide by the spread as well."}],"hints":["$200/255 = 0.784$","$(0.784 - 0.485)/0.229$"],"solution":["$200/255 = 0.784$, and $(0.784-0.485)/0.229 = 0.299/0.229 = 1.31$. This pixel is clearly redder than average."]}
```

```exercise
{"id":"once","level":3,"q":"Sending one photo through the frozen body takes 10 milliseconds. You have 240 photos and train the last layer for 50 epochs. How many seconds do you save if you calculate the 512 numbers only once and store them? (The last layer itself costs almost nothing.)","answer":117.6,"tolerance":0.5,"slips":[{"value":120,"say":"You still have to calculate them once: subtract those 2.4 seconds."},{"value":2.4,"say":"That is what you still need. The question is what you save."}],"hints":["Without storing: $240\\cdot50\\cdot0.01$ seconds.","With storing: $240\\cdot0.01$ seconds."],"solution":["Without storing: $240\\cdot50\\cdot0.01 = 120$ s. With storing: $240\\cdot0.01 = 2.4$ s.","You save $120 - 2.4 = 117.6$ seconds, and more with every further experiment."]}
```

**A larger challenge.** Take 20 photos each of two things in your home, such as two kinds of mugs. Use the first program with your own pictures. Take ten more of each on another day, in another light, as a test. What does the network really look at? Try the same mug on another table.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why is the *last* layer replaced and not the first?","options":[
  {"t":"The last layer has the most weights","why":"In many networks other layers are larger. Size is not the reason."},
  {"t":"The first layers see edges and textures that every task needs, the last one names the old classes","ok":true,"why":"The further back a layer is, the more it belongs to the old question."},
  {"t":"The first layer cannot be changed in PyTorch","why":"It can. It would just be a waste."}]},
 {"id":"q2","q":"You have 60 photos of rare mushrooms. What is a sensible first try?","options":[
  {"t":"Freeze a borrowed network and train a new last layer","ok":true,"why":"60 photos are enough for a few thousand weights, but not for millions."},
  {"t":"Train a large network from zero, with more epochs","why":"It would learn the 60 photos by heart."},
  {"t":"Unfreeze everything at once with a learning rate of 0.01","why":"This destroys what the network knows before the new layer has learned anything."}]},
 {"id":"q3","q":"A network trained on ImageNet does badly on your X-rays, even with a new last layer. What is the most likely reason?","options":[
  {"t":"X-rays have only one channel, so it cannot work at all","why":"Copy the channel three times and it runs. The question is what the features are worth."},
  {"t":"The learning rate was too small","why":"Possible, but it would not explain a lasting gap."},
  {"t":"Its later layers describe fur, wheels and faces, not the grey patterns of an X-ray","ok":true,"why":"The further your pictures are from everyday photos, the less the late layers help. Fine-tune, or look for a network trained on medical images."}]}
]
```

## Summary

- A trained network turns a photo into a useful list of numbers.
- New last layer first, with the rest frozen. Then, perhaps, everything in small steps.
- Use exactly the same preparation as in the original training.
- The more your pictures resemble the old ones, the more you gain.

## Further reading

- [PyTorch: Transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- Yosinski and others, [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792) (2014)
- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), the source of the photos, CC BY-SA 4.0.
