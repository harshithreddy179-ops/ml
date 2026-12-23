## What are we learning?

How to stack sliding windows into a network that recognises things, and how thirty years of ideas turned a reader of postcodes into the eyes of modern software.

After this lesson you can:

- describe what happens to a picture on its way through a [[cnn|convolutional network]],
- calculate a pooling step and count the weights of a small network,
- say how much of the picture one neuron can see,
- name the ideas behind the best-known architectures.

## Why does it matter?

A [plain network](#/learn/layers-and-activations) can learn to read digits, too. But move the digit two pixels, and it is lost, because it has learned *where* the ink has to be. A convolutional network, or CNN, has learned *what the strokes look like*. That is why CNNs find tumours in scans, faces in phone cameras and weeds in fields.

## The idea in plain words

One [convolution](#/learn/convolution) finds simple things such as edges. What if you slide a second set of windows over the *results* of the first? Then a window sees “an upright edge here and a level edge there”: a corner. The third layer sees corners and curves next to each other: an eye, a wheel. **Every layer describes the picture in larger and more meaningful pieces.**

Between the convolutions there is a second kind of layer, **[[pooling]]**. It cuts the map into small tiles, usually 2 × 2, and keeps only the largest number of each. Two things happen:

- The map becomes half as wide and half as high, so the next layers have less work and see a larger area.
- If the digit moves by one pixel, the largest number of a tile often stays the same. The network forgives small shifts.

At the end, every map is reduced to a single number, “did this pattern occur anywhere?”. A plain layer turns these numbers into the answer.

::: analogy From strokes to a story
Someone describes a drawing to you on the phone. First only strokes: “a line here, an arc there”. Then parts: “a wheel, another wheel, a bar between them”. Then the thing: “a bicycle”. Nobody has to know in which corner of the paper it was drawn.
:::

## See it happen

Two networks learned the same 60,000 handwritten digits. One has filters, the other is plain. Move the digit and see who gets lost first.

@lab cnn

1. Press the maps of the first layer one by one. Find a filter for upright strokes and one for level strokes.
2. Press a map of the second layer. The frame shows how much of the picture one of its pixels sees.
3. Move the digit step by step until both networks fail. What does the curve below tell you?

## The mathematics

**Max pooling** with tiles of 2 × 2:

$$
Y_{ij} = \max\big(X_{2i,\,2j},\; X_{2i,\,2j+1},\; X_{2i+1,\,2j},\; X_{2i+1,\,2j+1}\big)
$$

::: symbols
$X_{2i,\,2j}$ | X at row 2i, column 2j | the top left number of the tile. The other three are its neighbours
$Y_{ij}$ | Y i j | the largest of the four
:::

It has no weights. There is nothing to learn.

**How much does one neuron see?** The area of the original picture that can influence it is its **[[receptive-field|receptive field]]**. It grows with every layer:

$$
r_{\text{new}} = r_{\text{old}} + (k-1)\cdot j
$$

::: symbols
$r$ | r | the width of the area that one neuron sees, in pixels of the original picture. At the start $r = 1$
$k$ | k | the size of the window, or of the pooling tile
$j$ | j | how many pixels of the original lie between two neighbouring neurons. It starts at 1 and doubles after every stride of 2
:::

A 3 × 3 convolution: $r = 1 + 2 = 3$. Then pooling: $r = 3 + 1 = 4$, and now $j = 2$. Another 3 × 3 convolution: $r = 4 + 2\cdot2 = 8$. After pooling, every window reaches twice as far.

::: check Why not simply use one huge window of 8 × 8 at the start?
Two reasons. A window of 8 × 8 has 64 weights, two layers of 3 × 3 have 18. And between the two layers there is an activation function, so together they can find patterns that one weighted sum cannot. Small windows, stacked, are cheaper *and* cleverer.
:::

## A worked example

The network in the program below gets pictures of 8 × 8 pixels with one channel.

| Layer | Shape of the result | Weights |
|---|---|---|
| 16 filters, 3 × 3, padding 1 | 16 × 8 × 8 | $(9\cdot1+1)\cdot16 = 160$ |
| Pooling 2 × 2 | 16 × 4 × 4 | 0 |
| 32 filters, 3 × 3, padding 1 | 32 × 4 × 4 | $(9\cdot16+1)\cdot32 = 4640$ |
| Largest number of each map | 32 | 0 |
| Plain layer | 10 | $(32+1)\cdot10 = 330$ |

Together 5,130 numbers. The pictures get smaller from layer to layer, and the number of channels grows: fewer places, more meaning.

## Build it from scratch

Pooling in one line. Then an experiment: which pixels can influence one single number of the last layer? We light up one pixel after the other and look.

```python Pooling, and what one neuron sees
import numpy as np

def slide(picture):
    rows, cols = picture.shape
    out = np.zeros((rows - 2, cols - 2))
    for r in range(rows - 2):
        for c in range(cols - 2):
            out[r, c] = picture[r:r + 3, c:c + 3].sum()
    return out

def pool(picture):
    rows, cols = picture.shape[0] // 2, picture.shape[1] // 2
    tiles = picture[: rows * 2, : cols * 2].reshape(rows, 2, cols, 2)
    return tiles.max(axis=(1, 3))

print(pool(np.array([[1, 3, 0, 2],
                     [4, 2, 1, 1],
                     [0, 0, 5, 6],
                     [1, 0, 7, 8]])))

seen = np.zeros((16, 16), dtype=bool)
for r in range(16):
    for c in range(16):
        dot = np.zeros((16, 16))
        dot[r, c] = 1
        seen[r, c] = slide(pool(slide(dot)))[2, 2] > 0
for line in seen:
    print("".join("#" if v else "." for v in line))
print("one number depends on", seen.sum(), "pixels")
```

```output
[[4 2]
 [1 8]]
................
................
................
................
....########....
....########....
....########....
....########....
....########....
....########....
....########....
....########....
................
................
................
................
one number depends on 64 pixels
```

::: lines
def slide(picture) | A 3 × 3 window whose weights are all 1, so that every pixel under it counts
def pool(picture) | Cut the picture into tiles of 2 × 2 and keep the largest number of each
print(pool( | Four tiles, four winners: 4, 2, 1 and 8
dot[r, c] = 1 | A black picture with one single bright pixel
seen[r, c] = | Does it change the number at place (2, 2) after convolution, pooling, convolution?
:::

A block of 8 × 8 pixels, exactly as the formula says. Everything outside is invisible to this neuron. Real networks stack so many layers that the last neurons see the whole picture.

## The same thing with a library

Now the test that matters. Two networks of about the same size learn 1,200 small digits. Then we shift the test digits to the right.

```python Shift the digits
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32).reshape(-1, 1, 8, 8)
y = torch.tensor(y)
rows = torch.randperm(len(X))
train, test = rows[:1200], rows[1200:]

plain = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
filters = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(1),
    nn.Flatten(), nn.Linear(32, 10))

def shift(pictures, right):
    moved = torch.zeros_like(pictures)
    moved[..., right:] = pictures[..., : 8 - right]
    return moved

print("network  numbers  in place  1 pixel  2 pixels")
for name, model in [("plain", plain), ("filters", filters)]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for epoch in range(40):
        for batch in train[torch.randperm(len(train))].split(32):
            loss = nn.functional.cross_entropy(model(X[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    size = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        scores = [(model(shift(X[test], s)).argmax(dim=1) == y[test]).float().mean() for s in range(3)]
    print(f"{name:8} {size:7} {scores[0]:9.1%} {scores[1]:8.1%} {scores[2]:9.1%}")
```

```output
network  numbers  in place  1 pixel  2 pixels
plain       4810     97.0%    49.6%     18.8%
filters     5130     97.7%    75.0%     70.7%
```

::: lines
X = … .reshape(-1, 1, 8, 8) | Back into pictures: one channel, 8 rows, 8 columns
plain = nn.Sequential | Forget the shape of the picture, connect everything with everything
filters = nn.Sequential | The table from the worked example. `AdaptiveMaxPool2d(1)` keeps the largest number of each map
def shift | Move all pictures to the right. What falls over the edge is lost
scores = | Read the test digits in their place, then moved by one and by two pixels
:::

In place, both are nearly equal. Moved by two pixels, the plain network reads fewer than one digit in five, hardly better than guessing would be with ten. The network with filters still reads seven in ten, although nobody ever showed it a moved digit.

## Thirty years of ideas

| Network | Year | The idea that stayed | Weights | ImageNet |
|---|---|---|---|---|
| LeNet-5 | 1998 | convolution, pooling, plain layer | 60 thousand | |
| AlexNet | 2012 | the same, much larger, with ReLU, on graphics cards | 61 million | 57% |
| VGG-16 | 2014 | only small 3 × 3 windows, but many layers | 138 million | 72% |
| ResNet-50 | 2015 | [skip connections](#/learn/training-deep-networks) | 26 million | 81% |
| MobileNetV3 small | 2019 | a separate window for each channel, made for phones | 2.5 million | 68% |
| ViT-B/16 | 2020 | no convolution: a [transformer](#/learn/transformer-block) reads the picture as a row of tiles | 87 million | 81% |
| ConvNeXt tiny | 2022 | a CNN again, rebuilt with what was learned from transformers | 29 million | 83% |

The last column is the share of 50,000 test photos from ImageNet that are sorted correctly into 1,000 classes, by the weights that torchvision offers today. Some of them were trained with newer recipes than the original.

Look at VGG and ResNet: five times fewer weights, and a better result. Progress came from ideas, not only from size.

## Common mistakes

::: mistake “The filters will also forgive rotation and size”
They do not. A window that finds an upright edge does not find a slanted one, and a face twice as large needs other filters. Show such variations during training: turn, crop and mirror the pictures. That is called [[data-augmentation|data augmentation]].
:::

- **Mirroring everything.** A mirrored cat is a cat. A mirrored “b” is a “d”.
- **Pooling too often.** After six halvings, a picture of 64 pixels is one single pixel.
- **Guessing the size before the last layer.** Print the shape once, or use `nn.LazyLinear`, which finds out by itself.
- **Training a large CNN on a few hundred photos.** Borrow one that has already learned to see. That is [the next lesson](#/learn/transfer-learning).

## Try it yourself

```exercise
{"id":"pool","level":1,"q":"A tile of 2 × 2 holds the numbers 3, −1, 7 and 5. What does max pooling keep?","answer":7,"tolerance":0.001,"slips":[{"value":3.5,"say":"That is the average. *Max* pooling keeps the largest."},{"value":14,"say":"That is the sum."}],"hints":["Which one is the largest?"],"solution":["The largest of 3, −1, 7 and 5 is 7."]}
```

```exercise
{"id":"field","level":2,"q":"Three convolutions with 3 × 3 windows, stride 1, no pooling. How wide is the area that one neuron of the third layer sees?","answer":7,"tolerance":0.1,"slips":[{"value":9,"say":"The areas overlap. Every layer adds only 2 pixels, not 3."},{"value":3,"say":"That is the first layer."},{"value":5,"say":"That is the second layer."}],"hints":["$r_{\\text{new}} = r_{\\text{old}} + (3-1)\\cdot1$, starting with $r = 1$."],"solution":["$1 \\to 3 \\to 5 \\to 7$. Each layer adds $k - 1 = 2$."]}
```

```exercise
{"id":"flat","level":3,"q":"A picture has 32 × 32 pixels. The network: convolution with padding 1, pooling 2 × 2, convolution with padding 1 and 64 maps, pooling 2 × 2. All maps are then laid out in one row and connected to 10 outputs, with biases. How many numbers does this last layer learn?","answer":40970,"tolerance":0.5,"slips":[{"value":40960,"say":"Do not forget the 10 biases."},{"value":650,"say":"That would be right if every map were reduced to one number first."},{"value":163850,"say":"You halved the width only once. There are two pooling steps."}],"hints":["The width goes $32 \\to 32 \\to 16 \\to 16 \\to 8$.","The row has $64\\cdot8\\cdot8 = 4096$ numbers."],"solution":["$64\\cdot8\\cdot8 = 4096$ numbers go into the last layer.","$(4096 + 1)\\cdot10 = 40970$. Most of the weights of old networks sat in such layers. Newer ones average each map to one number instead."]}
```

**A larger challenge.** In the notebook, give the *plain* network a fair chance: during training, shift every batch at random by 0, 1 or 2 pixels. How much does it catch up? And what does the same trick do for the network with filters?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why do later layers of a CNN react to larger things than early layers?","options":[
  {"t":"Their windows are larger","why":"Often all windows are 3 × 3."},
  {"t":"Each of their inputs already summarises an area of the picture","ok":true,"why":"A 3 × 3 window over summaries covers the areas of all nine summaries."},
  {"t":"They have more weights","why":"More channels mean more patterns, not larger ones."}]},
 {"id":"q2","q":"What does max pooling throw away?","options":[
  {"t":"The exact place of a pattern inside its tile","ok":true,"why":"It keeps *that* the pattern is there and how strong it is. That is why small shifts matter less."},
  {"t":"The strongest answers","why":"Those are exactly what it keeps."},
  {"t":"Half of the channels","why":"Every channel is pooled separately. Their number stays the same."}]},
 {"id":"q3","q":"ResNet-50 has a fifth of the weights of VGG-16 and sorts more photos correctly. What is the best lesson from this?","options":[
  {"t":"Fewer weights are always better","why":"MobileNet has even fewer and sorts fewer photos correctly."},
  {"t":"VGG was programmed badly","why":"It was an excellent network in its time."},
  {"t":"How the layers are connected matters as much as how many weights there are","ok":true,"why":"Skip connections made it possible to train many thin layers instead of a few heavy ones."}]}
]
```

## Summary

- Convolutions find patterns, pooling keeps the strongest answers and shrinks the map.
- Deeper neurons see larger areas: the receptive field grows with every layer.
- Fewer places, more channels, and one plain layer at the end.
- Filters forgive shifts, but not rotation or size.

## Further reading

- LeCun and others, [Gradient-based learning applied to document recognition](https://doi.org/10.1109/5.726791) (1998), the paper about LeNet.
- He and others, [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385) (2015).
- [torchvision: Models and weights](https://docs.pytorch.org/vision/stable/models.html), the source of the last column.
