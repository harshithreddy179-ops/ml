## What are we learning?

How a computer stores a picture, and how one small window of nine numbers, slid over that picture, finds edges, corners and textures. This is called **[[convolution]]**.

After this lesson you can:

- describe a picture as a block of numbers,
- calculate one stop of a sliding window by hand,
- work out the size of the result from padding and stride,
- explain why a window needs so few weights.

## Why does it matter?

A photo from a phone has 12 million pixels in three colours. A plain layer that connects every pixel with only *one* neuron would need 36 million weights. And if the cat sat one step further to the left, all those weights would look at the wrong pixels. Convolution solves both problems with the same trick, and it made computers see.

## The idea in plain words

**A picture is a table of numbers.** In a grey picture every pixel is one number: 0 is black, 255 is white. In a colour picture every pixel has three, for red, green and blue. So a colour picture is three tables on top of each other. They are called [[channel|channels]].

**A filter is a small question.** Take a window of 3 × 3 weights. Lay it on the top left corner of the picture. Multiply each pixel by the weight on top of it, and add up the nine products. Write down the sum. Move the window one pixel to the right, and do it again. When you have been everywhere, you have a new picture: the **[[feature-map|feature map]]**. It is large where the picture looks like the window, and near zero where it does not.

::: analogy Reading with a stencil
Cut a small shape out of a card and slide the card over a page. Wherever the text below matches the hole, you make a mark. You do not need a new card for every place on the page. One is enough.
:::

Two ideas make this so strong:

- **Look locally.** An edge or an eye is made of neighbouring pixels. A small window is enough to see it.
- **Share the weights.** An edge is an edge, wherever it is. So the same nine weights are used everywhere.

## See it happen

Move the window over the picture and follow the nine multiplications. Then change the weights.

@lab convolution

1. With **Upright edges** on the cat, which parts light up? Switch to **Level edges** and compare.
2. The weights of an edge filter add up to 0. What does that mean on a smooth, evenly grey area?
3. Set the stride to 2. How large is the result now?
4. Write your own filter.

## The mathematics

For a picture $X$ and a window $W$ of size $k \times k$, the number at row $i$ and column $j$ of the result is

$$
Y_{ij} = \sum_{a=0}^{k-1}\sum_{b=0}^{k-1} W_{ab}\; X_{i+a,\; j+b}
$$

::: symbols
$X_{i+a,\,j+b}$ | X at row i plus a, column j plus b | the pixel that lies under the weight in row $a$, column $b$ of the window
$W_{ab}$ | W a b | the weight of the window at row $a$, column $b$
$\sum_a\sum_b$ | sum over a and b | add up all $k\cdot k$ products
$Y_{ij}$ | Y i j | one number of the feature map
:::

It is a [dot product](#/learn/vectors) between the window and the patch below it. So a filter answers the question: how similar is this patch to me?

(Mathematicians flip the window first and call *that* convolution. In deep learning nobody flips, because the weights are learned anyway.)

**Padding and stride.** A 3 × 3 window cannot be centred on a pixel at the edge, so the result is a little smaller than the picture. **[[padding]]** adds a frame of zeros around the picture to prevent that. The **[[stride]]** says how far the window jumps. With a stride of 2, the result is about half as wide and half as high.

$$
\text{size of the result} = \left\lfloor\frac{n + 2p - k}{s}\right\rfloor + 1
$$

::: symbols
$n$ | n | the width (or height) of the picture
$p$ | p | the padding: how many pixels are added on each side
$k$ | k | the size of the window
$s$ | s | the stride
$\lfloor\;\rfloor$ | rounded down | cut off everything after the decimal point
:::

**How many weights?** A layer that turns $c$ channels into $m$ feature maps has $m$ windows, each with $c$ slices and one bias:

$$
(k\cdot k\cdot c + 1)\cdot m
$$

::: symbols
$c$ | c | the channels that go in, for example 3 colours
$m$ | m | the feature maps that come out: one for every filter
:::

The size of the picture does not appear. Three colours into 16 maps with 3 × 3 windows need $(27+1)\cdot16 = 448$ numbers, for a stamp or for a poster.

::: check You move the cat in the picture 10 pixels to the right. What happens to the feature map of an edge filter?
It moves 10 pixels to the right as well, and otherwise stays the same (apart from the borders). The filter finds the same edges, in a new place. This property is called translation equivariance, and a plain layer does not have it.
:::

## A worked example

The window for upright edges, on a patch that is dark on the left and bright on the right:

$$
W=\begin{bmatrix}-1&0&1\\-1&0&1\\-1&0&1\end{bmatrix},\qquad \text{patch}=\begin{bmatrix}0&0&1\\0&0&1\\0&0&1\end{bmatrix}
$$

The left column gives $0+0+0$, the middle $0$, the right $1+1+1$. The sum is **3**, the strongest answer possible for values between 0 and 1. On an evenly bright patch the left column gives −3 and the right one +3. The sum is **0**: nothing to see here.

## Build it from scratch

A tiny picture of the letter T, 6 × 6 pixels, and two windows.

```python Slide a window over a picture
import numpy as np

picture = np.array([
    [0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0]])
upright = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]])

def slide(picture, window, padding=0, stride=1):
    picture = np.pad(picture, padding)
    k = len(window)
    size = (len(picture) - k) // stride + 1
    out = np.zeros((size, size), dtype=int)
    for row in range(size):
        for col in range(size):
            top, left = row * stride, col * stride
            patch = picture[top:top + k, left:left + k]
            out[row, col] = np.sum(patch * window)
    return out

print("upright edges")
print(slide(picture, upright))
print("level edges")
print(slide(picture, upright.T))
for padding, stride in [(0, 1), (1, 1), (1, 2)]:
    shape = slide(picture, upright, padding, stride).shape
    print("padding", padding, "stride", stride, "gives", shape)
```

```output
upright edges
[[ 2  1 -1 -2]
 [ 3  2 -2 -3]
 [ 3  3 -3 -3]
 [ 2  2 -2 -2]]
level edges
[[ 1  2  2  1]
 [-1 -1 -1 -1]
 [ 0  0  0  0]
 [-1 -2 -2 -1]]
padding 0 stride 1 gives (4, 4)
padding 1 stride 1 gives (6, 6)
padding 1 stride 2 gives (3, 3)
```

::: lines
picture = … upright = | The picture, 1 for bright. The window: minus on the left, plus on the right
np.pad(picture, padding) | Put a frame of zeros around it
size = ( | The formula from above, for a square picture
patch = picture[ … out[row, col] = | Cut out what lies under the window, multiply number by number, add up
upright.T | The same window on its side: minus on top, plus at the bottom. It finds level edges
:::

Read the first result like a picture. The left half is positive: there the image goes from dark to bright. The right half is negative: from bright to dark. In the second result, the top rows are positive where the bar of the T begins.

## The same thing with a library

PyTorch does the same, for whole batches, all channels and many filters at once. Here it searches a photo of ancient coins for edges, and we draw the answer with letters.

```python Edges in a photograph
import base64
import json
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/pictures.json"
coins = json.load(urlopen(URL))["pictures"]["coins"]
pixels = np.frombuffer(base64.b64decode(coins), dtype=np.uint8) / 255
photo = torch.tensor(pixels, dtype=torch.float32).reshape(1, 1, 64, 64)

upright = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]])
filters = torch.stack([upright, upright.T]).unsqueeze(1)
maps = F.conv2d(photo, filters, padding=1)
print("photo", list(photo.shape), "filters", list(filters.shape), "maps", list(maps.shape))

strength = (maps ** 2).sum(dim=1, keepdim=True).sqrt()
for row in F.max_pool2d(strength, kernel_size=(4, 2))[0, 0]:
    print("".join("#" if v > 2 else "+" if v > 1 else "." for v in row))
```

```output
photo [1, 1, 64, 64] filters [2, 1, 3, 3] maps [1, 2, 64, 64]
++++++++++++++++++++++++++++++++
+...............................
++######...+#####...+####+..+###
+#.....##.+#+...##.###..###+#+.#
+#....+##.+#....##.##....##.##.#
+######+...######..+######..+###
+...............................
+............++...............+#
++#####...########..######..+###
+#+...##..#+.....####...+##.#+.#
+#....+#..##++..+####....##.##.#
++####++..+#######..######+..###
...+++..........................
++#######......++.....+#######..
#.......+#..+#######.##......##.
###+######..########+##+#######+
```

::: lines
coins = json.load … photo = | Load 64 × 64 grey pixels. The shape is [pictures, channels, rows, columns]
upright = | A well-known edge window, the Sobel filter. The middle row counts double
filters = torch.stack | Two windows: one for upright and one for level edges. `unsqueeze(1)` says that each has one input channel
maps = F.conv2d | Slide both over the photo. One picture in, two feature maps out
strength = | Combine both maps: how strong is the edge here, in whatever direction?
for row in F.max_pool2d | Shrink the map so that it fits on the page, and draw a character for each value
:::

You can count the coins. The frame of `#` around everything is not in the photo. It comes from the padding: the zeros outside look like black, and so the border of the photo looks like an edge.

In this program *we* chose the weights. In a [convolutional network](#/learn/convolutional-networks) they start at random and are learned, like all other weights. The first layer then usually invents edge filters on its own.

## Common mistakes

::: mistake Mixing up the order of the axes
PyTorch wants [pictures, channels, rows, columns]. Matplotlib and most image files use [rows, columns, channels]. Use `permute`, never `reshape`, to change between them. The [shape workshop](#/playground/tensor) shows why.
:::

- **Forgetting the batch axis.** A single picture needs the shape `[1, 3, H, W]`. Add the 1 with `unsqueeze(0)`.
- **Pixels from 0 to 255 straight into the network.** Divide by 255, and standardize.
- **Expecting a window to see the whole object.** One layer sees 3 × 3 pixels. Only a stack of layers sees more.

## Try it yourself

```exercise
{"id":"stop","level":1,"q":"The window $\\begin{bmatrix}0&1\\\\-1&0\\end{bmatrix}$ lies on the patch $\\begin{bmatrix}2&5\\\\3&4\\end{bmatrix}$. What number does it write down?","answer":2,"tolerance":0.001,"slips":[{"value":8,"say":"The 3 is multiplied by −1, so it is taken away."},{"value":14,"say":"You added all pixels. Multiply each by its weight first."}],"hints":["Only the weights 1 and −1 matter: $1\\cdot5$ and $-1\\cdot3$."],"solution":["$0\\cdot2 + 1\\cdot5 - 1\\cdot3 + 0\\cdot4 = 2$."]}
```

```exercise
{"id":"size","level":2,"q":"A picture is 224 pixels wide. You use windows of size 7 with padding 3 and stride 2. How wide is the feature map?","answer":112,"tolerance":0.1,"slips":[{"value":111.5,"say":"Round down before you add 1."},{"value":109,"say":"The padding is added on both sides: $+2p$, not $+p$ or nothing."},{"value":224,"say":"With a stride of 2 the window jumps, so the result is about half as wide."}],"hints":["$(224 + 2\\cdot3 - 7)/2 = 223/2$","Round 111.5 down, then add 1."],"solution":["$\\lfloor 223/2\\rfloor + 1 = 111 + 1 = 112$. This is the first layer of ResNet."]}
```

```exercise
{"id":"weights","level":3,"q":"A layer takes 64 channels and makes 128 feature maps with 3 × 3 windows, with biases. How many numbers does it learn?","answer":73856,"tolerance":0.5,"slips":[{"value":1280,"say":"Every window has one slice for each of the 64 input channels."},{"value":73728,"say":"Add one bias for each of the 128 filters."},{"value":576,"say":"That is one filter without its bias. There are 128."}],"hints":["One filter has $3\\cdot3\\cdot64 = 576$ weights and one bias.","$577 \\cdot 128$"],"solution":["$(3\\cdot3\\cdot64 + 1)\\cdot128 = 577\\cdot128 = 73856$."]}
```

**A larger challenge.** In the notebook, find filters that blur, sharpen and find slanted lines. Then apply a blur *before* the edge filter to the coins. What gets better, and what gets lost?

## Check your understanding

```quiz
[
 {"id":"q1","q":"All nine weights of a window are $1/9$. What does this filter do?","options":[
  {"t":"It finds bright spots","why":"It answers with the average, so a bright spot becomes a pale smear."},
  {"t":"It blurs the picture","ok":true,"why":"Every pixel is replaced by the average of its neighbourhood."},
  {"t":"It makes the picture darker by a factor of 9","why":"The nine ninths add up to 1, so the brightness stays."}]},
 {"id":"q2","q":"You use the same layer on pictures that are twice as wide and twice as high. How many more weights do you need?","options":[
  {"t":"None","ok":true,"why":"The windows stay the same, they only slide further. The feature maps get larger, not the layer."},
  {"t":"Twice as many","why":"The number of weights depends on the window and the channels, not on the picture."},
  {"t":"Four times as many","why":"That would be true for a plain layer that connects every pixel."}]},
 {"id":"q3","q":"What does the dot product have to do with convolution?","options":[
  {"t":"Nothing, it is a different calculation","why":"Multiply matching numbers and add up: that is exactly a dot product."},
  {"t":"It is used only in the last layer","why":"It is used at every stop of the window."},
  {"t":"Each number of the feature map is a dot product of the window and the patch below it","ok":true,"why":"So the map is large where the patch points in the same direction as the window."}]}
]
```

## Summary

- A picture is a block of numbers: channels × rows × columns.
- A window slides over it. At every stop: multiply, add up, write down.
- Padding keeps the size, stride shrinks it.
- The weights are shared, so their number does not depend on the size of the picture.

## Further reading

- [CNN Explainer](https://poloclub.github.io/cnn-explainer/), an interactive view inside a small network.
- [Image kernels explained visually](https://setosa.io/ev/image-kernels/)
- [CS231n: Convolutional networks](https://cs231n.github.io/convolutional-networks/) from Stanford.
