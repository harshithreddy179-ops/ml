## What are we learning?

How a model says not only *what* is in a picture, but *where*: with a box around every object, or by painting every single pixel.

After this lesson you can:

- measure how well two boxes or two masks fit, with [[iou|overlap]],
- clean up the hundreds of boxes that a detector really produces,
- tell detection, semantic and instance segmentation apart,
- see through a score that sounds good and means nothing.

## Why does it matter?

“There is a pedestrian in this picture” does not help a car. It must know where. Counting cells under a microscope, finding ripe tomatoes for a robot arm, blurring faces before a photo is published: all of these need places, not only names.

## The idea in plain words

There are three questions, each harder than the one before:

| Task | Answer | Example |
|---|---|---|
| Classification | one name for the whole picture | “dog” |
| **[[object-detection|Detection]]** | a box and a name for every object | “dog here, dog there” |
| **[[segmentation|Segmentation]]** | a name for every pixel | “these pixels are dog” |

**How does a detector find boxes?** It uses the feature maps of a [CNN](#/learn/convolutional-networks). At every place of the map it asks: is there something here, what is it, and how far away are its four edges? So it answers thousands of times for one picture. Around a real dog, dozens of places say “dog”, each with a slightly different box.

Therefore a clean-up comes at the end. Take the box with the highest score and keep it. Remove all other boxes of the same kind that overlap it strongly, because they probably mean the same dog. Go on with the best of the rest. This is called **[[nms|non-maximum suppression]]**, or NMS.

::: analogy Many hands in the classroom
The teacher asks a question. Twenty children point at the same bird on the roof. The teacher does not write down twenty birds. They take the child who sounds most certain, ignore everybody who points at the same spot, and then ask: does anybody see something *else*?
:::

**How does segmentation work?** The same idea, down to the pixel. The network first shrinks the picture, to understand what is on it, and then enlarges the result again, to say it for every place. Skip connections bring back the fine detail that was lost on the way down. This shape, down and up again, gave the best-known network its name: **U-Net**.

## See it happen

Put a box around the cat yourself. Then clean up the output of a real detector, and finally look at masks pixel by pixel.

@lab boxes {"tab":"fit"}

1. In **Overlap**, how exact must your box be to reach 90%?
2. In **Too many boxes**, start with the photo of three dogs. Both sliders are needed. What do you lose if you set the overlap limit very low?
3. In **Pixel by pixel**, compare the two numbers for an empty mask.

## The mathematics

**How well do two boxes fit?** Divide the area they share by the area they cover together. This is **intersection over union**, or IoU:

$$
\text{IoU} = \frac{|A \cap B|}{|A \cup B|}
$$

::: symbols
$A$ | A | the pixels of the first box or mask
$B$ | B | the pixels of the second
$A \cap B$ | A and B | the pixels that lie in both
$A \cup B$ | A or B | the pixels that lie in at least one of them
$\|\ldots\|$ | the size of | how many pixels these are
:::

It is 1 for a perfect fit and 0 if they do not touch. A detection usually counts as correct from 0.5 on.

For masks you will also meet the **Dice** score. It is a close relative and always at least as high:

$$
\text{Dice} = \frac{2\,|A\cap B|}{|A|+|B|} = \frac{2\cdot\text{IoU}}{1+\text{IoU}}
$$

::: symbols
$\|A\|+\|B\|$ | the size of A plus the size of B | the shared part is counted twice here, and so it is above as well
:::

**How good is a detector as a whole?** Sort all its boxes by their score and go down the list. At every step you can work out [precision and recall](#/learn/precision-and-recall): how many boxes so far are right, and how many of all objects have been found? The area under that curve is the **[[average-precision|average precision]]**, AP. The average over all kinds of objects is called **mAP**. Papers often average over ten overlap limits from 0.5 to 0.95 as well.

::: check A tumour covers 1% of the pixels of a scan. A model paints nothing at all. How many pixels does it get right, and what is its overlap?
99% of the pixels are right, because nearly all of them are healthy. The overlap is 0, because it shares nothing with the tumour. That is why the share of correct pixels is almost never reported alone.
:::

## A worked example

Box $A$ goes from (0, 0) to (10, 10), and box $B$ from (5, 0) to (15, 10).

- They share the strip from 5 to 10, so $5 \cdot 10 = 50$ pixels.
- Each covers 100. Together they cover $100 + 100 - 50 = 150$. The shared part must not be counted twice.
- $\text{IoU} = 50/150 = 0.33$.

Half of each box lies on the other one, and still the overlap is only a third. IoU is strict.

## Build it from scratch

Overlap in five lines, the clean-up in six, and then the trap with the pixels.

```python Overlap, clean-up, masks
import numpy as np

def overlap(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(0, width) * max(0, height)
    area_a, area_b = [(r[2] - r[0]) * (r[3] - r[1]) for r in (a, b)]
    return shared / (area_a + area_b - shared)

def tidy(boxes, least, limit):
    keep = []
    for box in sorted(boxes, key=lambda r: -r[4]):
        if box[4] >= least and all(overlap(box, k) <= limit for k in keep):
            keep.append(box)
    return keep

boxes = [
    (10, 10, 110, 110, 0.90),
    (15, 12, 115, 108, 0.85),
    (12, 20, 90, 118, 0.60),
    (90, 15, 180, 112, 0.75),
    (200, 40, 260, 120, 0.80),
    (205, 50, 270, 118, 0.30)]
print("overlap with the first:", [round(float(overlap(boxes[0], b)), 2) for b in boxes[1:]])
for limit in [0.9, 0.5, 0.05]:
    print("limit", limit, "keeps", [k[4] for k in tidy(boxes, 0.25, limit)])

truth, shifted, empty = np.zeros((3, 10, 10), dtype=bool)
truth[3:6, 3:6] = True
shifted[4:7, 3:6] = True
for name, mask in [("shifted", shifted), ("empty", empty)]:
    pixels = (mask == truth).mean()
    iou = (mask & truth).sum() / (mask | truth).sum()
    print(f"{name:8} {pixels:.0%} of the pixels right, overlap {iou:.2f}")
```

```output
overlap with the first: [0.87, 0.66, 0.11, 0.0, 0.0]
limit 0.9 keeps [0.9, 0.85, 0.8, 0.75, 0.6, 0.3]
limit 0.5 keeps [0.9, 0.8, 0.75]
limit 0.05 keeps [0.9, 0.8]
shifted  94% of the pixels right, overlap 0.50
empty    91% of the pixels right, overlap 0.00
```

::: lines
width = … height = | How far do the boxes reach into each other? Negative if they do not touch
shared = max(0, width) | The shared area, and 0 for boxes that do not touch
def tidy | Non-maximum suppression: go through the boxes from the surest to the least sure
all(overlap(box, k) | Keep a box only if it does not overlap too much with any box we already kept
boxes = [ | Left, top, right, bottom, and the score of the detector
truth, shifted, empty = | Three masks of 10 × 10 pixels. The object covers 9 of them
pixels = … iou = | Two ways to judge the same mask
:::

With a limit of 0.9 nothing is tidied up. With 0.5 one box is left for each object. With 0.05 the box with the score 0.75 disappears as well, although it was a *different* object that only stood close to the first.

## The same thing with a library

A real detector, made for phones, on three photos. (It loads its 13 MB of weights from the internet the first time.)

```python A real detector
import io
from urllib.request import urlopen

import torch
from PIL import Image
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import to_tensor

URL = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/photos/"
weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
detector = ssdlite320_mobilenet_v3_large(weights=weights).eval()
names = weights.meta["categories"]

for photo in ["dogs.webp", "laptop.webp", "kitchen.webp"]:
    image = Image.open(io.BytesIO(urlopen(URL + photo).read())).convert("RGB")
    with torch.no_grad():
        found = detector([to_tensor(image)])[0]
    print(f"{photo}: {len(found['scores'])} boxes")
    for label, score, box in zip(found["labels"], found["scores"], found["boxes"]):
        if score > 0.4:
            print(f"  {names[label]:7} {score:4.0%} at {box.round().int().tolist()}")
```

```output
dogs.webp: 300 boxes
  dog     100% at [296, 32, 475, 204]
  dog      98% at [8, 147, 383, 365]
  dog      73% at [340, 84, 473, 202]
  dog      40% at [208, 155, 388, 324]
laptop.webp: 300 boxes
  cat      93% at [18, 139, 400, 327]
  laptop   82% at [36, 2, 420, 314]
  remote   46% at [308, 234, 408, 315]
kitchen.webp: 300 boxes
  dog      95% at [261, 66, 420, 370]
  chair    41% at [384, 5, 498, 266]
```

::: lines
weights = … detector = | The model and its trained weights. It knows 90 kinds of objects from the COCO collection
image = … to_tensor(image) | A photo as a block of numbers between 0 and 1
found = detector( | A list of pictures in, a list of results out. Each has labels, scores and boxes. NMS has already been done
if score > 0.4 | Show only the boxes of which it is reasonably sure
:::

The model always returns 300 boxes, most of them with a tiny score. **You** choose the limit. In the first photo it is very sure of two dogs. The third dog, half hidden, gets a third box, and a fourth box is a mistake. Compare with the laboratory above.

## Which model for what?

| Family | Idea | Known names |
|---|---|---|
| Two steps | first suggest regions, then look closer at each | Faster R-CNN (2015), Mask R-CNN (2017) for masks |
| One step | predict all boxes at once: fast enough for video | SSD, YOLO (both 2016) and many successors |
| Transformer | predict a fixed set of objects and match them, no clean-up needed | DETR (2020) |
| Down and up | one name for each pixel | FCN, U-Net (both 2015) |
| Prompted | click on something and get its mask, for any object | Segment Anything (2023) |

*Semantic* segmentation gives all dogs the same colour. *Instance* segmentation gives every dog its own.

## Common mistakes

::: mistake Trusting the share of correct pixels
If the object is small, a model that paints nothing looks excellent. Always report the overlap, separately for each kind of object.
:::

- **One limit for everything.** In a crowd, people stand in front of each other. A strict overlap limit deletes real people.
- **Mirroring the picture but not the boxes.** When you vary pictures during training, the boxes have to move along.
- **Mixing box formats.** Some tools write left, top, right, bottom. Others write centre, width, height. Draw a few boxes before you train.
- **Reading the score as a probability.** It is often badly [calibrated](#/learn/calibration).

## Try it yourself

```exercise
{"id":"iou","level":1,"q":"Two boxes of 100 pixels each share 60 pixels. What is their IoU? Give two decimals.","answer":0.43,"tolerance":0.005,"slips":[{"value":0.6,"say":"Divide by the area that both cover *together*, not by one box."},{"value":0.3,"say":"The shared part must not be counted twice: $100 + 100 - 60$."}],"hints":["Together they cover $100 + 100 - 60 = 140$ pixels."],"solution":["$60/(100+100-60) = 60/140 = 0.43$."]}
```

```exercise
{"id":"nms","level":2,"q":"A detector gives five boxes with the scores 0.9, 0.8, 0.7, 0.6 and 0.2. The boxes 0.9 and 0.7 overlap by 0.65, the boxes 0.8 and 0.6 overlap by 0.4. All others do not touch. You keep scores from 0.25 on and remove boxes that overlap a better one by more than 0.5. How many boxes are left?","answer":3,"tolerance":0.1,"slips":[{"value":4,"say":"The box with 0.7 overlaps the best one by more than 0.5."},{"value":2,"say":"0.4 is below the limit of 0.5, so the box with 0.6 stays."}],"hints":["The box with 0.2 is below the first limit.","Go through the rest from the top: 0.9 stays. Then 0.8, 0.7 and 0.6."],"solution":["0.2 is dropped for its score, and 0.7 because it overlaps the 0.9 by 0.65.","0.9, 0.8 and 0.6 stay: 3 boxes."]}
```

```exercise
{"id":"dice","level":3,"q":"A paper reports a Dice score of 0.8 for a mask. What is the IoU? Give two decimals.","answer":0.67,"tolerance":0.005,"slips":[{"value":0.89,"say":"You used the formula in the wrong direction. IoU is always the lower of the two."},{"value":0.4,"say":"Solve $0.8 = 2\\cdot\\text{IoU}/(1+\\text{IoU})$ for IoU."}],"hints":["$0.8\\,(1 + \\text{IoU}) = 2\\,\\text{IoU}$","$0.8 = 1.2\\,\\text{IoU}$"],"solution":["From $0.8 + 0.8\\,\\text{IoU} = 2\\,\\text{IoU}$ follows $\\text{IoU} = 0.8/1.2 = 0.67$.","So compare Dice only with Dice, and IoU only with IoU."]}
```

**A larger challenge.** In the notebook, load a photo of your own with several objects. Count by hand what is there. Then find the score limit that gives the fewest mistakes. Try it on a second photo. Does the same limit work?

## Check your understanding

```quiz
[
 {"id":"q1","q":"Why does a detector need a clean-up at all?","options":[
  {"t":"Because its boxes are too large","why":"Their size is not the reason. There are too many of them."},
  {"t":"Because many neighbouring places report the same object","ok":true,"why":"Each of them answers for itself and does not know about the others."},
  {"t":"Because the photo is noisy","why":"It happens on a perfect photo just as well."}]},
 {"id":"q2","q":"You want to know how many apples lie in a basket, even if they touch. What do you need?","options":[
  {"t":"Classification","why":"It would only say “apple”."},
  {"t":"Semantic segmentation","why":"All apples get the same colour, and touching apples melt into one patch."},
  {"t":"Instance segmentation or detection","ok":true,"why":"Both treat every apple as a separate object."}]},
 {"id":"q3","q":"In a photo of a crowd, the detector finds only half of the people. Many were removed in the clean-up. What do you change?","options":[
  {"t":"Raise the overlap limit, so that boxes may overlap more","ok":true,"why":"Two people behind each other overlap strongly and are still two people. The price is a few double boxes."},
  {"t":"Raise the score limit","why":"Then even fewer boxes remain."},
  {"t":"Lower the overlap limit","why":"This removes even more people who stand close together."}]}
]
```

## Summary

- Detection gives boxes, segmentation gives pixels.
- IoU: shared area divided by the area covered together.
- NMS keeps the surest box and removes its close copies.
- For small objects, never trust the share of correct pixels.

## Further reading

- Ren and others, [Faster R-CNN](https://arxiv.org/abs/1506.01497) (2015), and Redmon and others, [You only look once](https://arxiv.org/abs/1506.02640) (2016)
- Ronneberger and others, [U-Net](https://arxiv.org/abs/1505.04597) (2015)
- [torchvision: Object detection and segmentation models](https://docs.pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection)
