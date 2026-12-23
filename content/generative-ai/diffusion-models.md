## What are we learning?

How a network paints a picture that nobody has ever drawn, by cleaning up pure noise.

After this lesson you can:

- explain why it is easier to repair a picture than to invent one,
- build and train a painter of digits in one minute,
- control *what* is painted, and know the price of too much control,
- say what the programs behind today’s picture generators do differently.

## Why does it matter?

Programs that turn a sentence into a picture, a film or a voice nearly all work with [[diffusion]] or its close relatives. The same method designs new proteins and materials, and forecasts the weather. And the main idea fits on one page.

## The idea in plain words

“Paint a cat!” is a difficult task for a network. Where should the first line go? There are millions of right answers, and their average is a grey blur.

“Here is a slightly dirty photo of a cat. What is the dirt?” is much easier. So we do this:

1. **Make it dirty.** Take a real picture and mix it with random noise, sometimes a little, sometimes nearly completely.
2. **Learn to clean.** The network sees the mixture and guesses the way back to the picture. We know the right answer, because we made the mixture ourselves.
3. **Paint.** Start with *pure* noise. Ask the network for the way back, but go only a small step. Ask again, and again. After twenty steps, a new picture has appeared.

It has never existed before. The noise decided which one it became. Other noise, other picture.

::: analogy Shapes in the clouds
Look at a cloud until you see a face in it. Now imagine that you may push the cloud a little, so that the face becomes clearer. Look again, push again. In the end there is a face, although nobody planned it. With another cloud, it would have become another face.
:::

## See it happen

@lab noise

1. Press “From noise to shape”. The noise is at 60%, and the points still look random. At which percentage can you first tell the heart?
2. Set the blur to none and run it again. What is wrong with a perfect guesser?
3. Paint digits: compare 2, 5 and 20 steps, then guidance 0, 2 and 8. What do you gain, and what do you lose?

## The mathematics

Mix a picture $x$ with noise $\varepsilon$. The time $t$ says how much noise there is:

$$
x_t = (1 - t)\, x + t\, \varepsilon
$$

This is a straight line from the picture ($t = 0$) to the noise ($t = 1$). Its direction is always the same: $\varepsilon - x$. This direction is what the network learns:

$$
L = \big\lVert\, v(x_t, t) - (\varepsilon - x) \,\big\rVert^2
$$

To paint, walk back in $N$ small steps:

$$
x \leftarrow x - \frac{1}{N}\, v(x, t)
$$

::: symbols
$x$ | x | a real picture, as a list of numbers
$\varepsilon$ | epsilon | noise: random numbers from the normal distribution
$t$ | t | the share of noise, from 0 to 1
$x_t$ | x t | the mixture
$v$ | v | the network. It sees the mixture and $t$, and guesses the direction
$N$ | N | the number of steps when painting
:::

This version is called [[flow-matching|flow matching]]. The older form (and the laboratory above) mixes along a quarter circle instead of a straight line. The idea is the same.

**Guidance.** To get a certain digit, we tell the network which one we want. Sometimes, during training, we leave this out. When painting, we ask twice, with and without the wish, and exaggerate the difference $g$ times:

$$
v = v_{\text{without}} + g \cdot (v_{\text{with}} - v_{\text{without}})
$$

::: check Why not go the whole way in a single step?
From pure noise, thousands of pictures are equally possible. The best guess is their average, and that is blurred. After a small step, some possibilities drop out, and the next guess is sharper.
:::

## A worked example

A “picture” with a single number: $x = 2$. The noise is $\varepsilon = -1$.

1. At $t = 0.25$, the mixture is $0.75 \times 2 + 0.25 \times (-1) = 1.25$.
2. The true direction is $\varepsilon - x = -3$. That is what the network should answer.
3. Suppose it answers $-2.6$. The error is $(-2.6 + 3)^2 = 0.16$.
4. Now we paint. We are at $t = 1$, at the noise $-1$, and want to arrive in 2 steps. The network says $-2.6$: $-1 - \tfrac{1}{2} \times (-2.6) = 0.3$.
5. At $t = 0.5$, it sees more clearly and says $-3.2$: $0.3 - \tfrac{1}{2} \times (-3.2) = 1.9$. Nearly the real picture.

## Build it from scratch

The pictures are 1,797 small handwritten digits with 8 by 8 points, which come with scikit-learn. The painter is an ordinary network with four layers. It is trained in less than half a minute.

```python A painter of digits
import torch
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from torch import nn

data = load_digits()
x = torch.tensor(data.data).float() / 8 - 1
y = torch.tensor(data.target)
NOBODY = 10

class Painter(nn.Module):
    def __init__(self, wide=512):
        super().__init__()
        self.digit = nn.Embedding(11, 64)
        self.net = nn.Sequential(
            nn.Linear(64 + 64 + 16, wide), nn.SiLU(),
            nn.Linear(wide, wide), nn.SiLU(),
            nn.Linear(wide, wide), nn.SiLU(), nn.Linear(wide, 64))

    def forward(self, x, t, digit):
        waves = t[:, None] * 2 ** torch.arange(8)
        return self.net(torch.cat(
            [x, self.digit(digit), waves.sin(), waves.cos()], dim=1))

torch.manual_seed(0)
model = Painter()
STEPS = 2000
optimizer = torch.optim.AdamW(model.parameters())
plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.002, STEPS)
for step in range(STEPS):
    i = torch.randint(len(x), (256,))
    noise = torch.randn(256, 64)
    t = torch.rand(256)
    mixed = (1 - t)[:, None] * x[i] + t[:, None] * noise
    wish = torch.where(torch.rand(256) < 0.15, NOBODY, y[i])
    loss = ((model(mixed, t, wish) - (noise - x[i])) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    plan.step()

def paint(digits, steps=20, guidance=2.0):
    p, nobody = torch.randn(len(digits), 64), torch.full_like(digits, NOBODY)
    film = [p]
    with torch.no_grad():
        for k in range(steps, 0, -1):
            t = torch.full((len(digits),), k / steps)
            without, wanted = model(p, t, nobody), model(p, t, digits)
            p = p - (without + guidance * (wanted - without)) / steps
            film.append(p)
    return film

def show(pictures):
    for r in range(0, 8, 2):
        print("  ".join("".join(
            " ▀▄█"[int(up) + 2 * int(low)]
            for up, low in zip(p[8 * r : 8 * r + 8] > 0,
                               p[8 * r + 8 : 8 * r + 16] > 0))
            for p in pictures))
    print()

torch.manual_seed(1)
film = paint(torch.arange(5))
for k in (0, 10, 14, 20):
    print(f"after {k} of 20 steps")
    show(film[k])

judge = KNeighborsClassifier(3).fit(x, data.target)
wish = torch.arange(10).repeat(100)

def variety(p, digits):
    return sum(torch.pdist(p[digits == d]).mean() for d in range(10)) / 10

print("guidance steps  as wished  variety  nearest real")
for guidance, steps in ((0, 20), (1, 20), (2, 20), (8, 20), (2, 2)):
    p = paint(wish, steps, guidance)[-1].clamp(-1, 1)
    right = (judge.predict(p) == wish.numpy()).mean()
    nearest = torch.cdist(p, x).amin(1).mean()
    print(f"{guidance:5}{steps:8}{right:10.0%}{variety(p, wish):10.1f}"
          f"{nearest:11.1f}")
nearest = torch.cdist(x, x).kthvalue(2, dim=1).values.mean()
print(f"real digits{100:11}%{variety(x, y):10.1f}{nearest:11.1f}")
```

```output
after 0 of 20 steps
 ▄   ▄▄▄        █▀  ▀ ██▄▄█    █▀▄▀ ▄▄   █▀█▀█  
▄ ▀▀█▀ ▀  ▄▀ █  █▄  ▄▄███▄▀▄  ▀█▄▀█▀██  ▄ ▀ ▄▄█▀
▀▄▀ █▀█   ██▀ ▀  ▀  █▄▄   ▀▀  ▀▄▄ █▀▀█  ▄ ██▄▄ ▄
▄█▀ █▀▀▀  █ ▀█▀██▄  █▀██▄█ ▄  █▀▀▄   █  █▄▀█▄▀▀ 

after 10 of 20 steps
   ▄█▄        ▄ ▀     ███ ▄    █▀▀▀▄     █ █▀█  
  ▀  ▀ ▀     █▄  ▄    ▀██▄ ▄   ▀ ▀█▀██    █▀▄▄█▀
▀▀█ ▄ █   ▄▀▀ ▀  ▀   ▄▄▀   ▀  ▀   █▀     ▄█▄▄█  
 ▄▀██▀▀▀  ▄ ▀█▀██▄  ▄▀██▄▄▄▄   ▀█▄▄▀    ▀  ▀█   

after 14 of 20 steps
  ▄▄█▄       █        ███      ▄█▀▀▄       ▄▀   
  ▀  ▀       █▄       ▀▄█         █▀      █▀ ▄▄ 
 ▀█   █     ▀▀▀       ▄█▀         ▀▀     ▄█▄▄█  
  ▀██▀    ▄ ▀█▀██▄    ██▄▄▄     █▄▄▀       ▀█   

after 20 of 20 steps
  ▄██▄       █        ███       █▀█▄       ▄█   
  █  ▀       █▄       ▀ █         █▀      █▀ ▄▄ 
  █   █      ▀█       ▄█▀         ▀█     ▄█▄▄█  
  ▀██▀       ████▄    ██▄▄▄     █▄▄█      ▀▀█   

guidance steps  as wished  variety  nearest real
    0      20       11%       4.8        2.8
    1      20       98%       3.6        2.2
    2      20      100%       3.6        2.0
    8      20      100%       4.9        2.8
    2       2      100%       2.7        1.9
real digits        100%       4.5        2.1
```

::: lines
mixed = (1 - t)[:, None] * x[i] + t[:, None] * noise | The mixture. Every picture in the pile gets its own share of noise
waves = t[:, None] * 2 ** torch.arange(8) | Tells the network the time as a pattern of waves, as for the positions in a [transformer](#/learn/multi-head-and-positions)
wish = torch.where(torch.rand(256) < 0.15, NOBODY, y[i]) | In 15% of the cases we hide the digit. So the network also learns to paint without a wish
p = p - (without + guidance * (wanted - without)) / steps | One small step back, with the difference exaggerated
" ▀▄█"[int(up) + 2 * int(low)] | Only for printing: one letter shows two points of the picture
nearest = torch.cdist(x, x).kthvalue(2, dim=1).values.mean() | For real digits we take the second nearest, because the nearest is the digit itself
:::

These digits are not copies. The network made them out of random numbers. Now the table. *Variety* is the mean distance between pictures of the same digit, *nearest real* the distance to the most similar real one. Without guidance (0), the painter ignores the wish. With too much guidance (8), its digits are clear, but exaggerated: they move away from each other and also from everything real. With only 2 steps, they all look alike: the blurred average.

## The same thing with a library

The library `diffusers` contains the building blocks of all well-known picture models. A real painter is a *U-Net* or a transformer, which sees neighbouring points together. The *scheduler* takes care of the steps.

```python A better painter with diffusers
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, UNet2DModel
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier

data = load_digits()
x = torch.tensor(data.images).float()[:, None] / 8 - 1
y = torch.tensor(data.target)
torch.manual_seed(0)
model = UNet2DModel(
    sample_size=8, in_channels=1, out_channels=1, layers_per_block=1,
    block_out_channels=(32, 64), norm_num_groups=8, num_class_embeds=11,
    down_block_types=("DownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "UpBlock2D"), add_attention=False)
optimizer = torch.optim.AdamW(model.parameters())
plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.003, 300)
for step in range(300):
    i = torch.randint(len(x), (64,))
    noise, t = torch.randn(64, 1, 8, 8), torch.rand(64, 1, 1, 1)
    wish = torch.where(torch.rand(64) < 0.15, 10, y[i])
    out = model((1 - t) * x[i] + t * noise, 1000 * t.flatten(), wish).sample
    loss = ((out - (noise - x[i])) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    plan.step()

model.eval()
scheduler = FlowMatchEulerDiscreteScheduler()
scheduler.set_timesteps(20)
wish = torch.arange(10).repeat(20)
nobody = torch.full_like(wish, 10)
p = torch.randn(200, 1, 8, 8)
with torch.no_grad():
    for t in scheduler.timesteps:
        without, wanted = model(p, t, nobody).sample, model(p, t, wish).sample
        p = scheduler.step(without + 2 * (wanted - without), t, p).prev_sample
judge = KNeighborsClassifier(3).fit(x.flatten(1), data.target)
right = (judge.predict(p.flatten(1)) == wish.numpy()).mean()
print(f"numbers: {sum(q.numel() for q in model.parameters()):,}")
print(f"read as wished: {right:.0%}")
```

```output
numbers: 635,681
read as wished: 100%
```

::: lines
model = UNet2DModel( | Shrinks the picture, thinks, and enlarges it again, with shortcuts between equal sizes
1000 * t.flatten(), wish).sample | This library counts the time from 0 to 1,000
p = scheduler.step(without + 2 * (wanted - without), t, p).prev_sample | The same small step as ours. There are cleverer schedulers that need fewer steps
:::

**And the big ones?** Three things are different. They do not paint points, but a compressed form of the picture, which a second network unpacks at the end (*latent diffusion*). Their wish is a sentence, turned into arrows by a language model or by [CLIP](#/learn/multimodal-models). And they are transformers with billions of numbers. You can run some of them yourself if you have a graphics card with 13 GB (not run here):

```text A sentence becomes a picture
import torch
from diffusers import Flux2KleinPipeline

name = "black-forest-labs/FLUX.2-klein-4B"          # open, Apache 2.0
pipe = Flux2KleinPipeline.from_pretrained(name, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
picture = pipe("a lighthouse made of books, in the rain",
               guidance_scale=1.0, num_inference_steps=4).images[0]
picture.save("lighthouse.png")
```

Four steps are enough here because the model is [distilled](#/learn/quantization-and-distillation): it learned to do in one step what its teacher did in many.

## Common mistakes

::: mistake “It puts pictures together out of its collection”
There is no collection inside. The model has a few billion numbers and has seen billions of pictures, so it cannot have stored them all. But pictures that occurred very often in the training can come out almost unchanged. That has been shown for well-known models, and it matters for copyright.
:::

- **Too much guidance.** The picture follows the words exactly and looks like plastic.
- **Judging from three good examples.** Look at a hundred pictures that nobody has selected. How to compare painters fairly is the subject of the [next lesson](#/learn/evaluating-generated-content).
- **Real people.** Never make pictures of real persons without their consent, and always say that a picture is generated.

## Try it yourself

```exercise
{"id":"mix","level":1,"q":"A point of a picture has the value 0.8, the noise for it is −0.4. What is the mixture at $t = 0.3$?","answer":0.44,"tolerance":0.001,"slips":[{"value":-0.04,"say":"You swapped the shares. At $t = 0.3$, only 30% is noise."},{"value":0.68,"say":"Mind the minus sign of the noise."}],"hints":["$0.7 \\times 0.8 + 0.3 \\times (-0.4)$"],"solution":["$0.56 - 0.12 = 0.44$"]}
```

```exercise
{"id":"guide","level":2,"q":"Without a wish, the network answers 0.5 for one point. With the wish “7”, it answers 0.9. Which direction do you use with guidance 3?","answer":1.7,"tolerance":0.001,"slips":[{"value":2.7,"say":"Not three times the answer, but three times the *difference*."},{"value":1.2,"say":"Add the difference to the answer without the wish."}],"hints":["The difference is 0.4.","$0.5 + 3 \\times 0.4$"],"solution":["$0.5 + 1.2 = 1.7$. Larger than both answers: that is the exaggeration."]}
```

```exercise
{"id":"steps-back","level":3,"q":"You paint a single number in 4 steps, starting from the noise 1.0. The network answers one after another: 2.0, 1.6, 1.2 and 1.2. Which value do you get?","answer":-0.5,"tolerance":0.001,"slips":[{"value":2.5,"say":"The steps are subtracted, not added."},{"value":-5,"say":"Every step has only the length $1/4$."}],"hints":["Together the answers are 6.0.","Each is divided by $N = 4$."],"solution":["$1.0 - (2.0 + 1.6 + 1.2 + 1.2) / 4 = 1.0 - 1.5 = -0.5$"]}
```

**A larger challenge.** Hide all sevens during the training of the painter and wish for a 7 anyway (its row in the table of digits stays random). What does it paint? Then give it a mixture of two wishes, half a 3 and half an 8, by averaging their arrows. Can you explain the result?

## Check your understanding

```quiz
[
 {"id":"q1","q":"What does the network of a diffusion model learn?","options":[
  {"t":"Which pictures belong to which words","why":"That is the task of CLIP. It can help, but it does not paint."},
  {"t":"To find the way back from a noisy picture to a clean one","ok":true,"why":"Repairing is easier than inventing. Many small repairs become an invention."},
  {"t":"To store pictures in a small space","why":"That is done by the autoencoder that comes before and after."}]},
 {"id":"q2","q":"Pictures painted in one single step look blurred. Why?","options":[
  {"t":"The network guesses the average of all pictures that are still possible","ok":true,"why":"From pure noise, everything is still possible. Small steps narrow it down."},
  {"t":"The noise was too weak","why":"At the start it is always pure noise."},
  {"t":"The computer calculates too imprecisely","why":"More exact numbers would give the same average."}]},
 {"id":"q3","q":"You raise the guidance from 2 to 8. What do you expect?","options":[
  {"t":"Digits that look more like real ones","why":"The opposite. In our table, the distance to the nearest real digit grows from 2.0 to 2.8."},
  {"t":"The painting takes four times as long","why":"The network is still asked twice for each step."},
  {"t":"Pictures that fit the wish very clearly, but look exaggerated","ok":true,"why":"Clearer, less natural. In the laboratory, the distance to real digits nearly tripled."}]}
]
```

## Summary

- Mix real pictures with noise and train a network to find the way back.
- Paint by starting with pure noise and taking many small steps.
- Guidance exaggerates the wish: clearer, but less natural.
- Large models do the same with compressed pictures, sentences and transformers.

## Further reading

- Ho, Jain and Abbeel, [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239) (2020): the paper that started the wave
- Lipman and others, [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747) (2022): the straight line from noise to picture
- Lilian Weng, [What are diffusion models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): all the formulas in one place
