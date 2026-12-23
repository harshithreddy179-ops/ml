## What are we learning?

Everything around the training loop that separates an exercise from real work: stopping at the right moment, saving a model so that you can go on tomorrow, and using a graphics card.

After this lesson you can:

- stop a training run before it starts to memorise,
- save a [[checkpoint]] and continue from it as if nothing had happened,
- move a model and its data to a [[gpu|graphics card]],
- estimate whether a model fits into memory.

## Why does it matter?

Free notebooks disconnect. Laptops go to sleep. Training runs take hours, and the best version of your model is often not the last one. People who save and stop properly lose minutes. The others lose days, and sometimes they never notice that they published the wrong weights.

## The idea in plain words

**Stop in time.** The loss on the training data nearly always keeps falling. The loss on data that you hold back falls, turns, and rises again: from there on the network learns its examples by heart. So watch the second one. Every time it reaches a new best, save the weights. If there has been no new best for a while, stop and go back. “A while” is called the **patience**, and the method is called **[[early-stopping|early stopping]]**.

**Save everything you need to go on.** That is more than the weights. Adam remembers averages for every single weight. If you save only the model, the optimizer wakes up with amnesia.

**Move to a faster place.** A processor (CPU) has a few very clever cores. A graphics card (GPU) has thousands of simple ones that all do the same thing at the same time, and a matrix product is exactly that kind of work.

::: analogy Climbing with a rope
A climber puts a hook into the wall every few metres. If they slip, they fall back to the last hook and not to the ground. A checkpoint is a hook. And if a storm is coming, the best plan is to go back to the last good place, not to climb on.
:::

## See it happen

Three real training runs. In two of them, some of the training pictures carry a wrong label, as in most real collections. Decide on your patience, train, and only then open the sealed test.

@lab stopping

1. Choose **156 of 600** and **Train to the very end**. How far does the blue line fall, and what does the test say?
2. Now train with a patience of 5. How many points did you win?
3. With clean labels the whole effort hardly matters. Why?

## The mathematics

**How much memory does a model need?** Count the numbers and multiply by their size:

$$
\text{memory} = \text{numbers} \times \text{bytes per number}
$$

::: symbols
$\text{numbers}$ | the number of weights and biases | for example 25 million in ResNet-50, a well-known network for pictures
$\text{bytes per number}$ | bytes for each of them | 4 for `float32`, 2 for `float16` or `bfloat16`, 1 for `int8`
:::

That is enough for *using* a model. **Training** needs more: the gradient has one number for each weight, and Adam keeps two more:

$$
\text{training with Adam} \approx 4 \times \text{weights} + \text{activations}
$$

::: symbols
$4 \times$ | four times | the weights, their gradients, and Adam's two running averages
$\text{activations}$ | the values inside the network | they are kept for the way back, and they grow with the batch size
:::

So if you see “out of memory”, the first cure is a **smaller batch**. The second is **mixed precision**: do most of the calculation with 2-byte numbers. PyTorch does it with one line, `with torch.autocast("cuda", dtype=torch.bfloat16):`.

**Early stopping** in one formula: keep the epoch

$$
e^* = \arg\min_{e}\, L_{\text{held back}}(e)
$$

::: symbols
$L_{\text{held back}}(e)$ | the loss on the held-back data after epoch e | the validation loss
$\arg\min_e$ | the e that makes it smallest | not the smallest loss itself, but the epoch where it happened
$e^*$ | e star | the epoch whose weights you keep
:::

::: check You used the validation loss to choose the best of 100 epochs. May you now report that validation loss as the quality of your model?
Better not. You picked the luckiest of a hundred measurements, so it looks a little better than the truth. Report the result on a test set that played no part in any decision.
:::

## A worked example

A network has 10 million weights. You store them as `float32`.

- The file on disk: $10\,000\,000 \times 4 = 40$ MB.
- To train it with Adam: about $4 \times 40 = 160$ MB, plus the activations.
- Suppose a batch of 64 pictures needs 3 GB for activations. Then a batch of 32 needs about 1.5 GB. The 160 MB stay the same.

For most networks that work with pictures the activations are the large part, not the weights. For large language models it is the other way round.

## Build it from scratch

Early stopping needs no library. We train on 600 digits, and about a quarter of them carry a careless label.

```python Stop in time
import torch
from sklearn.datasets import load_digits
from torch import nn

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
torch.manual_seed(0)
rows = torch.randperm(len(X))
train, held_back, test = rows[:600], rows[600:1000], rows[1000:]
labels = y.clone()
careless = train[torch.rand(len(train)) < 0.3]
labels[careless] = torch.randint(0, 10, (len(careless),))
print("wrong labels:", (labels != y).sum().item(), "of", len(train))

def run(patience, epochs=150):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best, kept = float("inf"), 0
    for epoch in range(1, epochs + 1):
        for batch in train[torch.randperm(len(train))].split(32):
            loss = loss_function(model(X[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            now = loss_function(model(X[held_back]), y[held_back]).item()
        if now < best:
            best, kept = now, epoch
            torch.save(model.state_dict(), "best.pt")
        elif patience and epoch - kept >= patience:
            model.load_state_dict(torch.load("best.pt", weights_only=True))
            print(f"stopped after epoch {epoch}, went back to epoch {kept}")
            break
    with torch.no_grad():
        right = (model(X[test]).argmax(dim=1) == y[test]).float().mean()
    print(f"patience {patience}: {right:.1%} of the test pictures")

run(patience=None)
run(patience=10)
```

```output
wrong labels: 152 of 600
patience None: 75.0% of the test pictures
stopped after epoch 46, went back to epoch 36
patience 10: 88.0% of the test pictures
```

::: lines
rows = … train, held_back, test = | Three separate groups: to learn from, to decide with, and to judge at the end
careless = … labels[careless] = | Three in ten training pictures get a random label. Now and then it is the right one by luck
if now < best … torch.save | A new best: remember the epoch and save the weights to a file
elif patience and epoch - kept | Too long without a new best: load the saved weights and leave the loop
model.state_dict() | A dictionary with every weight table under its name
weights_only=True | Only read numbers from the file. A model file from a stranger could otherwise run code on your computer
:::

## The same thing with a library

Now the pause button. We train for six epochs in one go. Then we train for three, save, throw everything away, load, and train for three more.

```python Save, forget, go on
import torch
from sklearn.datasets import load_digits
from torch import nn

if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()
else:
    device = torch.device("cpu")
X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)

def build():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10)).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=0.01)

def train(model, optimizer, epochs):
    for epoch in epochs:
        mix = torch.Generator().manual_seed(epoch)
        for batch in torch.randperm(len(X), generator=mix).split(64):
            pictures, labels = X[batch].to(device), y[batch].to(device)
            loss = nn.functional.cross_entropy(model(pictures), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return round(loss.item(), 5)

model, optimizer = build()
print("without a break:      ", train(model, optimizer, range(6)))

model, optimizer = build()
train(model, optimizer, range(3))
torch.save({"epoch": 3, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, "pause.pt")

for forget in [False, True]:
    model, optimizer = build()
    saved = torch.load("pause.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    if not forget:
        optimizer.load_state_dict(saved["optimizer"])
    loss = train(model, optimizer, range(saved["epoch"], 6))
    print("optimizer forgotten:  " if forget else "with a break:         ", loss)
```

```output
without a break:       0.12509
with a break:          0.12509
optimizer forgotten:   0.11778
```

::: lines
if torch.accelerator.is_available() … device = torch.device("cpu") | Take a graphics card if there is one, whatever its make. Otherwise use the processor
model = … .to(device) | Move the model once
mix = torch.Generator() | Shuffle every epoch in its own fixed way, so that a break changes nothing
pictures, labels = | Move every batch as well. Model and data must be in the same place
torch.save({ | The whole state in one file: where we were, the model, and the memory of the optimizer
map_location=device | A file saved on a graphics card can also be opened without one
:::

With the full checkpoint, the run after the break is *identical*, to the last digit. Without the memory of the optimizer it is a different run. In this small example the difference is harmless. In a long training it shows as a sudden jump in the loss.

**When is a graphics card worth it?** Moving data to it takes time. For a small network like this one the processor is just as fast. For pictures and text the card is often ten times faster, or more. Google Colab and Kaggle lend you one for free, with limits.

## Common mistakes

::: mistake “Expected all tensors to be on the same device”
The model is on the card and the batch is not, or the other way round. Search for the tensor that you forgot to move with `.to(device)`.
:::

- **Saving only at the very end.** Save whenever there is a new best, and every epoch if an epoch takes long.
- **Loading model files from strangers without `weights_only=True`.** It has been the standard since PyTorch 2.6. Do not switch it off for files that you do not trust.
- **Patience of 1.** The validation loss trembles. One bad epoch means nothing.
- **Starting the big run first.** Before you train for hours, let the network learn *one single batch* by heart. If the loss does not go to zero, there is a bug, and you found it in a minute.

## Try it yourself

```exercise
{"id":"file","level":1,"q":"A model has 25 million weights, stored as float32 with 4 bytes each. How many megabytes is the file? (1 MB = 1,000,000 bytes)","answer":100,"tolerance":0.5,"slips":[{"value":25,"say":"Each weight takes 4 bytes, not 1."},{"value":400,"say":"That is what training with Adam needs. The file holds only the weights."}],"hints":["$25\\,000\\,000 \\times 4$ bytes"],"solution":["$25$ million $\\times 4 = 100$ million bytes, which is 100 MB."]}
```

```exercise
{"id":"patience","level":2,"q":"The validation losses are 0.9, 0.6, 0.5, 0.52, 0.49, 0.51, 0.53, 0.55, 0.47. The patience is 3: stop as soon as three epochs in a row have brought no new best. After which epoch does the training stop?","answer":8,"tolerance":0.1,"slips":[{"value":5,"say":"That is the epoch whose weights are kept, not the one after which we stop."},{"value":9,"say":"Epoch 9 would have been better, but the training never gets there."},{"value":6,"say":"After epoch 6 only one epoch has passed without a new best."}],"hints":["New bests are at epochs 1, 2, 3 and 5.","Count from epoch 5: the epochs 6, 7 and 8 are worse than 0.49."],"solution":["The best is 0.49 at epoch 5. Epochs 6, 7 and 8 bring no new best.","So it stops after epoch 8 and goes back to epoch 5. It never sees the 0.47 of epoch 9: that is the price of a small patience."]}
```

```exercise
{"id":"batch","level":3,"q":"Training with a batch of 64 needs 200 MB for weights, gradients and Adam, plus 12,800 MB for activations. Your card has 8,000 MB. What is the largest batch size that fits, if it must be a power of two?","answer":32,"tolerance":0.1,"slips":[{"value":39,"say":"39 pictures would fit, but it must be a power of two."},{"value":16,"say":"16 fits, but so does a larger one."},{"value":64,"say":"That needs 13,000 MB."}],"hints":["One picture needs $12800/64 = 200$ MB of activations.","There is room for $(8000-200)/200 = 39$ pictures."],"solution":["Each picture costs $12800/64 = 200$ MB, so at most $7800/200 = 39$ pictures fit.","The largest power of two below that is 32. It needs $200 + 6400 = 6600$ MB."]}
```

**A larger challenge.** In the notebook, test the advice about one single batch. Take 32 pictures and train until the loss is below 0.001. Then build a bug into the loop, for example a missing `zero_grad()` or labels that are shifted by one row, and find out which bugs this test catches and which it does not.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What belongs in a checkpoint if you want to continue the training later?","options":[
  {"t":"The weights, the state of the optimizer, and the epoch","ok":true,"why":"Adam keeps two numbers for every weight. Without them the run continues differently."},
  {"t":"Only the weights","why":"Enough for predictions, but the optimizer would start with empty memory."},
  {"t":"The training data","why":"It is already on your disk. The checkpoint only needs what changes."}]},
 {"id":"q2","q":"Your program stops with “out of memory” in the middle of the first batch. What do you try first?","options":[
  {"t":"Fewer epochs","why":"The memory is needed for one batch. The number of epochs plays no part."},
  {"t":"A smaller learning rate","why":"It changes the size of the steps, not the size of the tensors."},
  {"t":"A smaller batch","ok":true,"why":"The activations shrink with the batch size, and they are usually the largest part."}]},
 {"id":"q3","q":"In a run with wrong labels, the training loss falls to almost zero. What does that mean?","options":[
  {"t":"The network understood the digits perfectly","why":"It cannot understand a label that was drawn at random. It can only memorise it."},
  {"t":"It learned the wrong labels by heart as well","ok":true,"why":"That is why the test result gets worse while the training loss looks wonderful."},
  {"t":"The labels were not so wrong after all","why":"About a quarter of them were."}]}
]
```

## Summary

- Watch the loss on held-back data, keep the best weights, stop when patience runs out.
- A checkpoint holds the model, the optimizer and the epoch.
- Model and data must be on the same device.
- Training with Adam needs about four times the weights, plus activations that grow with the batch.

## Further reading

- [PyTorch: Saving and loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [PyTorch: Performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [PyTorch: torch.accelerator](https://docs.pytorch.org/docs/stable/accelerator.html)
