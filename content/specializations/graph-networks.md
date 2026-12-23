## What are we learning?

How a network learns from connections: friendships, streets, molecules, links between pages.

After this lesson you can:

- describe a problem as a graph of points and lines,
- calculate one round of message passing by hand,
- explain why too many rounds make everybody the same,
- decide whether a graph network is worth it.

## Why does it matter?

A picture is a grid, a text is a row. But many things are neither. A molecule consists of atoms that are bound to some others. A person has friends. An account sends money to other accounts. If you put such data into a table, you lose the most interesting part: who belongs to whom. Graph networks work with the connections themselves. They help to find new medicines, estimate arrival times on road maps, and uncover groups of fraudsters who look quite harmless one by one.

## The idea in plain words

A [[graph|graph]] consists of points (nodes) and lines between them (edges). Each point has some numbers of its own. Now all points do the same thing, at the same time: **listen to the neighbours, mix what you hear with your own opinion, and pass it through a small layer with learned weights.** This is one round of [[message-passing|message passing]].

After one round, you know something about your friends. After two rounds, also about the friends of your friends, since they have told your friends. With each round, you see one step further. This is a [[graph-neural-network|graph neural network]], GNN for short.

::: analogy Gossip on a Monday
On Monday morning, everybody knows only their own news. At the first break, all talk to their direct colleagues. At the second break, you already hear things from people whom you have never met. After twenty breaks, everybody in the building tells the same story. Then you can no longer learn anything about a single person from what they say.
:::

## See it happen

@lab club

1. Two leaders of a karate club have fallen out, and each of the 34 members has to choose a side. Only the leaders are known. Listen once, twice, five times. When does everybody have an opinion?
2. Which member ends up on the wrong side? Look at their friendships.
3. Listen very often. What happens to the opinions?

## The mathematics

One layer of a [[graph-convolution|graph convolution]] (Kipf and Welling, 2016) in the language of matrices, and for a single point:

$$
H' = \sigma\!\left( S H W \right), \qquad
h'_i = \sigma\Big( \sum_{j \in N(i) \cup \{i\}} \frac{1}{\sqrt{d_i d_j}} \, h_j W \Big)
$$

::: symbols
$h_j$ | h j | the numbers of point j before the round, one row of H
$N(i)$ | N of i | all neighbours of point i. The point itself is added, so that it does not forget itself
$d_i$ | d i | the number of neighbours of i, plus one for itself
$W$ | W | the learned weights, the same for all points
$S$ | S | the matrix with the entries one over root of d i d j, wherever there is a line
$\sigma$ | sigma | an activation function, for example tanh
:::

The weights $W$ are the same for everybody, just as a [convolution](#/learn/convolution) uses the same filter at every place in a picture. In fact, a picture is a graph in which each pixel knows its neighbours. The factor under the line makes sure that a person with a thousand friends does not drown out everybody else.

::: check A network has three rounds. How far away can something be so that it still has an influence on a point?
Three steps along the lines. The friend of a friend of a friend. This is the counterpart of the receptive field in a network for pictures.
:::

## A worked example

Three people in a row: A knows B, B knows A and C, C knows B. Opinions: A = 1, B = 0, C = −2. No weights, only listening. With itself, $d_A = 2$, $d_B = 3$, $d_C = 2$.

- The new A: $\frac{1}{2} \cdot 1 + \frac{1}{\sqrt{6}} \cdot 0 = 0.50$
- The new B: $\frac{1}{\sqrt 6} \cdot 1 + \frac13 \cdot 0 + \frac{1}{\sqrt 6} \cdot (-2) = -0.41$
- The new C: $\frac{1}{2} \cdot (-2) + 0 = -1.00$

B had no opinion. Now it leans towards C, who speaks louder. In the next round, A hears of C for the first time, through B.

## Build it from scratch

A famous small dataset: 34 members of a karate club, 78 friendships, recorded by the anthropologist Wayne Zachary in the 1970s. The club really broke in two. We tell the network only which side the two leaders are on.

```python A graph network with NumPy
import networkx as nx
import numpy as np

club = nx.karate_club_graph()                          # 34 members, 78 friendships
n = len(club)
side = np.array([club.nodes[i]["club"] == "Officer" for i in range(n)], dtype=int)

A = nx.to_numpy_array(club, weight=None) + np.eye(n)   # everybody also hears themselves
degree = A.sum(1)
S = A / np.sqrt(np.outer(degree, degree))              # popular people speak more quietly

rng = np.random.default_rng(0)
W1, W2 = rng.normal(0, 0.3, (n, 8)), rng.normal(0, 0.3, (8, 2))
known = [0, 33]                                        # only the two leaders have a label
goal = np.eye(2)[side]

def forward():
    H = np.tanh(S @ W1)                                # round 1: listen to the neighbours
    Z = S @ H @ W2                                     # round 2: and to their neighbours
    P = np.exp(Z - Z.max(1, keepdims=True))
    return H, P / P.sum(1, keepdims=True)

for round_ in range(201):
    H, P = forward()
    if round_ in (0, 10, 50, 200):
        print(f"round {round_:3}: {(P.argmax(1) == side).sum()} of 34 members on the right side")
    error = np.zeros((n, 2))
    error[known] = (P - goal)[known] / 2
    back = S.T @ error
    W1 -= 0.5 * S.T @ (back @ W2.T * (1 - H**2))
    W2 -= 0.5 * H.T @ back
print("wrong:", np.flatnonzero(P.argmax(1) != side).tolist())
```

```output
round   0: 18 of 34 members on the right side
round  10: 31 of 34 members on the right side
round  50: 33 of 34 members on the right side
round 200: 33 of 34 members on the right side
wrong: [8]
```

::: lines
A = nx.to_numpy_array(club, weight=None) + np.eye(n) | A table of who knows whom. np.eye adds that everybody also hears themselves
S = A / np.sqrt(np.outer(degree, degree)) | Every entry is divided by the root of both numbers of friends
W1, W2 = rng.normal(0, 0.3, (n, 8)), rng.normal(0, 0.3, (8, 2)) | Start weights. The members have no features of their own, so each one begins with a name tag
H = np.tanh(S @ W1) | Round 1
Z = S @ H @ W2 | Round 2: once more over the lines, then two numbers for the two sides
error[known] = (P - goal)[known] / 2 | Only the two leaders teach. All others have no label
back = S.T @ error | On the way back, the error travels along the same lines
:::

With two known labels, 33 of 34 members end up on the right side. An ordinary network could not do this: without the friendships, it would know nothing at all about the other 32. The one mistake is number 8 (we count from 0), a person with friends on both sides.

## The same thing with a library

PyTorch Geometric is the most widespread library for graphs. In its version of this club, there are four groups, and one label is known for each.

```python With PyTorch Geometric
import torch
from torch_geometric.datasets import KarateClub
from torch_geometric.nn import GCNConv

torch.manual_seed(0)
club = KarateClub()[0]
print(club)

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = GCNConv(34, 16)
        self.second = GCNConv(16, 4)

    def forward(self, x, edges):
        return self.second(self.first(x, edges).tanh(), edges)

net = Net()
optimizer = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
for _ in range(200):
    out = net(club.x, club.edge_index)
    loss = torch.nn.functional.cross_entropy(out[club.train_mask], club.y[club.train_mask])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
right = (net(club.x, club.edge_index).argmax(1) == club.y)[~club.train_mask]
print(f"{int(club.train_mask.sum())} labels known, {right.sum()} of {len(right)} others right")
```

```output
Data(x=[34, 34], edge_index=[2, 156], y=[34], train_mask=[34])
4 labels known, 23 of 30 others right
```

::: lines
club = KarateClub()[0] | x: the numbers of each point. edge_index: the list of lines, each in both directions, so 156
self.first = GCNConv(34, 16) | One round of listening, from 34 numbers to 16
out = net(club.x, club.edge_index) | A graph network needs both: the numbers and the lines
cross_entropy(out[club.train_mask], club.y[club.train_mask]) | Only the four known members count in the loss
:::

23 of 30 with four examples. For four groups, guessing would give seven or eight.

Where graph networks are at home:

| Points | Lines | Question |
|---|---|---|
| Atoms | Bonds | Is this molecule poisonous? |
| Crossings | Streets | How long will I need? |
| Accounts | Payments | Which group works together? |
| Customers and goods | Purchases | What might they like? |

## Common mistakes

::: mistake Many layers, because it works for pictures
After ten rounds, everybody has heard from everybody, and all points have nearly the same numbers. This is called [[oversmoothing|oversmoothing]]. Two or three rounds are usual. Try it in the laboratory.
:::

- **Forgetting the simple rival.** Use the ordinary features plus “number of neighbours” and “mean of the neighbours” in gradient boosting. Often this is just as good.
- **Splitting at random.** Neighbours of test points are in the training. Decide first what you want to know: new points in the old graph, or a completely new graph?
- **Assuming that friends are alike.** In a graph of buyers and sellers, neighbours are *different*. Simple averaging then blurs exactly what matters.

## Try it yourself

```exercise
{"id":"mean","level":1,"q":"A point has the value 4. Its three neighbours have 1, 3 and 8. In a simplified round, everybody takes the plain mean of themselves and all neighbours. What is the new value?","answer":4,"tolerance":0.01,"slips":[{"value":5.33,"say":"You divided the sum by 3. There are four numbers, the point itself counts as well."}],"hints":["$(4 + 1 + 3 + 8) / 4$"],"solution":["$16 / 4 = 4$. The value stays the same by accident, although the neighbours are very different."]}
```

```exercise
{"id":"reach","level":2,"q":"In a network, everybody has exactly 10 friends, and nobody shares friends (no circles). How many other people can influence one person after two rounds?","answer":100,"tolerance":0.5,"slips":[{"value":20,"say":"Each friend has 9 further friends, not one."},{"value":110,"say":"One of the ten friends of each friend is the person themselves, so 9 new ones."}],"hints":["Friends: 10. Each of them brings 9 new people."],"solution":["$10 + 10 \\times 9 = 100$. After three rounds, it would be 910. In real networks, this is why people draw only a few neighbours by chance."]}
```

```exercise
{"id":"weight","level":3,"q":"Point i has 3 neighbours, and point j has 26 neighbours. With which factor does i hear the message of j? (Remember that both count themselves, too.) Three decimal places.","answer":0.096,"tolerance":0.001,"slips":[{"value":0.113,"say":"Add one to both numbers: 4 and 27."},{"value":0.25,"say":"That is how i would hear itself."}],"hints":["$d_i = 4$ and $d_j = 27$","$1 / \\sqrt{4 \\times 27}$"],"solution":["$1 / \\sqrt{108} = 0.096$. A star with many friends speaks quietly to each single one."]}
```

**A larger challenge.** In the first program, use three, five and ten rounds of listening before the last layer. When does the number of correct members fall, and why?

## Check your understanding

```quiz
[
 {"id":"q1","q":"How could the network place 32 members without any label?","options":[
  {"t":"It guessed well","why":"33 of 34 cannot be explained by luck."},
  {"t":"It used the lines: the opinions of the two leaders travelled along the friendships","ok":true,"why":"People mostly went with their friends. The structure itself carries the answer."},
  {"t":"It knew the members from another dataset","why":"There was no other data."}]},
 {"id":"q2","q":"Why are the weights W the same for all points?","options":[
  {"t":"So that the network also works for a graph of another size","ok":true,"why":"Just as a filter fits a picture of any size. It learns how to listen, not what each point is like."},
  {"t":"Because there is no memory for more","why":"It saves memory, but the reason is another one."},
  {"t":"Because all points have the same number of neighbours","why":"They do not. That is what the factor is for."}]},
 {"id":"q3","q":"With twelve layers, all points get nearly the same numbers. What is going on?","options":[
  {"t":"The learning rate is too large","why":"It would show in a jumping loss, not in equal numbers."},
  {"t":"The graph has too few points","why":"It also happens in large graphs."},
  {"t":"Oversmoothing: everybody has heard from everybody","ok":true,"why":"Each round is an average. After many averages, no differences remain."}]}
]
```

## Summary

- A graph consists of points and lines. Many things in the world are graphs.
- In each round, a point mixes its own numbers with those of its neighbours. The weights are shared.
- Few labels can be enough, because knowledge travels along the lines.
- Two or three rounds are usual. After too many, everybody is the same.

## Further reading

- Sanchez-Lengeling and others, [A gentle introduction to graph neural networks](https://distill.pub/2021/gnn-intro/) (2021): wonderful interactive pictures
- Kipf and Welling, [Semi-supervised classification with graph convolutional networks](https://arxiv.org/abs/1609.02907) (2016): the paper of the formula
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/): the documentation, with many small examples
