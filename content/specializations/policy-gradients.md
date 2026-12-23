## What are we learning?

How a program can learn a behaviour directly: do more of what went well, and less of what went badly.

After this lesson you can:

- explain the difference between learning values and learning a policy,
- calculate one step of the method REINFORCE by hand,
- say why you should compare with an expected result, and not with zero,
- recognise the same idea in the training of language models.

## Why does it matter?

In the last lesson, a table told the learner how much each action is worth. But what if there are infinitely many actions, such as the angle of a joint, or the next word of an answer? Then it is easier to learn the behaviour itself. This family of methods makes robots walk, and it is used to improve language models with the judgements of people, or by checking whether the answer to a sum was right.

## The idea in plain words

A **[[policy|policy]]** is a rule that gives each action a chance: “push to the right with 70%”. At first, all chances are about equal. Now play a whole game by these chances, and look at how it went. If it went better than usual, make **all actions of this game** a little more likely. If it went worse, make them a little less likely. Then play the next game.

This is unfair in the single case. In a good game there were also bad moves, and they get praised, too. But over thousands of games it evens out: good moves appear more often in good games. This is called a [[policy-gradient|policy gradient]].

::: analogy A football team without a coach
After each match, the players only know the result. After a victory, they try to play a bit more like today. After a defeat, a bit less. Some mistakes are praised along with it, and some good passes are blamed. After one match, you have learned nearly nothing. After a whole season, the team plays differently. And a team that always wins should not be happy with a narrow victory: what counts is whether it was better than **expected**.
:::

## See it happen

@lab pole

1. Play yourself first. How many steps do you manage?
2. Let it practise 200 games, and look at its four weights. Which one is the largest, and what does it stand for?
3. Watch the curve. Why does it go down again and again, even late?

## The mathematics

The policy $\pi$ has weights $w$. After a game, they are changed like this. The method is called [[reinforce|REINFORCE]] (Ronald Williams, 1992):

$$
w \leftarrow w + \eta \sum_{t} \big( G_t - b \big) \, \nabla_w \ln \pi(a_t \mid s_t)
$$

::: symbols
$\pi(a_t \mid s_t)$ | pi of a t given s t | the chance that the policy gave to the action that it took
$\nabla_w \ln \pi$ | gradient of the logarithm of pi | in which direction do the weights have to move so that this action becomes more likely?
$G_t$ | G t | all the reward that came **after** this step
$b$ | b | what was expected, the baseline
$\eta$ | eta | the learning rate
:::

If $G_t - b$ is positive, the action becomes more likely. If it is negative, less likely. That is all.

For a choice between left and right with $\pi(\text{right}) = p$, the direction is especially simple: $(1 - p)$ times the state if it went right, and $-p$ times the state if it went left. So an action that was already certain changes nearly nothing. A surprising one changes a lot.

::: check Each step gives +1, so every game has a positive result. What happens without the baseline b?
Then **everything** is praised, even the worst game, only a little less. The learning still goes in the right direction on average, but it trembles much more, and needs many more games.
:::

## A worked example

The state is a single number, $s = 2$ (the pole leans to the right). The weight is $w = 0$, so $p = \frac{1}{1 + e^{-w s}} = 0.5$. The learner pushes to the right. After that, 30 more steps follow. On average, 20 were expected.

1. Better than expected: $30 - 20 = 10$.
2. The direction: $(1 - 0.5) \times 2 = 1$.
3. With $\eta = 0.05$, the weight grows by $0.05 \times 10 \times 1 = 0.5$.
4. The new chance to push to the right in this state: $\frac{1}{1 + e^{-1}} = 0.73$.

One good experience has turned 50% into 73%. If the game had ended after 5 steps, it would have been $-15$, and the chance would have dropped to 18%.

## Build it from scratch

The well-known task: a pole stands on a cart. You may push the cart to the left or to the right, 50 times per second. How long does the pole stand? After 500 steps, the game is won.

```python Balancing with four weights
import numpy as np

rng = np.random.default_rng(1)

def balance(weights, explore=True, limit=500):
    """A pole on a cart. Returns what was seen, what was done, and how long it stood."""
    x, v, angle, spin = rng.uniform(-0.05, 0.05, 4)
    seen, done = [], []
    while len(seen) < limit and abs(x) < 2.4 and abs(angle) < 0.21:
        state = np.array([x, v, angle, spin])
        p = 1 / (1 + np.exp(-weights @ state))      # chance of pushing to the right
        right = rng.random() < p if explore else p > 0.5
        seen.append(state)
        done.append(right - p)                      # how surprising was the choice?
        force = 10 if right else -10
        push = (force + 0.05 * spin**2 * np.sin(angle)) / 1.1
        turn = (9.8 * np.sin(angle) - np.cos(angle) * push) / (
            0.5 * (4 / 3 - 0.1 * np.cos(angle) ** 2 / 1.1))
        x, v = x + 0.02 * v, v + 0.02 * (push - 0.05 * turn * np.cos(angle) / 1.1)
        angle, spin = angle + 0.02 * spin, spin + 0.02 * turn
    return np.array(seen), np.array(done), len(seen)

weights = np.zeros(4)
for batch in range(1, 41):
    runs = [balance(weights) for _ in range(20)]
    future = [np.arange(n, 0, -1.0) for _, _, n in runs]    # steps that still followed
    everything = np.concatenate(future)
    slope = sum(((f - everything.mean()) / everything.std() * d) @ s
                for (s, d, _), f in zip(runs, future)) / len(everything)
    weights += 40 * slope
    if batch in (1, 5, 10, 20, 40):
        print(f"after {20 * batch:3} attempts: {np.mean([n for *_, n in runs]):4.0f} steps")
print("weights:", weights.round(2))
print("without luck:", [balance(weights, explore=False)[2] for _ in range(5)])
```

```output
after  20 attempts:   25 steps
after 100 attempts:   79 steps
after 200 attempts:  118 steps
after 400 attempts:  318 steps
after 800 attempts:  330 steps
weights: [-0.26  1.28  2.84  5.87]
without luck: [500, 500, 500, 500, 500]
```

::: lines
p = 1 / (1 + np.exp(-weights @ state)) | The policy: a weighted sum of place, speed, angle and turning speed, squeezed between 0 and 1. It is logistic regression again
right = rng.random() < p if explore else p > 0.5 | While learning, a coin with this chance decides. So trying things is built in
done.append(right - p) | 1 − p if it went right, −p if it went left. This is the direction from above
future = [np.arange(n, 0, -1.0) for _, _, n in runs] | How many steps still came after each step: n, n − 1, … 1
(f - everything.mean()) / everything.std() | Better or worse than usual? The mean of all steps is our baseline
weights += 40 * slope | Uphill, since we want more reward and not less error
:::

Four numbers are enough. The largest one belongs to the turning speed: whoever sees the pole *beginning* to fall can still react. And look at the last line: while practising, it reaches about 330 steps, because it still tosses coins. If it always takes the more likely action, it stands to the end each time.

## The same thing with a library

With PyTorch and a small network, and with a cleverer baseline. A second network, the **critic**, learns how well things usually go from each state. The first one, the actor, is judged by how much better it was. This pair is called [[actor-critic|actor-critic]].

```python Actor and critic
import gymnasium as gym
import torch
from torch import nn

torch.manual_seed(0)
world = gym.make("CartPole-v1")
player = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
critic = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
optimizer = torch.optim.Adam([*player.parameters(), *critic.parameters()], lr=0.01)

lengths = []
for episode in range(400):
    state, _ = world.reset(seed=episode)
    states, actions, done = [], [], False
    while not done:
        states.append(torch.tensor(state))
        with torch.no_grad():
            action = torch.distributions.Categorical(logits=player(states[-1])).sample()
        actions.append(action)
        state, _, ended, stopped, _ = world.step(action.item())
        done = ended or stopped
    n = len(states)
    lengths.append(n)
    future, total = torch.zeros(n), 0.0
    for t in reversed(range(n)):
        total = 1 + 0.99 * total
        future[t] = total
    S, A = torch.stack(states), torch.stack(actions)
    expected = critic(S).squeeze(1)
    better = (future - expected).detach()                  # better than expected?
    chosen = torch.distributions.Categorical(logits=player(S)).log_prob(A)
    loss = -(chosen * better / 50).mean() + ((future - expected) / 50).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

for start in range(0, 400, 80):
    print(f"attempts {start + 1:3} to {start + 80:3}: {sum(lengths[start:start + 80]) / 80:4.0f} steps")
```

```output
attempts   1 to  80:   86 steps
attempts  81 to 160:  249 steps
attempts 161 to 240:  459 steps
attempts 241 to 320:  487 steps
attempts 321 to 400:  480 steps
```

::: lines
action = torch.distributions.Categorical(logits=player(states[-1])).sample() | Draw an action by the chances of the actor
total = 1 + 0.99 * total | From the end to the beginning: the reward of this step plus the discounted rest
better = (future - expected).detach() | Better than the critic expected? detach: this number may not teach the critic through the back door
loss = -(chosen * better / 50).mean() + ((future - expected) / 50).pow(2).mean() | Left: the actor. Minus, because PyTorch makes losses small. Right: the critic learns to guess better
:::

In practice, people use a careful relative, PPO. It forbids the policy to change too much in one step, since a single bad step can destroy everything that was learned. You find it ready-made in the free library Stable-Baselines3.

And the language models? A policy that chooses the next word, a game that is one whole answer, and a reward at the end: a judgement by people (or by a model that imitates them), or simply “the result was correct”. You met this in [instruction tuning](#/learn/instruction-tuning).

## Common mistakes

::: mistake Believing in one good run
These methods depend enormously on chance. The same program with another seed can learn twice as fast, or not at all. Never show one curve. Show at least five, and their spread. The lesson on [designing experiments](#/learn/designing-experiments) was written for you.
:::

- **Too large a step.** If the policy becomes bad, it plays bad games, and learns from bad games. It rarely finds its way back.
- **Giving all rewards to all actions.** An action can only be responsible for what comes **after** it.
- **Tinkering with the reward until it works.** Then you have learned to solve the task yourself. Change it rarely, and write down each change.

## Try it yourself

```exercise
{"id":"togo","level":1,"q":"A game gives the rewards 1, 0, 2, 5 in four steps. How large is the reward from the second step to the end (no discount)?","answer":7,"tolerance":0.01,"slips":[{"value":8,"say":"The first step is over. The second action cannot be responsible for it."},{"value":5,"say":"All later steps count, not only the last one."}],"hints":["$0 + 2 + 5$"],"solution":["$0 + 2 + 5 = 7$."]}
```

```exercise
{"id":"left","level":2,"q":"The state is s = 3, and p(right) = 0.6. The learner went left. After that, 12 steps followed, 20 were expected. The learning rate is 0.01. By how much does the weight change?","answer":0.144,"tolerance":0.002,"slips":[{"value":-0.144,"say":"Minus times minus: the direction for left is −0.6 · 3, and the result was −8."},{"value":-0.096,"say":"For left, the direction is −p · s, not (1 − p) · s."}],"hints":["Better than expected: $12 - 20 = -8$.","Direction for left: $-0.6 \\times 3 = -1.8$."],"solution":["$0.01 \\times (-8) \\times (-1.8) = 0.144$. Left was bad, so right becomes more likely. That makes sense."]}
```

```exercise
{"id":"discounted","level":3,"q":"Every step gives 1, and the discount is 0.9. How large is the discounted reward of a game that never ends?","answer":10,"tolerance":0.05,"slips":[{"value":9,"say":"The first step counts fully: 1 + 0.9 + 0.81 + …"},{"value":1.11,"say":"That is 1 / 0.9. The formula is 1 / (1 − 0.9)."}],"hints":["Call the sum G. Then $G = 1 + 0.9 \\, G$."],"solution":["$G - 0.9\\,G = 1$, so $G = 1 / 0.1 = 10$. With 0.99 it would be 100. So the discount says how far the learner looks ahead."]}
```

**A larger challenge.** Take the baseline out of the first program (subtract 0 in place of the mean). Compare the learning curves with five seeds each. How much slower is it?

## Check your understanding

```quiz
[
 {"id":"q1","q":"A bad move happened in a very good game. What does the method do with it?","options":[
  {"t":"It makes the move a little more likely as well","ok":true,"why":"It does not know better. Over many games, bad moves appear more often in bad games, and that evens it out."},
  {"t":"It recognises the move and punishes it","why":"It only sees the result, not the single move."},
  {"t":"It ignores the game","why":"Every game counts. That is why it needs so many of them."}]},
 {"id":"q2","q":"What does the critic do?","options":[
  {"t":"It chooses the action","why":"That is the job of the actor."},
  {"t":"It guesses how well things usually go from a state, so that the actor is compared with it","ok":true,"why":"“30 steps” is good if 20 were expected, and bad if it were 200."},
  {"t":"It checks the program for mistakes","why":"It would be nice. It is only a second network that learns to guess numbers."}]},
 {"id":"q3","q":"Why not simply use Q-learning with a table for the next word of a language model?","options":[
  {"t":"Because words have no value","why":"They do have one, in the sense of the reward at the end."},
  {"t":"Because Q-learning is outdated","why":"It is still in use, for example in many games."},
  {"t":"Because there are far too many states: every beginning of a text would be one","ok":true,"why":"No table can hold them. The policy is a network that has already learned to deal with language."}]}
]
```

## Summary

- A policy gives each action a chance. Policy gradients change these chances directly.
- Better than expected: more of it. Worse than expected: less of it.
- The comparison with an expectation makes learning much calmer. A critic learns this expectation.
- The results jump from seed to seed. Always show several runs.

## Further reading

- OpenAI, [Spinning up in deep RL](https://spinningup.openai.com/en/latest/): the best free way in, with formulas and code
- Schulman and others, [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347) (2017): PPO
- Henderson and others, [Deep reinforcement learning that matters](https://arxiv.org/abs/1709.06560) (2017): how much results depend on chance
