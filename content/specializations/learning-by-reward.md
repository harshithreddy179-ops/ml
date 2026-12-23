## What are we learning?

How a program learns to act when nobody shows it the right answer, only whether things went well or badly in the end.

After this lesson you can:

- explain reinforcement learning with its five words: state, action, reward, policy, value,
- update a table of values by hand with the rule of Q-learning,
- explain why a learner has to try things that look wrong,
- tell when this kind of learning fits a problem, and when it does not.

## Why does it matter?

So far, somebody always knew the right answer: this mail is spam, this house costs 300,000. But how do you learn to ride a bicycle? Nobody can tell you the right angle of the handlebar for each moment. You try, you fall, you try something else. [[reinforcement-learning|Reinforcement learning]] works like this. It has taught programs to beat the best people at Go, to control robots, and it is also used to teach language models to give more helpful answers.

## The idea in plain words

There is a **world** and a learner. The learner sees where it is, the **state**. It chooses an **action**. The world answers with a new state and a **[[reward|reward]]**, a number that may be negative. Then it starts again. The goal is to collect as much reward as possible, not at once, but altogether.

This makes it hard. Perhaps the 20 points come after eleven steps. Which of the eleven was the good one? The trick is a table with one number for each place and each action: “If I do this here, and go on as well as I can, how much do I get in the end?” This number is called [[q-value|Q]]. At the beginning, all are zero. After each step, one number is corrected a little. Good news travels backwards: first the square next to the goal knows that it is good there. Next time, the square before it. Then the one before that.

::: analogy A new town without a map
You look for the best way to work. At first you wander around. One day you happen to come out at the station. Now you know: from *this* corner, it is good to turn left. Next week you reach a corner from which you get to *this* corner, and that is good news as well. After a month, every corner in your head has an arrow. And if you never try a new street, you will never hear of the shortcut.
:::

## See it happen

@lab maze

1. Watch the first attempt. Then make 50 attempts, and watch again. In which order did the arrows appear?
2. Set the chance to try something at random to zero, and start again. Does it still find the way?
3. Set the worth of the future to zero. What do the arrows know now?

## The mathematics

After each step, the number for the place $s$ and the action $a$ is moved a little towards what has just been seen. This is [[q-learning|Q-learning]]:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \Big( \underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{what I now believe}} - \underbrace{Q(s, a)}_{\text{what I believed}} \Big)
$$

::: symbols
$Q(s, a)$ | Q of s and a | how much I expect to get altogether if I do a in the place s
$r$ | r | the reward for this one step
$s'$ | s prime | the place where I ended up
$\max_{a'} Q(s', a')$ | the largest Q there | the value of the best thing that I could do from there
$\gamma$ | gamma | how much the future counts, for example 0.95. The [[discount|discount]]
$\alpha$ | alpha | how far I move towards the new value, for example 0.5
:::

In words: *the value of a step is its reward, plus the value of the best that comes after it.* This sentence is the [[bellman-equation|Bellman equation]], and nearly all of reinforcement learning rests on it.

::: check With γ = 0.9, how much is a prize of 100 worth that comes after ten steps?
$100 \times 0.9^{10} = 35$. The future counts, but less and less. So a short way is better than a long one all by itself.
:::

## A worked example

The learner stands next to the goal. $\alpha = 0.5$, $\gamma = 0.9$, all values are 0.

| Attempt | What happens | Correction | New value |
|---|---|---|---|
| 1 | Goes right, reaches the goal, 20 points | 0 + 0.5 · (20 − 0) | **10** |
| 2 | The same again | 10 + 0.5 · (20 − 10) | **15** |
| 2, one step before | Goes right to this square, pays 1 | 0 + 0.5 · (−1 + 0.9 · 10 − 0) | **4** |

In the second attempt, the square before the goal was already worth 10. So the square before **that** learned something, although no prize had ever been given there. This is how the news travels backwards, one square at a time.

## Build it from scratch

A maze with walls (#), a goal (G) and a trap (X). The learner does not know the map. It only knows where it is.

```python Q-learning in a maze
import random

MAZE = ["S..#....",
        ".#...##.",
        ".#.#....",
        "...#.#.X",
        ".#...#.G"]
MOVES = {"↑": (-1, 0), "↓": (1, 0), "←": (0, -1), "→": (0, 1)}
rng = random.Random(0)

def step(place, move):
    """The world. The learner may not look inside, only try."""
    row, col = place[0] + MOVES[move][0], place[1] + MOVES[move][1]
    if not (0 <= row < 5 and 0 <= col < 8) or MAZE[row][col] == "#":
        return place, -1, False                       # bumped into a wall
    prize = {"G": 20, "X": -20}.get(MAZE[row][col], -1)  # every step costs 1
    return (row, col), prize, MAZE[row][col] in "GX"

Q = {((r, c), m): 0.0 for r in range(5) for c in range(8) for m in MOVES}

def best(place):
    return max(MOVES, key=lambda m: Q[place, m])

def episode(explore, learn=0.5, future=0.95):
    place, total, done, steps = (0, 0), 0, False, 0
    while not done and steps < 200:
        move = rng.choice(list(MOVES)) if rng.random() < explore else best(place)
        after, prize, done = step(place, move)
        target = prize + (0 if done else future * Q[after, best(after)])
        Q[place, move] += learn * (target - Q[place, move])
        place, total, steps = after, total + prize, steps + 1
    return total

for block in range(5):
    scores = [episode(explore=0.2) for _ in range(40)]
    print(f"attempts {40 * block + 1:3} to {40 * block + 40:3}: {sum(scores) / 40:7.1f} points")
print("without exploring:", episode(explore=0))
for r, line in enumerate(MAZE):
    print("  ", " ".join(best((r, c)) if s in "S." else s for c, s in enumerate(line)))
```

```output
attempts   1 to  40:   -25.7 points
attempts  41 to  80:     6.6 points
attempts  81 to 120:     2.0 points
attempts 121 to 160:     2.6 points
attempts 161 to 200:     4.2 points
without exploring: 10
   → → ↓ # ↓ → → ↓
   ↑ # → → ↓ # # ↓
   ← # ↑ # → → ↓ ←
   → ↓ → # ↑ # ↓ X
   ↓ # → → ↑ # → G
```

::: lines
def step(place, move): | The world. In real life this would be a robot, a game or a customer. The learner cannot look inside
Q = {((r, c), m): 0.0 for r in range(5) for c in range(8) for m in MOVES} | One number for each square and each direction, 160 in all. That is the whole brain
move = rng.choice(list(MOVES)) if rng.random() < explore else best(place) | In 20% of all steps, do anything. Otherwise do what looks best
target = prize + (0 if done else future * Q[after, best(after)]) | “What I now believe”. After the end there is no future
Q[place, move] += learn * (target - Q[place, move]) | The formula from above, one line
print("without exploring:", episode(explore=0)) | After learning, it no longer has to try things at random
:::

The way that it found takes 11 steps: ten times −1, and then the prize of 20. Together 10 points. You cannot do better in this maze. Do not wonder about the arrows in the far corners: the learner has rarely been there. And the mean in the last rows stays low because one step in five is still random, sometimes right into the trap. Trying things out has a price.

## The same thing with a library

Gymnasium is a free collection of worlds with the same few commands. In `CliffWalking`, the shortest way leads along the edge of a cliff. Whoever falls pays 100 points and starts again.

```python Bold and cautious at the cliff
import gymnasium as gym
import numpy as np

world = gym.make("CliffWalking-v1")
rng = np.random.default_rng(0)

def learn(cautious, episodes=500, explore=0.1):
    Q = np.zeros((world.observation_space.n, world.action_space.n))
    def choose(state):
        return rng.integers(4) if rng.random() < explore else int(Q[state].argmax())
    totals = []
    for episode in range(episodes):
        state, _ = world.reset(seed=episode)
        action, total, done = choose(state), 0, False
        while not done:
            after, reward, ended, stopped, _ = world.step(action)
            done = ended or stopped
            following = choose(after)
            value = Q[after, following] if cautious else Q[after].max()
            Q[state, action] += 0.5 * (reward + (0 if ended else value) - Q[state, action])
            state, action, total = after, following, total + reward
        totals.append(total)
    return Q, np.mean(totals[-100:])

def path(Q):
    state, _ = world.reset(seed=0)
    steps, done = 0, False
    while not done and steps < 100:
        state, _, done, _, _ = world.step(int(Q[state].argmax()))
        steps += 1
    return steps

for name, cautious in (("Q-learning", False), ("SARSA", True)):
    Q, late = learn(cautious)
    print(f"{name:10} while learning: {late:6.1f} points, best path: {path(Q)} steps")
```

```output
Q-learning while learning:  -40.0 points, best path: 13 steps
SARSA      while learning:  -23.5 points, best path: 17 steps
```

::: lines
world = gym.make("CliffWalking-v1") | A world with 48 squares and 4 actions
state, _ = world.reset(seed=episode) | Begin a new attempt
after, reward, ended, stopped, _ = world.step(action) | Do something, and see what happens. All worlds of Gymnasium work in this way
value = Q[after, following] if cautious else Q[after].max() | The only difference between the two methods
:::

Q-learning calculates with the **best** next step, and finds the shortest way with 13 steps, right at the edge. While it is learning, it falls again and again, because it also tries random things. SARSA calculates with the step that it will **really** take, including the clumsy ones. So it learns to keep away from the edge: 17 steps, but far fewer accidents. If you train a real robot, the second one can be cheaper.

A table only works for small worlds. For chess or a camera picture there are too many states. Then a neural network takes the place of the table. That was the idea of DQN, which learned dozens of old video games in 2015.

## Common mistakes

::: mistake The reward says something else than you mean
In a well-known experiment, a program was to win a boat race and got points for hitting targets on the way. It found a place where it could hit the same targets again and again, drove in circles, and never finished. It did exactly what it was rewarded for. Think about how your reward could be collected **without** reaching the goal. This is called [[reward-hacking|reward hacking]].
:::

- **Taking it for everything.** If you know the right answers, learn from them. Reinforcement learning often needs a hundred times as many examples.
- **Not exploring.** Whoever always does what looks best stays with the first thing that worked.
- **Learning in the real world.** The first thousand attempts are terrible. Practise in a simulation, or learn from recorded data first.

## Try it yourself

```exercise
{"id":"update","level":1,"q":"Q is 6. The step costs 1, and the best value in the next place is 20. With α = 0.5 and γ = 0.9: what is the new Q?","answer":11.5,"tolerance":0.05,"slips":[{"value":17,"say":"That is what you now believe. You only move half of the way towards it."},{"value":12.5,"say":"Do not forget the cost of the step, −1."}],"hints":["What I now believe: $-1 + 0.9 \\times 20 = 17$.","Halfway between 6 and 17."],"solution":["$6 + 0.5 \\times (17 - 6) = 11.5$."]}
```

```exercise
{"id":"two-ways","level":2,"q":"Two ways, γ = 0.9. One gives 10 points after 1 step. The other one gives 20 points, but only after 8 steps. How much is the second one worth today? (A prize after n steps counts γ to the power of n.)","answer":8.61,"tolerance":0.03,"slips":[{"value":9,"say":"That is the first way: 10 · 0.9."},{"value":9.57,"say":"That would be after 7 steps."}],"hints":["$20 \\times 0.9^8$"],"solution":["$0.9^8 = 0.4305$, times 20 is $8.61$. The first way is worth 9. So this learner prefers the small prize that comes soon."]}
```

```exercise
{"id":"explore","level":3,"q":"A way takes 11 correct steps. In 20% of all steps, the learner does something random, one of four directions (which can also be the right one by chance). In how many percent of all attempts does it walk the way without a single wrong step? Whole numbers.","answer":17,"tolerance":1,"slips":[{"value":9,"say":"A random step is right in one of four cases. So a step is right with 0.8 + 0.2 / 4."},{"value":85,"say":"That is the chance for one step. You need eleven in a row."}],"hints":["One step is right with $0.8 + 0.05 = 0.85$.","$0.85^{11}$"],"solution":["$0.85^{11} = 0.167$, so $17$%. That is why the points while learning are so much lower than afterwards."]}
```

**A larger challenge.** Let the exploring shrink: begin with 50%, and multiply by 0.98 after each attempt. Does the mean of the last 40 attempts get better? Then write a maze of your own.

## Check your understanding

```quiz
[
 {"id":"q1","q":"A learner always does what looks best. What can go wrong?","options":[
  {"t":"It stays with the first way that worked, even if a better one exists","ok":true,"why":"It never hears of the other one. Trying things is the price for discovering something."},
  {"t":"Nothing, that is the goal","why":"It is the goal after learning, not while learning."},
  {"t":"The table becomes too large","why":"The size of the table depends on the world, not on this."}]},
 {"id":"q2","q":"What does γ = 0 mean?","options":[
  {"t":"The learner is infinitely patient","why":"That would be close to γ = 1."},
  {"t":"The learner does not learn","why":"That would be α = 0."},
  {"t":"Only the reward of the very next step counts","ok":true,"why":"Then only the squares next to the prize know anything. All others have no idea."}]},
 {"id":"q3","q":"You have 50,000 photos with the right name on each. Should you use reinforcement learning?","options":[
  {"t":"Yes, it is the most modern way","why":"You would throw away the most valuable thing that you have: the answers."},
  {"t":"No, learn directly from the answers","ok":true,"why":"Rewards say only “good” or “bad”. The name says what would have been right."},
  {"t":"Only with a graphics card","why":"The hardware is not the question here."}]}
]
```

## Summary

- Reinforcement learning learns from rewards, not from right answers.
- Q says how much an action brings in the end. It is corrected after each step with what comes next.
- Good news travels backwards from the goal. Trying new things is necessary, and costs points.
- The learner does what you reward, not what you mean.

## Further reading

- Sutton and Barto, [Reinforcement learning: an introduction](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) (2nd edition): the standard work, free to read. Chapters 1 to 6 fit this lesson
- [Gymnasium](https://gymnasium.farama.org/): the documentation, with all worlds
- Mnih and others, [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236) (2015): the network that learned old video games
