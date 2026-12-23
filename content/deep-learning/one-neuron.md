## What are we learning?

What one artificial [[neuron]] calculates, how it corrects itself, and a simple question that no single neuron can ever answer.

After this lesson you can:

- calculate the answer of a neuron by hand,
- say what a weight does and what the bias does,
- correct a neuron with the perceptron rule,
- explain why some questions need more than one neuron.

## Why does it matter?

ChatGPT, face unlock and the voice of your navigation are made of billions of copies of the same tiny part. If you understand that part completely, nothing that follows is magic. It is the same small sum, repeated and stacked.

You have met it already: [logistic regression](#/learn/logistic-regression) *is* one neuron.

## The idea in plain words

A neuron does three things.

1. **Weigh.** Each input is multiplied by its own [[weight]]. A large weight means “this input matters”. A negative one means “this input speaks against it”.
2. **Add up.** All the weighted inputs are added, plus one fixed number, the **[[bias]]**.
3. **Decide.** The sum goes through a simple function, the [[activation-function|activation function]]. The oldest one is a step: say 1 if the sum is above zero, otherwise say 0. A neuron with a step is called a **[[perceptron]]**.

::: analogy Shall we go to the beach?
Sunshine counts +3 for you, wind counts −2. And because you are a little lazy, you start at −1. Sunny and windy: $3 - 2 - 1 = 0$. That is not above zero, so you stay at home. The numbers 3 and −2 are the weights. The laziness is the bias.
:::

The bias says how easily the neuron says yes when all inputs are silent. Without it, a neuron that sees only zeros would always have the sum zero.

**How does it learn?** Show it one example. If the answer is right, change nothing. If it said no and should have said yes, *add* the inputs to the weights. If it said yes and should have said no, *subtract* them. Repeat until nothing is wrong. That is all.

## See it happen

Two switches go in, one answer comes out. Move the sliders until all four answers are right, then press **Let it learn**.

@lab neuron {"gate":"and"}

1. For **AND**, find weights and a bias yourself. Many different settings work.
2. Leave the weights and move only the bias. The border slides without turning. Now change one weight. It turns.
3. Choose **EXACTLY ONE**. Try hard. Then let the neuron try, and count its corrections.
4. Press **Use three neurons** and then **Show one solution**. That is the next lesson in miniature.

## The mathematics

$$
z = w^\top x + b,\qquad \hat y = f(z)
$$

::: symbols
$x$ | x | the inputs, as a list of numbers
$w$ | w | the weights, one for each input
$w^\top x$ | w transpose x | multiply each input by its weight and add up: $w_1x_1 + w_2x_2 + \ldots$
$b$ | b | the bias
$z$ | z | the sum before the decision
$f$ | f | the activation function
$\hat y$ | y hat | the answer of the neuron
:::

For the perceptron, $f(z) = 1$ if $z > 0$, and otherwise 0. The **border** between yes and no is where $z = 0$. With two inputs that is the line $w_1x_1 + w_2x_2 + b = 0$. With more inputs it is a flat [[hyperplane]]. It is never curved.

The correction for one example is called the **perceptron rule**:

$$
w \leftarrow w + (y-\hat y)\,x,\qquad b \leftarrow b + (y-\hat y)
$$

::: symbols
$y$ | y | the right answer, 0 or 1
$y-\hat y$ | y minus y hat | 0 if it was right, +1 if it should have said yes, −1 if it should have said no
$\leftarrow$ | becomes | replace the old value by the new one
:::

Why does this help? After adding $x$ to the weights, the sum for the same input grows by $x^\top x + 1$, which is always positive. So the neuron has moved towards yes, exactly where it should.

There is a guarantee: **if some straight border separates the two groups, this rule finds one after a limited number of corrections.** If none exists, it never stops.

::: check All inputs are 0, and the neuron wrongly says no. What does the rule change?
Only the bias. Adding zeros to the weights changes nothing, but $b$ grows by 1. That is one more reason why a neuron needs a bias: without it, this mistake could never be repaired.
:::

## A worked example

Two inputs: dark clouds and “the forecast says rain”. Weights $w = (1, 2)$, bias $b = -1.5$. Shall I take an umbrella?

- Clouds, no forecast: $z = 1\cdot1 + 2\cdot0 - 1.5 = -0.5$. No.
- No clouds, but the forecast: $z = 0 + 2 - 1.5 = 0.5$. Yes.

It rained on the day with clouds only. The answer should have been yes, so $y - \hat y = 1 - 0 = 1$, and the rule says add:

$$
w = (1,2) + (1,0) = (2,2),\qquad b = -1.5 + 1 = -0.5
$$

Ask again with clouds only: $z = 2 + 0 - 0.5 = 1.5$. Now it says yes.

## Build it from scratch

```python A neuron that corrects itself
import numpy as np

inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
puzzles = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "EXACTLY ONE": [0, 1, 1, 0]}

for name, answers in puzzles.items():
    w, b = np.zeros(2), 0.0
    history = []
    while len(history) < 10 and 0 not in history:
        mistakes = 0
        for x, y in zip(inputs, answers):
            says = int(w @ x + b > 0)
            w += (y - says) * x
            b += y - says
            mistakes += says != y
        history.append(mistakes)
    print(name)
    print("  mistakes per round:", *history)
    print("  weights", w, "bias", b)
```

```output
AND
  mistakes per round: 1 3 3 2 1 0
  weights [2. 1.] bias -2.0
OR
  mistakes per round: 1 2 1 0
  weights [1. 1.] bias 0.0
EXACTLY ONE
  mistakes per round: 2 3 4 4 4 4 4 4 4 4
  weights [-1.  0.] bias 1.0
```

::: lines
inputs = … puzzles = | The four possible inputs, and three questions with their right answers
w, b = np.zeros(2), 0.0 | A neuron that knows nothing and always says no
while len(history) | Go through the examples again and again: until a round has no mistakes, or 10 rounds are over
says = int(w @ x | Weigh, add up, decide. `@` is the dot product
w += … b += | The perceptron rule. If the answer was right, `y - says` is 0 and nothing changes
history.append(mistakes) | How many answers were wrong in this round
:::

AND and OR end with a round of zero mistakes. EXACTLY ONE gets stuck at four mistakes out of four, forever.

Draw the four corners of a square to see why. For EXACTLY ONE, the two corners that need a yes lie diagonally opposite each other. No straight line has both of them on one side and the other two on the other side. This puzzle is known as **XOR**. In 1969 Marvin Minsky and Seymour Papert showed exactly what such neurons cannot do, and many people lost interest. The way out is the next lesson: [use more than one](#/learn/layers-and-activations).

## The same thing with a library

Can one neuron recognise a penguin species from the depth of its beak and the length of its flippers?

```python One neuron, two species
import pandas as pd
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/penguins.csv").dropna()
X = df[["bill_depth_mm", "flipper_length_mm"]]

for species in ["Gentoo", "Chinstrap"]:
    y = df["species"] == species
    A, B, a, b = train_test_split(X, y, stratify=y, random_state=0)
    print(f"{species}: always saying no is right for {1 - b.mean():.0%}")
    for model in [Perceptron(random_state=0), LogisticRegression()]:
        neuron = make_pipeline(StandardScaler(), model).fit(A, a)
        weights = neuron[-1].coef_[0].round(1)
        print(f"  {type(model).__name__:18} {neuron.score(B, b):.0%}  weights {weights}")
```

```output
Gentoo: always saying no is right for 64%
  Perceptron         100%  weights [-1.8  1.4]
  LogisticRegression 100%  weights [-2.5  2.9]
Chinstrap: always saying no is right for 80%
  Perceptron         62%  weights [0.9 0.4]
  LogisticRegression 79%  weights [ 0.8 -0.1]
```

::: lines
X = df[["bill_depth_mm" | Two inputs, so the border is a straight line that you could draw
for species in | Two separate questions: is it a Gentoo, and is it a Chinstrap?
A, B, a, b = | Keep a quarter of the birds for the test
print(f"{species}: always | What you get for free, without any model
for model in | Both are one neuron. They differ in how they learn
make_pipeline(StandardScaler() | Bring both inputs to the same scale first, so that one correction does not count more for flippers in millimetres than for beaks
:::

Gentoos have long flippers and flat beaks. One line separates them, and the rule finds it. The signs of the weights say the same thing: flipper length speaks for a Gentoo, beak depth against it.

Chinstraps look like Adelie penguins in these two measurements. No line separates them, so the perceptron never settles. It simply stops somewhere, and that somewhere is worse than always saying no. Logistic regression is the same neuron with a smooth curve instead of a step. It weighs *how* wrong it is and finds the best compromise. Here even that is no better than always saying no. The honest conclusion: these two measurements do not contain the answer.

## Common mistakes

::: mistake “It works like the brain”
The idea was borrowed from nerve cells in 1943, and the name stayed. But a real nerve cell is a living machine with timing, chemistry and thousands of connections that all behave differently. Treat “neuron” as a word for a small sum.
:::

- **Forgetting the bias.** Then every border must run through the origin.
- **Inputs on very different scales.** The correction adds the raw inputs. Millimetres and grams would pull with very different force.
- **Reading a step as confidence.** A perceptron says yes or no. It cannot say “probably”.
- **Training longer when no border exists.** More rounds do not help. Better inputs or more neurons do.

## Try it yourself

```exercise
{"id":"sum","level":1,"q":"A neuron has the weights $w = (3, -2)$ and the bias $b = 1$. The inputs are $x = (2, 4)$. What is the sum $z$?","answer":-1,"tolerance":0.001,"slips":[{"value":-2,"say":"You left out the bias."},{"value":15,"say":"The second weight is negative, so its input is taken away."},{"value":1,"say":"Check the sign: 6 − 8 + 1."}],"hints":["Multiply each input by its own weight.","$3\\cdot2 = 6$ and $-2\\cdot4 = -8$. Then add the bias."],"solution":["$z = 3\\cdot2 + (-2)\\cdot4 + 1 = 6 - 8 + 1 = -1$. A perceptron would say no."]}
```

```exercise
{"id":"fix","level":2,"q":"That neuron, with $w = (3,-2)$, $b = 1$ and $x = (2,4)$, said no. The right answer was yes. Apply the perceptron rule once. What is the sum $z$ for the same input now?","answer":20,"tolerance":0.001,"slips":[{"value":19,"say":"The bias grows by 1 as well."},{"value":-22,"say":"You subtracted. It should have said yes, so add."}],"hints":["Add the inputs to the weights: $(3+2,\\,-2+4)$.","The new weights are $(5, 2)$ and the new bias is $2$."],"solution":["$w = (5, 2)$ and $b = 2$.","$z = 5\\cdot2 + 2\\cdot4 + 2 = 20$. It rose by $x^\\top x + 1 = 4 + 16 + 1 = 21$, from −1 to 20."]}
```

```exercise
{"id":"seven","level":3,"q":"A neuron has 10 inputs that are 0 or 1, and all its weights are 1. It should say yes (sum above 0) only when at least 7 inputs are on. A whole range of biases works. Which bias lies exactly in the middle of that range?","answer":-6.5,"tolerance":0.001,"slips":[{"value":-7,"say":"Then with exactly 7 inputs on the sum is 0, which is not above 0."},{"value":-6,"say":"This works, but it is the edge of the range, not the middle."},{"value":6.5,"say":"The bias has to hold the neuron back, so it is negative."}],"hints":["With 7 inputs on, $7 + b$ must be above 0. With 6 on, $6 + b$ must not be.","So $b > -7$ and $b \\le -6$."],"solution":["The bias must be above −7 and at most −6.","The middle is $-6.5$. This neuron counts votes: weights of 1 count, and the bias sets how many are needed."]}
```

**A larger challenge.** In the notebook, build a neuron that decides whether a message is spam from three yes-or-no inputs of your own choice, such as “contains a link”. First set the weights by hand and write down why. Then collect ten messages, let the perceptron rule learn, and compare its weights with yours.

## Check your understanding

```quiz
[
 {"id":"q1","q":"You double both weights *and* the bias of a perceptron. What happens to its answers?","options":[
  {"t":"It says yes more often","why":"The sum doubles, but a negative sum stays negative."},
  {"t":"Nothing changes","ok":true,"why":"The sum doubles but keeps its sign, and only the sign decides."},
  {"t":"The border turns","why":"The line $2w_1x_1 + 2w_2x_2 + 2b = 0$ has the same points as the original line."}]},
 {"id":"q2","q":"Which of these can a single neuron with two on/off inputs *not* do?","options":[
  {"t":"Say yes if at least one input is on","why":"That is OR. Weights of 1 and a bias of −0.5 do it."},
  {"t":"Say yes unless both are on","why":"That is NOT BOTH. Negative weights and a positive bias do it."},
  {"t":"Say yes if the two inputs are equal","ok":true,"why":"That is EXACTLY ONE turned around. Its yes corners lie diagonally opposite, so no straight border works."}]},
 {"id":"q3","q":"A perceptron has trained for 1,000 rounds and still makes mistakes on its training data. What is the best conclusion?","options":[
  {"t":"Probably no straight border separates the groups","ok":true,"why":"If one existed, the rule would find it after a limited number of corrections. After 1,000 rounds that is unlikely, though a very narrow gap can take long."},
  {"t":"It needs a larger learning rate","why":"Starting from zero, a different step size only rescales all the weights. The answers stay the same."},
  {"t":"The bias is missing","why":"Possible in home-made code, but the usual reason is that the groups overlap."}]}
]
```

## Summary

- A neuron weighs its inputs, adds a bias, and passes the sum through an activation function.
- Its border is always straight. Weights turn it, the bias shifts it.
- The perceptron rule: when wrong, add or subtract the inputs.
- If a straight border exists, the rule finds one. EXACTLY ONE has none.

## Further reading

- Frank Rosenblatt, [The Perceptron](https://doi.org/10.1037/h0042519) (1958), the original paper.
- [scikit-learn: Perceptron](https://scikit-learn.org/stable/modules/linear_model.html#perceptron)
- [Neural networks](https://www.3blue1brown.com/topics/neural-networks), a visual course by 3Blue1Brown.
