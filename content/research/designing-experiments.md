## What are we learning?

How to plan an experiment so that its result really answers your question.

After this lesson you can:

- turn a vague idea into a claim that can turn out to be false,
- change one thing and keep everything else the same,
- decide how many training runs you need,
- give your new method and its rival a fair chance.

## Why does it matter?

“I tried ReLU and it was better.” How often did you try? With which start? Was the other one adjusted as well? In machine learning it is very easy to do an experiment, and very easy to fool yourself with it. Chance plays a part in the start weights, in the order of the data, in the split. If you do not plan for it, you measure luck and call it progress. A good plan costs ten minutes. A bad one costs weeks, in which you build on something that was never true.

## The idea in plain words

A good experiment has five parts, and you write them down **before** the first run:

1. **The question**, as a claim that can fail: “With 300 training pictures, ReLU gives a better accuracy than tanh.”
2. **The one thing** that you change: the activation function.
3. **Everything else**, which stays the same: data, size, number of rounds.
4. **The measure**: accuracy on 797 test pictures, mean of 20 runs.
5. **The decision**: which result would convince you of the opposite?

The fifth part is the most important one, and the one that is most often missing. If no result could change your mind, then you do not need an experiment.

::: analogy Two kinds of fertiliser
You want to know which fertiliser is better. If you put A on the sunny bed and B in the shade, you have tested the sun. If you grow one plant with each, you have tested two seeds. So: many plants, the same soil, and chance decides which plant gets what.
:::

## See it happen

@lab luck

1. Compare ReLU and tanh with one run each, ten times. Who wins, and how often does the winner change?
2. Raise the number of runs until chance misleads you in fewer than 5 of 100 cases.
3. Compare sigmoid with tanh. Why are fewer runs enough here?

## The mathematics

The mean of many runs is more certain than a single one. If single runs spread by $s$, the mean of $n$ runs has the [[standard-error|standard error]] $s / \sqrt n$. To see a difference $\Delta$ clearly, it has to be about four times as large as the uncertainty that the two means have together. A useful rule of thumb follows from this (it finds a true difference in about 80% of all experiments):

$$
n \approx 16 \left( \frac{s}{\Delta} \right)^2
$$

::: symbols
$n$ | n | how many runs each method needs
$s$ | s | how much single runs of the same method spread (standard deviation)
$\Delta$ | delta | the difference that you want to be able to see
:::

The square is merciless. If you want to see a difference half as large, you need four times as many runs.

::: check Two methods spread by 1 point. You did three runs of each and see no difference. Does that mean there is none?
No. With three runs you would only see a difference of more than two points reliably. “We found nothing” is not the same as “there is nothing”.
:::

## A worked example

From a small test with a few runs, you know: single runs spread by $s = 0.35$ points. You suspect a difference of $\Delta = 0.4$ points.

1. $s / \Delta = 0.875$, and squared: 0.766.
2. $n \approx 16 \times 0.766 = 12.3$, so 13 runs of each method.
3. One run takes 2 minutes. $2 \times 13 \times 2 = 52$ minutes. That is possible.
4. For a difference of 0.1 points, it would be 196 runs of each, 13 hours. Then ask yourself first whether 0.1 points matter to anybody.

## Build it from scratch

The claim: “ReLU is better than tanh”, because everybody says so. A small network, 300 pictures of digits, 20 runs each. This takes about a minute.

```python One run is not an experiment
import statistics
import warnings
from itertools import product

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")  # 60 rounds are enough here, although the library complains
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16, y, train_size=300, test_size=797, stratify=y, random_state=0)

def score(activation, seed):
    """One run. Everything is equal except the thing that we compare, and the seed."""
    network = MLPClassifier((32,), activation=activation, max_iter=60,
                            learning_rate_init=0.01, random_state=seed)
    return 100 * network.fit(X_train, y_train).score(X_test, y_test)

runs = {name: [score(name, seed) for seed in range(20)] for name in ("relu", "tanh")}
for name, scores in runs.items():
    spread = statistics.stdev(scores)
    print(f"{name}: {statistics.mean(scores):.2f}% on average, one run lies between "
          f"{min(scores):.1f} and {max(scores):.1f}, error of the mean {spread / 20**0.5:.2f}")

pairs = list(product(runs["relu"], runs["tanh"]))
print(f"one run each: relu wins {sum(r > t for r, t in pairs) / len(pairs):.0%} of the time")
```

```output
relu: 93.64% on average, one run lies between 93.0 and 94.2, error of the mean 0.08
tanh: 94.00% on average, one run lies between 93.4 and 94.6, error of the mean 0.08
one run each: relu wins 22% of the time
```

::: lines
def score(activation, seed): | Only two things can change: what we compare, and chance
MLPClassifier((32,), activation=activation, max_iter=60, | Size, rounds and learning rate are the same for both
runs = {name: [score(name, seed) for seed in range(20)] | The same 20 seeds for both methods. This is fairer than different ones
spread = statistics.stdev(scores) | How much single runs differ
pairs = list(product(runs["relu"], runs["tanh"])) | All 400 ways to take one run of each. How often would we have got the wrong idea?
:::

A surprise: in this small case, tanh is a little better, by 0.36 points. And if you had done only one run each, you would have found the opposite in 22% of all cases, and you would have been proud of it. Note also what this experiment does **not** say: nothing about large networks, and nothing about other data. ReLU became famous for deep networks, and ours has one hidden layer.

## The same thing with a library

The second big trap is the unequal effort. scikit-learn can search good settings for both sides with the same number of attempts.

```python The same effort for both
from scipy.stats import loguniform, randint
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=300, test_size=797, stratify=y, random_state=0)

forest = RandomForestClassifier(random_state=0)
machine = SVC(gamma="auto")  # somebody else's old method, never adjusted
for name, model, choices in [
        ("our new forest", forest, {"n_estimators": randint(20, 300), "max_depth": randint(3, 20)}),
        ("the old method", machine, {"C": loguniform(0.1, 1000), "gamma": loguniform(1e-5, 0.1)})]:
    plain = model.fit(X_train, y_train).score(X_test, y_test)
    search = RandomizedSearchCV(model, choices, n_iter=20, cv=3, random_state=0)
    tuned = search.fit(X_train, y_train).score(X_test, y_test)
    print(f"{name}: {plain:6.1%} as it comes, {tuned:6.1%} after 20 attempts")
```

```output
our new forest:  93.7% as it comes,  93.0% after 20 attempts
the old method:  26.9% as it comes,  95.7% after 20 attempts
```

::: lines
machine = SVC(gamma="auto")  # somebody else's old method, never adjusted | “auto” was the standard setting in old versions. It fits these pictures badly
search = RandomizedSearchCV(model, choices, n_iter=20, cv=3, random_state=0) | 20 random attempts for each method, judged on the training data only
tuned = search.fit(X_train, y_train).score(X_test, y_test) | The test data is opened once, at the end
:::

Read the first column: “Our new forest beats the old method by 67 points!” Read the second one: after the same effort, the old method is **better**. Both columns are true. Only one of them is an answer to the question.

## Common mistakes

::: mistake Changing the question after seeing the result
You wanted to compare the accuracy. It is not better. But look, on the pictures with a dark background it is! If you search long enough, you always find such a corner. It is allowed as a new **idea**. Then you need a new experiment, with new data, to check it.
:::

- **Two things at once.** New data and a new model: now you know that the sum is better, and nothing about the parts.
- **The test data as an adviser.** Whoever looks at the test ten times and improves each time has trained on it.
- **Throwing away bad runs.** “This one did not work, let us not count it.” It happened, so it counts. Say how many failed.

## Try it yourself

```exercise
{"id":"mean","level":1,"q":"Single runs spread by 1.2 points. How large is the standard error of the mean of 16 runs, in points?","answer":0.3,"tolerance":0.005,"slips":[{"value":0.075,"say":"Divide by the square root of 16, not by 16."},{"value":1.2,"say":"That is the spread of one single run."}],"hints":["$s / \\sqrt{n}$"],"solution":["$1.2 / 4 = 0.3$ points."]}
```

```exercise
{"id":"runs","level":2,"q":"Single runs spread by 0.6 points, and you want to see a difference of 0.8 points. How many runs of each method do you need by the rule of thumb?","answer":9,"tolerance":0.1,"slips":[{"value":12,"say":"Do not forget the square: (0.6 / 0.8)²."},{"value":28.4,"say":"The fraction is upside down. The spread stands above the line."}],"hints":["$(0.6 / 0.8)^2 = 0.5625$"],"solution":["$16 \\times 0.5625 = 9$ runs of each."]}
```

```exercise
{"id":"budget","level":3,"q":"You have 10 hours on one computer. One run takes 15 minutes, and single runs spread by 0.5 points. You compare two methods. Which difference, in points, can you just about see?","answer":0.447,"tolerance":0.01,"slips":[{"value":0.316,"say":"The 40 runs have to be shared between two methods: 20 each."},{"value":0.2,"say":"16 · (s/Δ)² = n means Δ = 4 · s / √n, not 0.2."}],"hints":["40 runs in total, so 20 for each method.","Turn the rule around: $\\Delta = 4 s / \\sqrt{n}$."],"solution":["$\\Delta = 4 \\times 0.5 / \\sqrt{20} = 2 / 4.472 = 0.447$ points. If you expect less, find a quicker run first, for example with less data."]}
```

**A larger challenge.** Choose something that “everybody knows”, for example “more trees are always better” or “scaling helps every model”. Write down the five parts of the plan. Only then begin.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which of these is a claim that can be tested?","options":[
  {"t":"Our network is powerful","why":"What result would show the opposite? There is none."},
  {"t":"On this data, dropout of 0.2 lowers the error compared with no dropout, as a mean of 10 runs","ok":true,"why":"It names the data, the change, the measure and the number of runs. It can turn out to be wrong."},
  {"t":"Deep learning is the future","why":"Nice to discuss over dinner, but no experiment can decide it."}]},
 {"id":"q2","q":"Your new model wins by 0.2 points in one run. Single runs spread by 0.5 points. What do you do?","options":[
  {"t":"Do more runs of both models","ok":true,"why":"A gap that is smaller than the spread can be pure luck. By the rule of thumb, you need 100 runs of each."},
  {"t":"Write down that it is better","why":"The next run could show the opposite."},
  {"t":"Write down that there is no difference","why":"You do not know that either. You have only not seen it."}]},
 {"id":"q3","q":"What is a fair comparison with an older method?","options":[
  {"t":"Taking the number from its paper","why":"Other data, another split, other hardware. The number may not be comparable."},
  {"t":"Running it with its standard settings","why":"As the program shows, this can cost a good method nearly everything."},
  {"t":"Same data, same split, same effort for adjusting both","ok":true,"why":"Then only the method differs, and the result says something about it."}]}
]
```

## Summary

- Write down the plan before the first run: question, change, constants, measure, decision.
- Change one thing. Let chance play several times.
- Half the difference needs four times as many runs.
- The rival deserves the same effort as your own idea.

## Further reading

- Bouthillier and others, [Accounting for variance in machine learning benchmarks](https://arxiv.org/abs/2103.03098) (2021): where chance hides, and how large it is
- Google, [Deep learning tuning playbook](https://github.com/google-research/tuning_playbook): planning experiments with a limited budget
- scikit-learn, [Statistical comparison of models](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html): a worked example
