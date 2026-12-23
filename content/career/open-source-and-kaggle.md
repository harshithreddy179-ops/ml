## What are we learning?

Two ways to learn from others and to be seen while doing it: helping with open source, and taking part in competitions.

After this lesson you can:

- find a first task in a large project, and send it in correctly,
- take part in a competition without fooling yourself,
- say what a good place in a ranking proves, and what it does not,
- choose what fits your goal.

## Why does it matter?

Alone at home, you never learn whether your code is good. Nobody contradicts you. In open source, experienced people read your change line by line, and tell you what they would do differently. For free! In a competition, a ranking tells you every day that somebody has got more out of the same data. And afterwards, many of them explain how. Both hurt a little, and both teach more than ten further courses.

## The idea in plain words

**Open source** means: the code is public, and everybody may suggest changes. scikit-learn, PyTorch and pandas were made like this. A suggestion is called a pull request: “Here is my change. Would you take it over?” Then it is discussed, improved, and in the end perhaps accepted.

**Kaggle** is the best-known platform for competitions with data. You get training data and questions without answers. You send in your guesses, and see a score at once, calculated on a **public** part of the answers. The ranking at the end uses the **private** part, which nobody has seen.

::: analogy The workshop and the race
Open source is a workshop in which you help. At first you sweep the floor. After a while you may repair something, and somebody looks over your shoulder. Kaggle is a race: clear rules, a clock, and one number at the end. The race makes you quick. The workshop teaches you how to build things that last.
:::

## Your first contribution

1. **Choose something that you use.** Then you know what is missing. A mistake in the documentation that confused you is a perfect start.
2. **Read the file CONTRIBUTING.** It says how they work here. Each project has its own customs.
3. **Look for easy tasks.** Many projects mark them with labels such as “good first issue”. Read the discussion: is somebody already working on it?
4. **Say what you intend to do**, in one or two sentences. Then nobody works on the same thing.
5. **Make it small.** One mistake, one change, one test. Ten lines are read. A thousand are not.
6. **Take criticism as a gift.** “Please rename this” is not an attack. Answer, change it, and say thank you.

Do not be surprised if you wait for weeks. Most of the people there do it in their free time. And do not send in anything that an AI assistant has written and that you do not understand yourself. Projects are flooded with it, and many now refuse it.

There are also paid programmes with a mentor, for example **Google Summer of Code**, which is meant for beginners in open source. For 2027, contributors can apply from 15 to 30 March. Whoever has already helped the project a little before has a clear advantage. **Outreachy** is a similar programme with internships for people who are underrepresented in technology. Dates and conditions change each year, so look at the official pages below.

## Your first competition

1. Begin with a competition that never ends, such as Titanic or house prices. You know both from [our projects](#/projects).
2. On the first day, send in the simplest thing: always the mean. Now you know that your way works from the beginning to the end.
3. Build your **own** test before you build a model. This is the most important step of all. [Cross-validation](#/learn/cross-validation) that behaves like the private part is worth more than any clever network.
4. Change one thing at a time, and write down each attempt, as in the [lesson on tracking](#/learn/experiment-tracking).
5. After the end, read the solutions of the best. This is where most of the learning happens.

::: check Your own test says that the new version is worse. The public ranking says that it is better. Whom do you believe?
Your own test, if it is well made. The public part is often small, and you have looked at it many times. In the [laboratory on leaderboards](#/playground/climb) you can see how far it can mislead you.
:::

## What does it prove?

| | Shows | Does not show |
|---|---|---|
| A good place on Kaggle | You get the most out of given data, and you are persistent | Finding a good question, collecting data, keeping a model alive for years |
| Accepted contributions | You can work with others, read foreign code, and take criticism | That you can carry a project of your own from start to finish |
| Your own project | You can ask, finish and explain | That you get along with a team |

A mix is best: one own project, one or two small contributions, and one competition in which you did your best. Kaggle also gives out medals and ranks. They are a nice motivation. But a rank is not a job, and nobody needs one to get into this field.

## Common mistakes

::: mistake Adjusting to the public ranking
You climb from place 900 to place 80, day by day, always with changes that help the public score. On the last evening, the private part is opened, and you are at place 1,100. This has its own name on Kaggle: shake-up. Those who trusted their own test hardly move.
:::

- **Copying a public notebook and changing one number.** You get a good place, and have learned nothing. Rebuild it from memory.
- **Starting with the core of PyTorch.** Smaller projects are grateful, answer quickly, and are easier to understand.
- **Everything at once.** Choose one thing for three months.

## Try it yourself

```exercise
{"id":"public","level":1,"q":"A competition has 20,000 secret answers. 30% of them make up the public ranking. On how many is the final result calculated?","answer":14000,"tolerance":1,"slips":[{"value":6000,"say":"That is the public part. The final result uses the rest."},{"value":20000,"say":"The public part does not count at the end."}],"hints":["70% of 20,000"],"solution":["$0.7 \\times 20{,}000 = 14{,}000$. So the part that nobody can see is more than twice as large."]}
```

```exercise
{"id":"noise","level":2,"q":"The public part has 900 yes-or-no answers, and your model is right in 80% of them. How many percentage points is one standard error of this score? Two decimal places.","answer":1.33,"tolerance":0.02,"slips":[{"value":0.0133,"say":"Right as a share. In percentage points it is one hundred times as much."},{"value":0.04,"say":"Do not forget the square root."}],"hints":["$\\sqrt{0.8 \\times 0.2 / 900}$"],"solution":["$\\sqrt{0.000178} = 0.0133$, so $1.33$ points. A gain of 0.3 points in the ranking tells you nothing at all."]}
```

```exercise
{"id":"luck","level":3,"q":"500 teams are all equally good. How many of them end up in the best 10% by pure luck in two competitions one after the other, on average?","answer":5,"tolerance":0.1,"slips":[{"value":50,"say":"That is right for one competition. Now only one in ten of these again."},{"value":100,"say":"The chances are multiplied, not added."}],"hints":["$0.1 \\times 0.1$ of all teams"],"solution":["$500 \\times 0.01 = 5$ teams. So look at how somebody works, and not only at one place in one ranking."]}
```

**A larger challenge.** In the coming week, find one sentence in the documentation of a library that confused you, and suggest a better one. This is a real contribution, and the whole way is the same as for a large one.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What is a good first contribution?","options":[
  {"t":"A new layout for the whole project","why":"Nobody asked for it, and nobody can check it."},
  {"t":"A small correction in a tool that you use yourself","ok":true,"why":"It is quickly checked, you know what is wrong, and you learn the whole procedure."},
  {"t":"Ten changes in ten projects on one day","why":"This looks like collecting points, and costs others their free time."}]},
 {"id":"q2","q":"What do you build first in a competition?","options":[
  {"t":"The largest network that fits into the memory","why":"Then you cannot tell whether it is better than something simple."},
  {"t":"A nice notebook with many plots","why":"Plots help. But without a test you do not know where you stand."},
  {"t":"A simple entry and an own test that resembles the private part","ok":true,"why":"Everything that comes later is judged by this test. It has to be right first."}]},
 {"id":"q3","q":"What does a very good place on Kaggle not show?","options":[
  {"t":"Whether somebody can find a question and keep a model alive in daily use","ok":true,"why":"In the competition, question, data and measure are given. In a job, this is often the harder half."},
  {"t":"Whether somebody can work with models","why":"It does show this."},
  {"t":"Whether somebody is persistent","why":"It shows this as well."}]}
]
```

## Summary

- Open source teaches working with others. Competitions teach getting the most out of data.
- Begin small, with something that you use yourself, and announce what you do.
- In competitions, trust your own test more than the public ranking.
- Both are only parts of a picture. Neither of them is a must.

## Further reading

- [Open Source Guides: how to contribute](https://opensource.guide/how-to-contribute/): calm and complete
- scikit-learn, [Contributing](https://scikit-learn.org/stable/developers/contributing.html): how a large project does it
- [Google Summer of Code: timeline](https://developers.google.com/open-source/gsoc/timeline) and [Outreachy](https://www.outreachy.org/): official dates and conditions
