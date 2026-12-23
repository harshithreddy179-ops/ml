## What are we learning?

How to show what you can do, so that a stranger believes it within two minutes.

After this lesson you can:

- choose a project that says something about you,
- write a README that people read to the end,
- show honestly what does not work,
- avoid the five things that make portfolios look alike.

## Why does it matter?

Anybody can write “machine learning, Python, deep learning” into a list. Whoever reads fifty of these lists believes none of them. A project is different. It can be opened, tried out and checked. It also shows things that no certificate mentions: Do you ask good questions? Do you finish? Can you explain? This is worth the most to those who have no famous university and no well-known company behind them.

## The idea in plain words

A good portfolio is **small**. Three finished pieces are better than fifteen half ones. And each piece answers four questions: What was the question? What did you do? How do you know that it works? What does not work?

Most beginners show the same three projects: Titanic, the iris flowers, the digits. They are excellent for practising, and they do not say anything about you, because the way is known. The best project is one for which there is **no** solution on the internet, because the data or the question is yours.

::: analogy The carpenter
If you need a table, you do not ask a carpenter for certificates. You ask: may I see a table? Then you run your hand over the edge, and look at it from below. A README is the moment when the visitor bends down to look underneath.
:::

## How to find your own question

Take something that you know better than others: your sport, your grandparents’ shop, the buses in your town, the plants on your balcony. Then ask a question whose answer you do not know. Good signs:

- You can explain it to a friend in one sentence.
- The data exists, or you can collect it in two weeks, and you **may** use it.
- There is a simple rival, such as “the same as last week”.
- You would like to know the answer even if nobody ever looked at it.

A few directions, to get you started: How late will bus 12 be, given the weather? Can one tell from the sound whether the washing machine is finished? Which of my photographs do I keep, and can a model learn it?

## A README that is read

A **README** is the first page that people see. Most visitors read ten lines. So the most important things stand at the top.

```text README.md
# Will bus 12 be late?
A forecast for the next bus, from 8 weeks of arrival times and the weather.

**Result:** wrong by 1.9 minutes on average. Always saying “3 minutes late”
is wrong by 2.8 minutes. Tested on the last 2 weeks, never seen in training.

![Error by hour of the day](error.png)

## Try it
pip install -r requirements.txt && python predict.py --time 17:30

## What does not work
On days with snow (2 in the data) it is worse than the simple rule.
It does not know about road works.

## How it was made
Data (own collection, 3,100 arrivals) → features → linear model → test by time
Things that did not help: gradient boosting, the temperature.

## Data and licence
Arrival times: open data of the city, CC BY 4.0. Code: MIT.
```

The example is invented, but the form works. Look at the second line of the result: a number **with** a rival. And at the section about what does not work. It is the one that experienced people read first. Whoever knows the limits of their own work has understood it.

## The code behind it

You do not need a masterpiece. But these six things should be right:

1. It can be started with one command, on another computer. Try it with a friend.
2. The versions of the packages are fixed in a file.
3. There are no passwords and no private data in it, not even in old versions.
4. The names say what things are: `arrivals`, not `df2_final`.
5. There are two or three [tests](#/learn/testing-and-ci).
6. The history in Git shows many small steps, not one large “upload”.

::: check Your model is right in 97% of all cases. Why is this sentence not enough for a README?
Compared with what, on which data, and how was it split? If 96% of the cases are “no”, then 97% is hardly anything. A number without a rival makes an experienced reader suspicious.
:::

## Common mistakes

::: mistake Hiding that you had help
A tutorial, a friend, an AI assistant: all of it is fine, if you say so. But you have to be able to explain and change every line. In an interview, the question comes at once: “Why this learning rate?” Whoever cannot answer has lost more than the project.
:::

- **Fifteen notebooks named Untitled.** Hide what is not finished. The weakest piece sets the impression.
- **Data that you may not use.** Photos of strangers, copied texts, data of your employer. If in doubt, leave it out.
- **Only pictures of results, no way to check.** A small page to try out is best. It can calculate in the browser and costs nothing.
- **Never finished.** Set a date. On this day, version 1 goes online, with its faults.

## Try it yourself

```exercise
{"id":"rival","level":1,"q":"Your model is wrong by 1.9 minutes on average, the simple rule by 2.8. By how many percent is your model better? Whole numbers.","answer":32,"tolerance":0.6,"slips":[{"value":47,"say":"Divide by the error of the simple rule, 2.8, not by your own."},{"value":90,"say":"0.9 minutes is the difference. What share of 2.8 is it?"}],"hints":["$(2.8 - 1.9) / 2.8$"],"solution":["$0.9 / 2.8 = 0.32$, so $32$% less error. This is a sentence for the top of the page."]}
```

```exercise
{"id":"always-no","level":2,"q":"In your data, 940 of 1,000 cases are “no”. Your model gets 955 right. How many percent of the mistakes of the rival “always no” does it avoid?","answer":25,"tolerance":0.3,"slips":[{"value":1.5,"say":"That is the gain in points of accuracy. Compare the mistakes: 60 and 45."},{"value":75,"say":"That is the share of mistakes that remain."}],"hints":["“Always no” makes 60 mistakes.","Your model makes 45."],"solution":["$(60 - 45) / 60 = 0.25$, so $25$%. “95.5% accuracy” sounds larger, but this number is honest."]}
```

```exercise
{"id":"plan","level":3,"q":"You plan a project for 40 hours. From experience, everything takes 1.5 times as long, and writing it up takes 6 hours more (this estimate is right). You have 5 hours a week. After how many whole weeks is it online?","answer":14,"tolerance":0.4,"slips":[{"value":8,"say":"That would be the plan without the experience, and without the writing."},{"value":13,"say":"66 / 5 is 13.2. After 13 weeks it is not quite finished."}],"hints":["$40 \\times 1.5 + 6 = 66$ hours","Divide by 5 and round up."],"solution":["$66 / 5 = 13.2$, so $14$ weeks. If this is too long, make the question smaller, and not the week longer."]}
```

**A larger challenge.** Write the README **before** you write the code. Leave gaps for the numbers. If you cannot fill in the line “compared with what”, then the question is not ready yet.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Which portfolio is more convincing?","options":[
  {"t":"Twelve notebooks with well-known datasets","why":"Everybody has these. They show practice, but not you."},
  {"t":"Two finished projects with your own question, a fair test and a section about limits","ok":true,"why":"They show that you can ask, finish, test and explain."},
  {"t":"A list of forty certificates","why":"Certificates show that you have watched something. Projects show that you can do it."}]},
 {"id":"q2","q":"Your project failed: the model is no better than the simple rule. What now?","options":[
  {"t":"Delete it","why":"Then a careful experiment is lost."},
  {"t":"Choose another test until it looks better","why":"This is exactly what an experienced reader looks for."},
  {"t":"Publish it, and explain what you tried and why it may not have worked","ok":true,"why":"An honest “no” with a clean test is worth more than an unbelievable “yes”."}]},
 {"id":"q3","q":"What belongs into the first ten lines of a README?","options":[
  {"t":"The question, the result and what it is compared with","ok":true,"why":"Many visitors do not read any further. These three things have to arrive."},
  {"t":"The list of all packages","why":"It is needed, but further down, or in its own file."},
  {"t":"Your curriculum vitae","why":"It belongs somewhere else. Here the work speaks."}]}
]
```

## Summary

- Three finished pieces beat fifteen half ones. Your own question beats a well-known dataset.
- Question, result and rival belong at the top. A section about limits builds trust.
- One command has to be enough to start it.
- Say openly which help you had, and be able to explain every line.

## Further reading

- GitHub, [About READMEs](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes): where the page appears, and how
- [Choose a licence](https://choosealicense.com/): in one minute, in plain words
- [Pro Git](https://git-scm.com/book/en/v2): the free book for the tool that everybody uses
