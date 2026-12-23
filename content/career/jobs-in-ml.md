## What are we learning?

What people with machine learning in their job title really do all day, and how to find out which of these jobs fits you.

After this lesson you can:

- describe five kinds of work and what each one demands,
- read a job advert and see which kind it really is,
- tell what this course gives you, and what it cannot give you,
- plan your next year with honest hours.

## Why does it matter?

“I want to do something with AI” is a wish, not yet a plan. Behind the same title there can be very different days. One “data scientist” writes database queries and talks to the marketing team. Another trains networks. A third is really a software engineer. If you know what you are aiming at, you can stop learning everything at once. And you will notice earlier that an advert promises something else than its title.

## The idea in plain words

Imagine the way of a model from the question to the user. At each point stands another person:

| Kind of work | The central question | A typical week |
|---|---|---|
| Data scientist | What does the data tell us, and what should we do? | Queries, plots, an experiment, a talk with people who are not technical |
| ML engineer | How does the model work reliably, every day? | Code, tests, services, monitoring, reviewing the code of others |
| Applied scientist | Which method solves this problem of our product? | Reading papers, trying things out, comparing carefully, working with engineers |
| Researcher | What does nobody know yet? | Ideas that mostly fail, experiments, writing, discussing |
| ML systems engineer | How does it become ten times faster or cheaper? | Measuring, memory, graphics cards, networks between machines |

In a small company, one person does three of these jobs. In a large one, each has its own team. The words on the door change, the work behind it less.

::: analogy A restaurant
The data scientist finds out what the guests like. The applied scientist invents the new dish. The ML engineer makes sure that it tastes the same on each evening, two hundred times. The systems engineer builds the kitchen. The researcher asks whether one could cook without fire. A small snack bar has one person for all of it.
:::

## See it happen

@lab roles

1. Sort the ten adverts. Look mainly at the verbs: analyse, deploy, publish, profile.
2. Which advert sounded different from what its title promised?
3. Choose the one that you would like most. Which skill in it do you lack today?

## Foundations are not yet a profession

This is important, so we say it clearly. **Finishing this course does not make you an ML engineer.** It gives you foundations. Ready for a job is more than that.

| Foundations (you can get them here) | Professional readiness (you cannot) |
|---|---|
| Explain, build and test models | Data that nobody has cleaned, whose columns nobody can explain |
| Read papers and check them | Working for months on a code base written by others |
| Know what can go wrong in operation | Having repaired something at night that was really broken |
| Small projects with a clear goal | Finding out what the goal is at all |
| Know the words | Convincing people who have other worries |

You get the right column only by doing: your own projects with real data, contributions to the projects of others, internships, a first job in the neighbourhood of what you want. Many people do not enter machine learning directly, but through data analysis or software development. This is no detour. Good software habits are what most beginners in this field lack.

And one honest word about chance: how many jobs there are, and where, changes from year to year, and from country to country. We do not know what it will be like when you look. Official statistics, such as those of the US Bureau of Labor Statistics below, are more reliable than headlines.

## Reading an advert

Adverts are wish lists. Often one person has collected what five people wanted. Read them in this order:

1. **What will you do?** The verbs in the section “your tasks”. Ignore the title.
2. **What do they need on the first day?** Usually two or three things. Those that appear at the top, or more than once.
3. **What is only nice to have?** Mostly the long list at the end.
4. **What is missing?** Is there no word about data, colleagues or the goal? Then ask.

If you have two thirds of what matters, apply. The rest can be learned, and the others do not have it either.

::: check An advert is called “AI Scientist”. The tasks: “maintain our data pipelines, improve our API, set up monitoring”. Which job is it?
ML engineer, maybe even data engineer. There is no research in it. That is not bad. It is only good to know before.
:::

## Common mistakes

::: mistake Learning forever, and never showing anything
One more course, one more book, and then I will be ready. This moment never comes. Begin to show things after three months: a small project, a page about it, a repaired sentence in the documentation of a library.
:::

- **Learning only models.** Nearly every one of these jobs needs Git, SQL, clean Python and clear writing. This site does not teach SQL. Learn it on the side, it takes a few weekends.
- **Aiming at research because it sounds noble.** Most research positions expect a doctorate or published work. If you love building things, you will be happier as an engineer.
- **Comparing yourself with profiles on the internet.** You see the ten best days of other people, never the three hundred others.

## Try it yourself

```exercise
{"id":"hours","level":1,"q":"You have 6 hours a week, 48 weeks a year. How many hours is that in one year?","answer":288,"tolerance":0.5,"slips":[{"value":312,"say":"That would be 52 weeks. Everybody gets ill or needs a holiday."}],"hints":["$6 \\times 48$"],"solution":["$6 \\times 48 = 288$ hours. That is enough for one direction with projects, not for all modules of this site."]}
```

```exercise
{"id":"split","level":2,"q":"You plan 288 hours. Half of it is for lessons, one third for your own projects, and the rest for practising interviews and writing. How many hours is the rest?","answer":48,"tolerance":0.5,"slips":[{"value":96,"say":"That is the third for projects."},{"value":144,"say":"That is the half for lessons."}],"hints":["$1 - \\frac12 - \\frac13 = \\frac16$"],"solution":["$288 / 6 = 48$ hours, one hour a week."]}
```

```exercise
{"id":"apply","level":3,"q":"Suppose that each application leads to an interview with a chance of 5%, independently of the others. How many applications do you need so that the chance of at least one interview is above 90%?","answer":45,"tolerance":0.4,"slips":[{"value":18,"say":"18 · 5% = 90% is not how chances add up. Calculate the chance of getting none at all."},{"value":44,"say":"With 44 it is 89.5%, just not enough."}],"hints":["None at all: $0.95^n$. It has to fall below 0.1.","$n = \\ln 0.1 / \\ln 0.95$"],"solution":["$\\ln 0.1 / \\ln 0.95 = 44.9$, so $45$. The 5% are only an example. But the calculation shows why ten refusals say nothing about you."]}
```

**A larger challenge.** Collect ten adverts that you would like, from your own region. Write each demanded skill on a list, and count. The three most frequent ones that you lack are your plan for the next three months. The [career page](#/career) puts them into a year.

## Check your understanding

```quiz
[
 {"id":"q1","q":"Who makes sure that a model still works well on a Sunday in six months?","options":[
  {"t":"The researcher","why":"They work on questions that nobody has answered yet."},
  {"t":"The ML engineer","ok":true,"why":"Reliable operation, tests and monitoring are the core of this job."},
  {"t":"Nobody, a finished model keeps on working","why":"In the lesson on concept drift you have seen how wrong this is."}]},
 {"id":"q2","q":"What does this course not give you?","options":[
  {"t":"Experience with a large code base written by other people","ok":true,"why":"You only get this by working together with others, for example in open source."},
  {"t":"An understanding of how models learn","why":"This is exactly what it is for."},
  {"t":"The ability to test a model honestly","why":"This runs through nearly all lessons."}]},
 {"id":"q3","q":"An advert lists 14 skills. You have 9 of them, among them the three at the top. What do you do?","options":[
  {"t":"Learn the other five first","why":"By then, the position will be taken. Nobody has all 14."},
  {"t":"Claim to have all of them","why":"It will come out after two questions, and then nobody believes the rest either."},
  {"t":"Apply, and say openly what you are still learning","ok":true,"why":"Adverts are wish lists. The core counts, and honesty does, too."}]}
]
```

## Summary

- Five kinds of work: finding out, building reliably, adapting, discovering, speeding up.
- Read the verbs of an advert, not its title.
- Foundations and readiness for a job are two things. The second one only comes by doing.
- Plan with honest hours, and show things early.

## Further reading

- US Bureau of Labor Statistics, [Data scientists](https://www.bls.gov/ooh/math/data-scientists.htm): what they do and what is expected, from official statistics
- Google, [Rules of machine learning](https://developers.google.com/machine-learning/guides/rules-of-ml/): how ML engineers think
- Chip Huyen, [Introduction to machine learning interviews](https://huyenchip.com/ml-interviews-book/): a free book. Its first chapter describes the roles in detail
