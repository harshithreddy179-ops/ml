## What are we learning?

How people without a doctorate get into research: what is expected, how to write to a researcher, and what an internship is good for.

After this lesson you can:

- decide whether research is the right thing for you to try,
- choose a small question that one person can answer in four weeks,
- write a short letter that is likely to be answered,
- judge an offer, and recognise those that only want your money.

## Why does it matter?

From the outside, research looks like a closed door: professors, papers, difficult words. But behind this door, people constantly look for help. There are experiments to be repeated, data to be checked, code to be tidied. Whoever can do such work reliably, and asks good questions, is welcome. The most common reason why nobody gets in is not a lack of talent. It is a letter that could have been sent to anyone.

## The idea in plain words

Research is not about knowing a lot. It is about **finding something out**, without knowing beforehand whether it will work. Most ideas fail. A normal week consists of an experiment that does not work, a mistake that you find on Thursday, and a small new question on Friday. If this sounds exciting to you, and not only the finished paper, then try it.

An internship is a trial for both sides. You see how it feels. They see how you work. Nobody expects you to have a brilliant idea. They expect that you keep agreements, note what you do, and say it when you are stuck.

::: analogy The field guide
Nobody becomes a bird expert by reading about birds. One goes along with somebody who knows them. For the first weeks, one carries the bag, counts, and writes down numbers. Then one day one says: “This one sounds different.” That is the beginning.
:::

## What helps before you ask

From most to least useful:

1. **One rebuilt result**, with code, that others can start. The lesson on [reproducing papers](#/learn/reproducing-and-benchmarks) and the [project](#/projects/reproduce-a-paper) show the way.
2. **A small experiment of your own**, even with the result “it does not help”. Four pages with a plan, a table and the limits.
3. **Solid mathematics** in the part that the group uses. Not everything, but this part well.
4. **Good code.** Many groups have more ideas than people who can program reliably.
5. Good marks. They help with official programmes. In a direct talk, the first four count for more.

## A question of the right size

The most common mistake is a question that is too large. “How can AI become more reliable?” is a life’s work. Make it smaller until it fits into four weeks:

| Too large | Good |
|---|---|
| Make language models more honest | Does a small model admit more often that it does not know something if three examples in the prompt do so? |
| Better optimizers | Does the warm-up still help if the batch is as small as 16? On two datasets, five seeds each |
| AI for medicine | Does our digit classifier get worse if the pictures come from another scanner, and does new scaling repair it? |

A good small question has an answer in any case. Yes and no are both interesting.

## The letter

Researchers get many letters, and most are the same. Yours has to show within ten lines that you have read **something of theirs** and have done **something yourself**.

```text A letter of 120 words (an invented example)
Subject: Your paper on small batches: a repetition, and a question

Dear Dr. Rao,

I rebuilt the first experiment of your 2025 paper on warm-up. With five
seeds I got 91.2% (spread 0.4), you report 91.5%, so it fits. The code
is here: <link>.

One thing surprised me: with a batch of 16, the warm-up made no
difference for me (table 2 in my notes). Did you see this, too?

I study computer science in the third year and would like to work on
such questions for ten hours a week from June. Is there an experiment
in your group that I could help with?

Thank you for the clearly written paper.
Asha N.
```

What works here: a concrete result, an honest question, a clear offer with hours, and it can be read in one minute. Choose five people and write five different letters. No answer? Ask once more after two weeks, politely. Then let it go. Mostly it means “no time”, and not “not good enough”.

::: check What is missing in this letter? “Dear Sir or Madam, I am very interested in AI and a fast learner. Please find attached my CV. I am ready for any project.”
Everything that belongs to **them**. It could go to a thousand people, and that is how it is read. No work, no question, no sign that anybody has read a paper.
:::

## Where to look

- **At your own university.** Go to the talks, ask a question, and speak to the doctoral students. They have the least time and the most work to give away. This is the most common way.
- **Official programmes.** Many universities and institutes have summer programmes. The deadlines are often half a year before the start, sometimes even more. Make a list in autumn.
- **Companies.** Research internships in large laboratories mostly go to doctoral students. Internships as an engineer in a research team are more open.
- **Open groups on the internet.** Some research communities work in public, and everybody can help. They have no entrance examination, only work.

## Common mistakes

::: mistake Paying for an internship
Some offers promise a “research internship” or a “published paper” for a fee. Real research groups do not take money from their helpers. A paper that you can buy is worth nothing, and can damage your name. If somebody asks for money, walk away.
:::

- **Waiting until you know enough.** Nobody knows enough. Begin with the smallest thing that you can rebuild.
- **Hiding mistakes.** You found an error in your own result from last week? Say it on the same day. Trust is what everything rests on here.
- **Not writing anything down.** After three months, nobody remembers why run 41 was special.

## Try it yourself

```exercise
{"id":"letters","level":1,"q":"You write 12 personal letters. Suppose one in six is answered. How many answers do you expect?","answer":2,"tolerance":0.05,"slips":[{"value":6,"say":"One in six, not one in two."}],"hints":["$12 / 6$"],"solution":["$12 / 6 = 2$ answers. The one in six is only an assumption. But expect silence, and do not take it personally."]}
```

```exercise
{"id":"budget","level":2,"q":"Your small question needs 2 methods, 2 datasets and 5 seeds. One run takes 25 minutes. How many hours does your computer need? One decimal place.","answer":8.3,"tolerance":0.1,"slips":[{"value":3.75,"say":"Multiply the choices, do not add them: 2 · 2 · 5."},{"value":500,"say":"These are minutes."}],"hints":["$2 \\times 2 \\times 5 = 20$ runs"],"solution":["$20 \\times 25 = 500$ minutes, that is $8.3$ hours. It fits into one night. This is a question of the right size."]}
```

```exercise
{"id":"calendar","level":3,"q":"An internship starts on 1 June. The deadline is 7 months before. For the application you want to show a rebuilt result, which takes you 60 hours at 5 hours a week. How many weeks before the start date do you have to begin at the latest? (1 month = 4.35 weeks, round up.)","answer":43,"tolerance":0.6,"slips":[{"value":12,"say":"That is only the work. The deadline lies 7 months before the start."},{"value":31,"say":"That is only the time between the deadline and the start."}],"hints":["$7 \\times 4.35 = 30.45$ weeks","$60 / 5 = 12$ weeks"],"solution":["$30.45 + 12 = 42.45$, so $43$ weeks, in early August of the year before. Most people begin in March, and wonder."]}
```

**A larger challenge.** Choose one paper from the [reading list](#/research) that you could rebuild in small, and write the letter that you would send afterwards. Leave gaps for the numbers. Now you know what to build.

## Check your understanding

```quiz
[
 {"id":"q1","q":"What convinces a research group most?","options":[
  {"t":"A list of online courses","why":"It shows interest, but not how you work."},
  {"t":"A rebuilt result with code that they can start","ok":true,"why":"This is a sample of exactly the work that they have to give away."},
  {"t":"A letter with many compliments","why":"Nice to read, but it proves nothing."}]},
 {"id":"q2","q":"Which question fits into four weeks?","options":[
  {"t":"How does intelligence arise?","why":"Wonderful, for a lifetime."},
  {"t":"Which optimizer is the best?","why":"Best for what? This has no end."},
  {"t":"Does dropout of 0.1 still help this small network if there is twice as much data?","ok":true,"why":"One change, one measure, and an answer in any case."}]},
 {"id":"q3","q":"You get an offer: “Published paper in 8 weeks, only 400 dollars.” What do you do?","options":[
  {"t":"Decline","ok":true,"why":"Real research does not sell papers. Something like this can follow you for years."},
  {"t":"Accept, a paper is a paper","why":"Experienced people recognise such journals at first sight."},
  {"t":"Ask for a discount","why":"The price is not the problem."}]}
]
```

## Summary

- Research means finding out, and mostly failing. Try whether you like exactly this.
- A rebuilt result is the best ticket. A small own question is the second best.
- A good letter shows something of theirs, something of yours, and a clear offer.
- Deadlines are early. Never pay for a paper or an internship.

## Further reading

- Richard Hamming, [You and your research](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html): a famous talk about how to choose problems
- Chris Olah, [Research taste exercises](https://colah.github.io/notes/taste/): small exercises for finding good questions
- S. Keshav, [How to read a paper](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf): the three rounds
