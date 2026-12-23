## What are we learning?

What is asked in interviews about machine learning, and how to practise so that you can think aloud when it counts.

After this lesson you can:

- name the five kinds of conversations and prepare for each one,
- answer an open question in a clear order,
- say “I do not know” in a way that speaks for you,
- practise with a method that really stays in your memory.

## Why does it matter?

You understand gradient boosting. Then somebody asks: “Explain it to me”, and your head is empty. That is normal. **Understanding** something and **saying** it are two abilities, and most people only practise the first. The good news: the second one can be trained like a sport, ten minutes a day. And you profit from it even without an interview, since whoever can explain something simply has really understood it.

## The idea in plain words

An interview is not an examination in which each wrong answer costs points. The person opposite wants to know: how will it be to solve a problem together with you? So they want to hear how you **think**. A silent correct answer helps them less than a loud half one with a good path.

::: analogy Driving lessons with a stranger
You sit next to somebody who drives. If they say, “there is a child on the pavement, I am slowing down”, you relax, even if the car jerks a bit. If somebody drives silently and perfectly, you do not know whether they have seen the child. Say what you see.
:::

## The five conversations

| Conversation | What it is about | How to practise |
|---|---|---|
| Foundations | Overfitting, metrics, bias and variance, how a model learns | The cards below, aloud |
| Programming | A small task in Python, sometimes a method from scratch | [Practice tasks](#/practice), with a clock |
| Data and statistics | A strange result: what is going on? | The lessons on [errors](#/learn/error-analysis) and [experiments](#/learn/designing-experiments) |
| Design of a system | “Build a recommendation for a shop” | The order below |
| You and your projects | What did you do, and what went wrong? | Three stories, written down |

Not every company does all five. Ask beforehand what to expect. This is a normal question, and nearly always gets an answer.

## See it happen

@lab interview

1. Take three cards. Speak your answer **aloud** before you open the points.
2. Tick only what you really said, not what you thought.
3. Come back tomorrow. The cards that were difficult come first.

## How to answer an open question

“How would you predict which customers will leave?” There is no right answer. But there is a good order:

1. **Ask back.** What happens with the prediction? Who calls these customers, and how many can they call? What does “leave” mean exactly?
2. **Say what is measured.** “If you can call 200 customers a week, then what counts is how many of these 200 really would have left.”
3. **Begin simply.** “First I would take a rule: whoever has not logged in for 30 days. Then logistic regression.”
4. **Talk about the data.** Which columns, from which time? What do we know **on the day of the prediction**, and what only later?
5. **Test honestly.** Split by time, compare with the simple rule.
6. **Think about daily use.** How often is it trained again, how do we notice that it is getting worse?
7. **Name a weakness of your own plan**, before the other one does.

Whoever begins with step 5 or with a neural network has skipped the most important part.

::: check Somebody asks: “Our model has an accuracy of 99%. Is that good?” What is your first sentence?
A question back: “How frequent is the rarer class?” If 1% of all cases are fraud, then “never fraud” has 99% as well.
:::

## When you do not know

Do not guess, and do not talk around it. This works: “I do not know this method. I know something similar: … From its name I would suspect that … Is that right?” You show honesty, a bridge, and thinking. Everybody who has ever worked with others knows how valuable a colleague is who says early that they do not know something.

## Stories about your projects

Write down three stories before the conversation, ten sentences each. In each of them there should be a **difficulty**:

- What was the question, and why was it worth asking?
- What did you expect, and what happened?
- What did you change then?
- How do you know that it worked, and what would you do differently today?

“Everything went smoothly” is not a story. “My model was too good, and after two days I found the leak” is a very good one.

## Practising so that it stays

Reading answers again and again feels like learning, but little of it remains. Two things work far better, and psychologists have confirmed them many times: **trying to remember** before you look, and **leaving time in between**. The laboratory above does both. A card that you know comes back after 1, 3, 7, 16 and then 35 days. One that you do not know comes back tomorrow.

## Common mistakes

::: mistake Learning answers by heart
The person opposite only has to ask “why?”, and the text is over. Learn the reasons, and an example of your own for each one. Then you can answer in a hundred ways.
:::

- **Starting to write at once.** First repeat the task in your own words and give a small example. Half of all failures are answers to another question.
- **Being silent for five minutes.** Say what you are thinking about, even if it is a dead end.
- **Not having any questions.** Ask: “What does somebody in this position do on a normal Tuesday?” or “How do you notice that a model has got worse?” The answers tell you a lot.

## Try it yourself

```exercise
{"id":"fraud","level":1,"q":"A typical quick question: 2% of all payments are fraud. Somebody always says “no fraud”. How many percent accuracy does this reach?","answer":98,"tolerance":0.01,"slips":[{"value":2,"say":"That is the share on which it is wrong."},{"value":50,"say":"It does not toss a coin. It is right on every harmless payment."}],"hints":["It is right on all payments that are not fraud."],"solution":["$100 - 2 = 98$%, and it finds not a single fraud."]}
```

```exercise
{"id":"precision","level":2,"q":"A model raises 50 alarms. 30 of them are real frauds. In total there were 120 frauds. How large is the recall, in percent?","answer":25,"tolerance":0.1,"slips":[{"value":60,"say":"That is the precision: the share of the alarms that were right."},{"value":41.7,"say":"50 of 120 compares alarms with frauds. Only the 30 hits count."}],"hints":["How many of the 120 frauds were found?"],"solution":["$30 / 120 = 0.25$, so $25$%. Precision and recall are asked in almost every first conversation. Have an example of your own ready."]}
```

```exercise
{"id":"estimate","level":3,"q":"A thinking question: a service gets 10 million requests a day. At the busiest hour, the load is three times the average. One server answers 50 requests per second and should be busy for at most 60%. How many servers do you need? Round up.","answer":12,"tolerance":0.4,"slips":[{"value":4,"say":"That is for the average hour. In the busiest hour, it is three times as much."},{"value":7,"say":"The servers should only be busy for 60%, so each one handles 30 requests per second."}],"hints":["$10{,}000{,}000 / 86{,}400 = 116$ per second on average","Busiest hour: about 347. Each server handles $50 \\times 0.6 = 30$."],"solution":["$347 / 30 = 11.6$, so $12$ servers. In an interview, the way counts, not the last digit. Say each assumption aloud."]}
```

**A larger challenge.** Ask a friend to put five questions to you from the cards, and record yourself. Listen to it once. It is unpleasant, and it helps more than ten hours of reading.

## Check your understanding

```quiz
[
 {"id":"q1","q":"“Design a system that recommends films.” What do you do first?","options":[
  {"t":"Draw a neural network","why":"Nobody knows yet what it should be good for."},
  {"t":"Ask what the recommendation is for, and how success is measured","ok":true,"why":"All further decisions hang on this. It also shows that you think of the people first."},
  {"t":"Name five libraries","why":"Tools come at the end."}]},
 {"id":"q2","q":"You are asked about a method that you have never heard of. What helps most?","options":[
  {"t":"Saying that you do not know it, and building a bridge to something similar","ok":true,"why":"Honest, and it shows how you deal with something new."},
  {"t":"Talking quickly about something else","why":"This is noticed at once."},
  {"t":"Ending the conversation","why":"One gap is no problem. Nobody knows everything."}]},
 {"id":"q3","q":"Which way of practising stays longest in the memory?","options":[
  {"t":"Reading the answers five times on one evening","why":"It feels good, and is mostly gone after a week."},
  {"t":"Marking the important words in colour","why":"This helps to find them again, not to remember them."},
  {"t":"Answering from memory first, then checking, again after some days","ok":true,"why":"Remembering is the exercise. The time in between makes it strong."}]}
]
```

## Summary

- Interviews test how you think together with others. So think aloud.
- For open questions: goal, measure, simple start, data, honest test, daily use, weakness.
- “I do not know, but I would suspect…” is a good answer.
- Remember first, then check, and leave days in between.

## Further reading

- Chip Huyen, [Introduction to machine learning interviews](https://huyenchip.com/ml-interviews-book/): free, with hundreds of questions
- Google, [Machine learning glossary](https://developers.google.com/machine-learning/glossary): good for checking your own words
- Roediger and Karpicke, [Test-enhanced learning](https://doi.org/10.1111/j.1467-9280.2006.01693.x) (2006): why remembering beats rereading
