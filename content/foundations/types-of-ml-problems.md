## What are we learning?

How to look at a real problem and say which kind of machine learning fits it, or that none does. No code and no formulas are needed today. This is the skill that decides whether the rest of the work is worth doing.

After this lesson you can:

- ask the two questions that sort almost every machine learning problem,
- tell regression from classification, even when the answer is made of digits,
- turn a vague wish into a prediction that somebody can act on.

## Why does it matter?

Most tools in this field answer one of a handful of questions. If you turn “we want happier customers” into “predict which customers will cancel next month”, there is a well-known set of methods waiting for you. If you cannot, no algorithm will help.

## The idea in plain words

Ask two questions, in this order.

**1. Do past examples come with the answer you want?**

- Yes: this is [[supervised-learning|supervised learning]]. The answer is called the [[label]].
- No, there are only examples: [[unsupervised-learning|unsupervised learning]] can look for groups or oddities, but nobody can mark its work.
- There are no examples yet, but you can act and see what happens: [[reinforcement-learning|reinforcement learning]].

**2. If there is an answer, what does it look like?**

- A number on a scale: [[regression]]. Minutes late, tonnes of rice, tomorrow’s temperature.
- One of a few categories: [[classification]]. Spam or not, which of ten digits.

::: check A weather service predicts “rain: yes or no”, and another predicts “millimetres of rain”. Same problem?
The same sky, but two kinds of problem. Yes or no is a category, so the first is classification. Millimetres are a quantity on a scale, so the second is regression. *You* choose which one to ask for, and the choice depends on what you want to decide with it.
:::

::: analogy Three ways to learn cooking
With a teacher who tastes every dish and says what is right, you learn from answers. That is supervised learning.

Alone in a market with a hundred unknown spices, you can still sort them by smell. That is unsupervised learning.

Running a street stall, you try things and watch what sells. Some ideas pay off only weeks later. That is reinforcement learning.
:::

The analogy is weaker here: a cook understands food. These programs only adjust numbers to match a goal you wrote down, so a badly chosen goal is learned just as faithfully as a good one.

## See it happen

Ten situations. Choose before you read the explanation.

@lab sorter

## Where AI, ML and deep learning fit

These words are nested, not rivals.

| Term | Means | Example that is not in the next row |
|---|---|---|
| [[artificial-intelligence\|Artificial intelligence]] | Any technique that makes a machine behave as if it reasons | A chess program with hand-written rules |
| [[machine-learning\|Machine learning]] | AI that improves from data | A decision tree for loan approval |
| [[deep-learning\|Deep learning]] | ML with many-layered neural networks | Reading a photo or a sentence |

On a table with a few thousand rows, the middle row often beats the bottom one, costs less, and is easier to explain.

## A worked example

A clinic says: “Many patients do not come to their appointments. Can AI help?”

1. **What decision would change?** Reception can phone 20 people a day. So the useful output is a ranking of who most needs a call.
2. **Is there a past answer?** Yes. Every old appointment is marked *came* or *did not come*. Supervised.
3. **What shape is the answer?** Two categories, and a probability to rank by. Classification.
4. **What is known at the time?** Age, distance, days since booking, past absences. *Not* the reason written down afterwards. Using that would be cheating with information from the future.
5. **What is the simplest rival?** “Phone everyone who missed their last appointment.” If a model cannot beat that rule, use the rule.

Step 4 catches more failed projects than any other. Step 5 catches most of the rest.

::: check The clinic also stores “reminder call made: yes or no”. May the model use it?
It depends on when it is known. If the ranking is made *before* the calls, this column does not exist yet for tomorrow’s patients, so it must not be used. Always imagine yourself at the moment of the decision, with only the facts that are on the table then.
:::

## What machine learning cannot do

- **Know what was never recorded.** If nobody wrote down the distance to the clinic, no method will recover it.
- **Tell causes from coincidences.** A model may learn that patients with umbrellas come more often. Handing out umbrellas will not help.
- **Stay right when the world changes.** It assumes tomorrow resembles the examples.
- **Be fair by itself.** It repeats the habits in its data, including the bad ones.

## Common mistakes

::: mistake Starting from the method
“We want to use a neural network” is not a problem. Start from the decision that will be made differently, then work back to the prediction it needs.
:::

- **Calling every number a regression.** A postcode is made of digits, yet 500 is not twice 250. It is a category.
- **Using clusters as if they were facts.** A clustering method always returns groups, even from pure noise.
- **Forgetting the option of no model.** If an exact rule exists, write the rule.

## Try it yourself

```exercise
{"id":"number","level":1,"q":"Here are six questions. How many of them are regression problems?\n(1) How warm will it be tomorrow at noon? (2) Is this mail spam? (3) How many minutes late will the train be? (4) Which of five products will a customer buy next? (5) What will this flat cost? (6) Which bus line does this passenger use?","answer":3,"tolerance":0.001,"slips":[{"value":4,"say":"Careful with the bus line. It has a number, but line 20 is not twice line 10. It is a name."},{"value":2,"say":"Look again for answers that are quantities: degrees, minutes, money."}],"hints":["Regression predicts a quantity on a scale.","Would it make sense to average two answers? Then it is a quantity."],"solution":["Degrees (1), minutes (3) and a price (5) are quantities, so there are 3 regression problems.","Spam (2), the product (4) and the bus line (6) are categories."]}
```

```exercise
{"id":"rows","level":2,"q":"A shop has 36 months of daily sales for 12 branches and wants to predict tomorrow’s sales in each branch. One row is one branch on one day. Using 30 days per month, how many rows are there?","answer":12960,"tolerance":0.5,"slips":[{"value":1080,"say":"That is the number of days. Each day has one row for every branch."},{"value":432,"say":"That is branch-months. The records are daily."}],"hints":["How many days are there in total?","36 × 30 days, and 12 rows for each day."],"solution":["$36 \\times 30 = 1080$ days.","$1080 \\times 12 = 12960$ rows. Saying what one row is comes before any modelling."]}
```

```exercise
{"id":"rival","level":3,"q":"In a clinic, 20 out of 100 patients do not come. Reception can phone 20 people a day. The simple rule “phone those who missed their last appointment” reaches 9 of the 20. A model reaches 13. How many percentage points more of all missing patients does the model reach?","answer":20,"tolerance":0.01,"slips":[{"value":4,"say":"That is the number of patients. The question asks for the share of the 20 who do not come."},{"value":44.4,"say":"That is how much better the model is *relative to the rule*. The question asks for the difference between two shares."}],"hints":["The rule reaches 9 of 20, the model 13 of 20.","$9/20 = 45\\%$."],"solution":["The rule reaches $9/20 = 45\\%$, the model $13/20 = 65\\%$.","The difference is 20 percentage points. Without the simple rule as a rival, 65% would have been a number without a meaning."]}
```

**A larger challenge.** Take a problem from your own life or work. Write one sentence for each of the five steps in the worked example. If you get stuck at step 2, you have found the real task: collecting examples.

## Check your understanding

```quiz
[
 {"id":"q1","q":"A music app groups listeners by habits, with no categories decided in advance. This is","options":[
  {"t":"classification, because each listener ends in a group","why":"In classification the groups are known beforehand and past examples carry them."},
  {"t":"unsupervised learning","ok":true,"why":"There are no answers to learn from. The groups are discovered."},
  {"t":"regression, because habits are numbers","why":"The inputs are numbers, but there is no number to predict."}]},
 {"id":"q2","q":"Which target makes the problem a regression?","options":[
  {"t":"Whether a parcel arrives late","why":"Late or not late is a category."},
  {"t":"The courier company’s phone number","why":"It is made of digits, but adding or averaging phone numbers means nothing."},
  {"t":"How many hours the parcel takes","ok":true,"why":"A quantity on a scale, where 10 is more than 5 by a meaningful amount."}]},
 {"id":"q3","q":"A model predicts whether a loan will be repaid, using “number of reminder letters sent”. What is wrong?","options":[
  {"t":"Reminders are sent after trouble starts, so the fact is not known when the loan is decided","ok":true,"why":"This is called leakage. It gives splendid scores in testing and is useless in practice."},
  {"t":"Letters cannot be counted","why":"They can. The trouble is when the count becomes known."},
  {"t":"It should be regression","why":"Repaid or not is a category. The problem is the input."}]},
 {"id":"q4","q":"When is machine learning the wrong tool even with plenty of data?","options":[
  {"t":"When the answer is a category","why":"Classification is one of its most common uses."},
  {"t":"When the data is a table","why":"Tables are where much working ML lives."},
  {"t":"When an exact rule already gives the answer","ok":true,"why":"Tax, calendars and unit conversion need no examples, and a learned version adds errors."}]}
]
```

## Summary

- First ask whether examples come with answers, then whether the answer is a number or a category.
- Write down what one row is, what is known at prediction time, and which simple rule you must beat.
- Clusters are suggestions, predictions are not causes, and sometimes the best model is an `if` statement.

## Further reading

- [scikit-learn: choosing the right estimator](https://scikit-learn.org/stable/machine_learning_map.html), a flow chart that asks the same questions.
- [Google: rules of machine learning](https://developers.google.com/machine-learning/guides/rules-of-ml), whose first rule is not to be afraid of launching without machine learning.
