// [title, module it needs, what you do, id once it is open]. Open projects live in content/projects/<id>.md.
export const PROJECTS = [
  ['First steps', 'Plain Python, then one real dataset. No machine learning yet.', [
    ['The guessing game, played backwards', 'm2', 'The computer guesses your number. Make it need as few questions as possible, and prove it.', 'guessing-game'],
    ['Expense tracker', 'm2', 'Record spending in a file, survive bad input, and report where the money goes.', 'expense-tracker'],
    ['Fingerprint of a text', 'm2', 'Tell who wrote a passage by counting words. A first taste of text data.', 'text-fingerprint'],
    ['What separates three penguins?', 'm2', 'Investigate a real dataset and write a one-page answer with two charts.', 'penguin-report']]],
  ['Beginner', 'Your first finished pieces of work, on small clean datasets.', [
    ['House price prediction', 'm5', 'Predict prices of flats, such as those in Bengaluru, from size, rooms and location, and explain each error you make.', 'house-prices'],
    ['Titanic survival', 'm6', 'A famous small table with gaps in it. Who survived, and what may you conclude?', 'titanic'],
    ['Student performance prediction', 'm5', 'Find out which habits predict marks, and which only seem to.', 'student-marks'],
    ['Spam classification', 'm6', 'Separate spam from real messages by counting words.', 'spam-filter'],
    ['Language detection', 'm7', 'Name the language of a sentence from its letters alone.', 'language-detection'],
    ['Movie recommendation system', 'm12', 'Suggest films using nothing but who liked what, and find an answer for newcomers.', 'film-recommender'],
    ['Iris classification', 'm7', 'The classic three-flower dataset, done properly with a held-out test.', 'iris']]],
  ['Intermediate', 'Messier data, and mistakes that cost different amounts.', [
    ['Customer churn prediction', 'm10', 'You may call 100 of 1,000 customers. Find those who are about to leave, and the trap in the data.', 'customer-churn'],
    ['Loan approval and credit risk', 'm10', 'Decide which simulated loans to accept so that a bank earns most, then check whether the rule is fair.', 'loan-approval'],
    ['Ride cancellation', 'm10', 'Predict which bookings will be cancelled in simulated ride data, using only what is known in time.', 'ride-cancellation'],
    ['Finding customer groups', 'm8', 'Cluster shoppers, flatten the data into two dimensions, and argue that the groups are real.', 'customer-groups'],
    ['Hate speech detection', 'm10', 'A hard problem of definitions as much as models. Measure who gets wrongly flagged.', 'hate-speech'],
    ['Fraud detection', 'm10', 'Find very rare events in synthetic transactions without drowning in false alarms.', 'card-fraud'],
    ['Movie review sentiment', 'm10', 'Tell praise from complaint in real film reviews, then study the sentences that fool you.', 'review-sentiment'],
    ['Handwritten digits', 'm15', 'Read PIN codes with a small network, repair the photos of a phone, and know when to ask a person.', 'handwritten-digits'],
    ['Cat or dog', 'm15', 'Borrow a network that already sees, and build a door that opens for the cat, not for the dog.', 'cat-or-dog']]],
  ['Advanced', 'Build the machinery yourself.', [
    ['Neural network from scratch', 'm13', 'Forward pass, backpropagation and training in NumPy only, and a test that finds hidden mistakes.', 'network-from-scratch'],
    ['A mini-transformer that tells stories', 'm17', 'Build a language model from the first line to the last. It learns to write letter by letter, in about a minute.', 'mini-transformer'],
    ['Code reviewer', 'm18', 'Teach a program what usual code looks like. It finds planted mistakes, and learns when to be quiet.', 'code-reviewer'],
    ['Semantic search engine', 'm19', 'Search all lessons of this site by meaning, even if the question has other words or typing errors.', 'semantic-search-engine'],
    ['RAG application', 'm19', 'Answer questions from your own documents, with a quote for every answer and the courage to say “I do not know”.', 'rag-application'],
    ['Study assistant', 'm19', 'Turn your own notes into questions with their source, and repeat each one at the right time.', 'study-assistant'],
    ['News brief generator', 'm19', 'Sum up the news of a week, catch invented facts, and show where the papers disagree.', 'news-brief'],
    ['Resume reviewer', 'm19', 'Check your own resume against a job. Every answer needs a line as proof, and hidden orders must not work.', 'resume-reviewer'],
    ['Office assistant with tools', 'm20', 'It reads a calendar, plans meetings and writes messages, and always asks before it changes anything.', 'office-assistant'],
    ['Fine-tune a small open model', 'm20', 'You have no training data, so make it. Then teach a small model with LoRA to fill in a form.', 'fine-tune-with-lora'],
    ['End-to-end ML pipeline', 'm22', 'From raw file to monitored prediction service.', 'end-to-end-pipeline']]],
  ['Research', 'Questions without an answer key.', [
    ['Reproduce a published paper', 'm23', 'Rebuild one result and report honestly how close you got.', 'reproduce-a-paper'],
    ['Investigate an optimization technique', 'm23', 'Change one thing, control the rest, and measure.', 'warm-up-study'],
    ['Implement an algorithm from a paper', 'm23', 'Turn equations into tested code.', 'algorithm-from-a-paper'],
    ['Design and evaluate a new variation', 'm23', 'State a hypothesis, try to break it, write it up.', 'a-new-variation']]],
];

export const projectById = (id) => { for (const [, , list] of PROJECTS) for (const [title, needs, text, key] of list) if (key && key === id) return { id, title, needs, text }; return null; };
export const projectCount = () => PROJECTS.reduce((n, [, , list]) => n + list.length, 0);
