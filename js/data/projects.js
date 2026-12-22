// Planned projects. None is open yet: each opens with the modules it depends on.
export const PROJECTS = [
  ['Beginner', 'Your first finished pieces of work, on small clean datasets.', [
    ['House price prediction', 'm5', 'Predict a price from size, rooms and age, and explain each error you make.'],
    ['Student performance prediction', 'm5', 'Find out which habits predict marks, and which only seem to.'],
    ['Spam classification', 'm6', 'Separate spam from real messages in a toy dataset by counting words.'],
    ['Movie recommendation system', 'm8', 'Suggest films using nothing but who liked what.'],
    ['Iris classification', 'm7', 'The classic three-flower dataset, done properly with a held-out test.']]],
  ['Intermediate', 'Messier data, and mistakes that cost different amounts.', [
    ['Customer churn prediction', 'm10', 'Predict who is about to leave while most customers stay.'],
    ['Credit-risk classification', 'm10', 'Synthetic loans, unequal costs, and a fairness check.'],
    ['Fraud detection', 'm10', 'Find very rare events in synthetic transactions without drowning in false alarms.'],
    ['Sentiment analysis', 'm9', 'Tell praise from complaint, then study the sentences that fool you.'],
    ['Image classification', 'm15', 'Train a small network on tiny images that fits an ordinary laptop.']]],
  ['Advanced', 'Build the machinery yourself.', [
    ['Neural network from scratch', 'm13', 'Forward pass, backpropagation and training loop, in NumPy only.'],
    ['Mini-transformer', 'm17', 'A few thousand parameters that learn to continue text.'],
    ['Semantic search engine', 'm19', 'Search by meaning, not spelling.'],
    ['RAG application', 'm19', 'Answer questions from your own documents, with citations you can check.'],
    ['Fine-tune a small open model', 'm20', 'Adapt a small model with LoRA on a free notebook.'],
    ['End-to-end ML pipeline', 'm22', 'From raw file to monitored prediction service.']]],
  ['Research', 'Questions without an answer key.', [
    ['Reproduce a published paper', 'm23', 'Rebuild one result and report honestly how close you got.'],
    ['Investigate an optimization technique', 'm23', 'Change one thing, control the rest, and measure.'],
    ['Implement an algorithm from a paper', 'm23', 'Turn equations into tested code.'],
    ['Design and evaluate a new variation', 'm23', 'State a hypothesis, try to break it, write it up.']]],
];
