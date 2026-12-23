// The page "Find your starting point". Every lesson named here exists, which a test checks.

/** [who, what that means, first lesson] */
export const STARTS = [
  ['I am completely new', 'No programming, no maths since school. That is who the first lessons are written for.', 'what-is-machine-learning'],
  ['I can program, but not in Python', 'You know loops and functions. Learn how Python says them, then go straight on to arrays.', 'python-first-steps'],
  ['I know Python', 'You are at ease with lists, dictionaries and functions. NumPy and pandas come next.', 'numpy-arrays'],
  ['I know Python and work with data', 'Arrays and tables hold no surprises. What is missing is the mathematics behind the models.', 'vectors'],
  ['I know the maths too', 'Vectors, derivatives and probability are familiar. Start building and testing models.', 'ml-workflow'],
  ['I have trained models before', 'Make sure that your tests are honest, then go wherever you are curious.', 'cross-validation'],
  ['I want my models to be better', 'You know the usual algorithms. Better columns, honest chances and learning from mistakes come next.', 'crafting-features'],
  ['I want to build neural networks', 'You can train a model and test it honestly. Begin with a single neuron, and end inside a transformer.', 'one-neuron'],
];

/** Four steps of the placement questions. `options` are [text, is it right]. Exactly one is right. */
export const RUNGS = [
  { name: 'Python', know: 'read basic Python', begin: 'Python', lesson: 'python-first-steps', advice: 'These lessons start from the first line of a program, and assume nothing.',
    questions: [
      { q: 'What does this program print?', code: 'total = 0\nfor n in [1, 2, 3]:\n    total = total + n\nprint(total)', options: [['3', false], ['6', true], ['123', false], ['0', false]], why: 'The loop adds 1, then 2, then 3 to the total, and prints once at the end: 6.' },
      { q: 'And this one?', code: 'def double(x):\n    return x * 2\n\nprint(double(double(3)))', options: [['6', false], ['9', false], ['12', true], ['An error', false]], why: 'The inner call gives 6, and doubling 6 gives 12.' },
    ] },
  { name: 'Data', know: 'work with arrays and tables', begin: 'arrays and tables', lesson: 'numpy-arrays', advice: 'You can read Python. NumPy and pandas are the two tools that every later lesson uses.',
    questions: [
      { q: 'What shape is the result?', code: 'import numpy as np\n\na = np.zeros((2, 3))\nb = np.array([10, 20, 30])\nprint((a + b).shape)', options: [['(2, 3)', true], ['(3,)', false], ['(2, 6)', false], ['An error, because the shapes differ', false]], why: 'NumPy adds the row of three numbers to each of the two rows. This is called broadcasting.' },
      { q: 'What does this pandas line give you?', code: 'people[people["age"] > 30]["name"]', options: [['Every name, with True or False beside it', false], ['The number of people over 30', false], ['The names of the people older than 30', true], ['The ages above 30', false]], why: 'The condition inside the first brackets keeps the rows where it is true. Then one column is taken from them.' },
    ] },
  { name: 'Mathematics', know: 'use the mathematics', begin: 'the mathematics', lesson: 'vectors', advice: 'You can handle data. These ten lessons explain the mathematics with pictures first and symbols second.',
    questions: [
      { q: 'What is the dot product of (1, 2) and (3, 4)?', options: [['10', false], ['11', true], ['(3, 8)', false], ['24', false]], why: 'Multiply matching entries and add them up: 1 × 3 + 2 × 4 = 11.' },
      { q: 'The error of a model rises when you increase the weight w a little. What should training do with w?', options: [['Increase it', false], ['Decrease it', true], ['Leave it, because the error is at its lowest', false], ['Set it to zero', false]], why: 'A rising error means a positive slope, and gradient descent steps against the slope.' },
    ] },
  { name: 'Testing models', know: 'tell a good test from a bad one', begin: 'how a machine learning project runs', lesson: 'ml-workflow', advice: 'The tools and the mathematics are in place. Now learn how models are built, and how they fool the people who build them.',
    questions: [
      { q: 'A model is right on 99% of its training examples and on 70% of new ones. What does that tell you?', options: [['It needs to train for longer', false], ['It has memorised details that do not carry over', true], ['The new examples must be wrong', false], ['Nothing, the two numbers always differ this much', false]], why: 'A large gap between the two is the mark of overfitting. More training would usually widen it.' },
      { q: '1% of payments are fraud. A model calls every single payment honest. How accurate is it?', options: [['1%', false], ['50%', false], ['99%', true], ['It cannot be measured', false]], why: 'It is right on the 99% that are honest and has not caught one thief. Accuracy alone hides that.' },
    ] },
];
