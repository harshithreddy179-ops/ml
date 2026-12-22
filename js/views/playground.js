import { h } from '../dom.js';
import { LABS, LAB_GROUPS, labById } from '../data/labs.js';
import { LESSONS } from '../data/curriculum.js';
import { mount } from '../visualizations/index.js';
import * as progress from '../progress.js';
import { preview } from './previews.js';
import notFound from './not-found.js';

const NOTES = {
  regression: { lesson: 'linear-regression', algorithm: 'linear-regression', real: 'The gradients, the exact solution and the stability limit are computed from the points on screen, with nothing pre-recorded. A production library solves the same equations with more careful numerical methods and for many features at once.',
    tries: ['Pull one point far away from the rest. Compare how much squared error moves with how much absolute error moves.', 'Set the learning rate just above the limit, then just below it.', 'Delete points until two are left. Why is the best possible error now zero, and is that good news?'] },
  boundary: { lesson: 'logistic-regression', algorithm: 'logistic-regression', real: 'This is a genuine logistic regression with three weights, trained by plain gradient descent with a little regularization. Library versions use faster optimizers and reach the same kind of answer.',
    tries: ['Turn the certainty up to its maximum with a few points still wrong. What happens to log loss, and why?', 'On the crescents, find the best line you can. What would the model need in order to do better?', 'Beat the machine’s mistake count, then compare log loss.'] },
  digits: { lesson: 'softmax-regression', algorithm: 'logistic-regression', real: 'The 650 weights were trained in Python on 1,347 real digits and score 97.8% on 450 others. Predictions, explanations and the learning from your corrections all run here. Your drawing is processed on this device only.',
    tries: ['Draw a star or a letter. It still names a digit, because nothing in it can say “none of these”.', 'Draw a 7 with and without a bar through it. Which votes change?', 'Teach it one odd drawing, then try the examples again. What did it forget?'] },
  descent: { lesson: 'gradient-descent', algorithm: 'gradient-descent', real: 'Slopes come from exact derivatives and every step is really taken. A real model has many parameters, so its surface cannot be drawn like this. The rule is the same.',
    tries: ['On the bowl, find the learning rate that lands on the bottom in a single step.', 'With two valleys, find a learning rate large enough to jump out of the shallow one.', 'On the plateau, start far to the left. How many steps does it take to get going?'] },
  threshold: { lesson: 'what-is-machine-learning', algorithm: 'threshold-search', real: 'The machine tries every cut-off that could change the count. Decision trees do the same on each feature, with a smoother score than the number of mistakes.',
    tries: ['Let the machine search, then test on new mangoes several times. Is it always as good as on the first 16?', 'Try different mangoes. How far does the learned cut-off wander with only 16 examples?'] },
  sorter: { lesson: 'types-of-ml-problems', real: 'The situations are invented, but each is a type of problem people really bring to a data team. Some could be framed in more than one way, and the note after each answer says so.',
    tries: ['Before answering, say aloud what one row of the data would be.', 'For each “no learning needed”, write the rule.', 'Change one sentence of a situation so that the answer changes.'] },
  tracer: { lesson: 'python-first-steps', real: 'Each program was run in real Python and recorded line by line. This page replays the recording. It does not run Python, so you cannot edit the programs here. The notebooks are for that.',
    tries: ['In “Two names, one list”, predict what is printed before you reach the last line.', 'In “A function calls itself”, count how many frames are open at the deepest point.', 'Find the step where a name first points to a different object.'] },
  slicer: { lesson: 'numpy-arrays', real: 'The page follows NumPy’s rules for whole numbers and slices on two axes. NumPy also accepts lists, masks, and more axes.',
    tries: ['Get the last column as a flat array, then as a column with shape (4, 1).', 'Reverse the rows.', 'Write an index that raises an error, and one that returns nothing without an error.'] },
  shapes: { lesson: 'numpy-broadcasting', real: 'The rule shown is the complete rule NumPy uses, limited here to two axes. The hollow copies are never really made, which is why broadcasting is fast.',
    tries: ['Find the pair that fails, and explain it from the right-hand end.', 'Which pair stretches both arrays?', 'How would you change shape (3,) so that it can be added to each column?'] },
  cleaner: { lesson: 'pandas-cleaning', real: 'The table is invented. Each button does in JavaScript what the pandas line underneath does in Python, on seven rows instead of seven million.',
    tries: ['Drop duplicates first, then tidy the names. Why does Ravi stay?', 'Fill the gaps before blanking the age of 290. What happens to the filled value?', 'Which step would you never do without asking the person who owns the data?'] },
  explorer: { lesson: 'matplotlib-charts', real: 'Real measurements of 344 penguins near Palmer Station, Antarctica, collected by Dr Kristen Gorman and published as palmerpenguins by Horst, Hill and Gorman (CC0). Birds with a missing value are left out of a chart that needs it.',
    tries: ['Plot bill length against bill depth, then colour by species. What happens to the trend?', 'Which single measurement separates Gentoo penguins best?', 'Look at the histogram of flipper length. How many groups would you guess, before colouring?'] },
  vectors: { lesson: 'vectors', real: 'Everything is computed exactly from the two arrows. Real data has hundreds of components instead of two, and the same formulas hold.',
    tries: ['Find three different positions of a that all give a dot product of zero with b.', 'Double the length of a. What happens to the dot product, and to the cosine?', 'Make the dot product as large as possible without changing any length.'] },
  matrix: { lesson: 'matrices', real: 'The page computes eigenvalues and singular values with exact formulas that work for 2 by 2 matrices. NumPy uses iterative methods that work for any size.',
    tries: ['Build a rotation by hand. What are its eigenvalues?', 'Find a matrix with determinant zero that is not all zeros.', 'With the symmetric matrix, compare the eigenvector lines with the axes of the ellipse.'] },
  slope: { lesson: 'derivatives', real: 'The dashed line uses the exact rule. The solid line is what a computer can measure. Frameworks such as PyTorch use exact rules, not small gaps.',
    tries: ['On x², put the point at 0 and shrink the gap. Which way does the slope approach zero?', 'On max(0, x), put the point exactly at the corner.', 'On eˣ, compare the height with the slope at any point.'] },
  hills: { lesson: 'optimizers', real: 'These are the true update rules, on formulas with two parameters. The noise in the stochastic method is added by hand to imitate the effect of small batches.',
    tries: ['On the long valley, raise the learning rate until plain steps fly off. Where does theory say the limit is?', 'Start the saddle walk with θ₂ at exactly 0. Who escapes?', 'Find a learning rate at which momentum beats Adam, and one at which it loses.'] },
  bayes: { lesson: 'probability-and-bayes', real: 'The percentages in the preset situations are illustrations, not measurements of any real test. The counting is exact, rounded to whole people.',
    tries: ['Keep the test fixed and make the illness ten times as common.', 'With a rare illness, which dial helps more: finding the ill, or clearing the healthy?', 'Someone tests positive twice. What would you change to model the second test?'] },
  distributions: { lesson: 'distributions', real: 'Curves use the exact formulas. Samples come from a pseudo-random generator in your browser.',
    tries: ['Choose the exponential, then switch to averages of 30. What happened to the skew?', 'Draw only 10 values from a normal. Would you have guessed its shape?', 'Compare a binomial with n = 30, p = 0.1 and a Poisson with λ = 3.'] },
  intervals: { lesson: 'estimation', real: 'Each survey is simulated from a normal population whose true average is known, which never happens in real life. That is what makes it possible to count the misses.',
    tries: ['Compare 10 and 100 people per survey. How much narrower do the intervals get?', 'Use 3 people and always 1.96. How often does it fail?', 'Run it many times. Does the share settle near 95%?'] },
  classifiers: { lesson: 'k-nearest-neighbours', algorithm: 'nearest-neighbours', real: 'Each model is really trained on the points you see, in this browser. Scores on unseen points come from five rounds of cross-validation. The results were compared with scikit-learn while building this page.',
    tries: ['Clear the field and paint something a decision tree finds hard and nearest neighbours finds easy.', 'Set k to 1. What is the accuracy on its own points, and why is that no achievement?', 'Give the support vector machine a very short reach. What does it remind you of?'] },
  tree: { lesson: 'decision-trees', algorithm: 'decision-tree', real: 'Gain is computed from the points in the chosen region, and the best question is found by trying every one, as scikit-learn does.',
    tries: ['On the opposite corners, is there any first question with a large gain?', 'Grow to depth 10. Compare the last two numbers.', 'Reach 85% on new points with as few leaves as you can.'] },
  boosting: { lesson: 'gradient-boosting', algorithm: 'gradient-boosting', real: 'Two hundred regression trees are fitted in your browser each time you change a dial. Libraries such as XGBoost add regularization and many speed tricks to the same loop.',
    tries: ['Compare learning rates 1 and 0.05. Which needs more trees, and which reaches the lower error on new points?', 'Use deep trees. How many are needed before it overfits?', 'With no trees at all, what does the model predict?'] },
  words: { lesson: 'naive-bayes', algorithm: 'naive-bayes', real: 'The twelve messages are invented and tiny, so that you can check the counts by hand. The spam project uses real messages.',
    tries: ['Write a spam message that passes.', 'Turn smoothing off and use a word that appears in one pile only.', 'Does the order of the words matter? Should it?'] },
  kmeans: { lesson: 'k-means', algorithm: 'k-means', real: 'The rules are the exact algorithms. The points are generated, which is the only reason we know how many groups there should be.',
    tries: ['Find a start from which it settles badly.', 'Choose the data with no groups at all. What does K-means report?', 'On the stretched data, compare K-means with the Gaussian mixture.'] },
  density: { lesson: 'density-and-hierarchy', algorithm: 'dbscan', real: 'The full DBSCAN algorithm on 254 points, 14 of them scattered at random.',
    tries: ['Find settings that separate the crescents, then try the same settings on the uneven groups.', 'Which points change group when the reach grows a little?', 'What do you need to raise to call more points noise?'] },
  dendro: { lesson: 'density-and-hierarchy', real: 'Every join is computed from all pairwise distances. This is slow for large data, since the number of pairs grows with the square of the number of points.',
    tries: ['Use the closest pair on the stretched groups, then the furthest pair.', 'Cut the data with no groups at all. Does the picture warn you?', 'Find a height that gives exactly four groups.'] },
  pca: { lesson: 'pca', algorithm: 'pca', real: 'Components come from the covariance of the points shown. The handwriting is 450 real images of 8 by 8 pixels (UCI, CC BY 4.0), and the 64 components are computed when you open the view.',
    tries: ['Find the best line by hand.', 'On the round cloud, does any direction matter?', 'How many numbers do you need before you can read every digit?'] },
  embed: { lesson: 'tsne-and-umap', algorithm: 'tsne', real: 'Exact t-SNE on 300 real handwritten digits. Libraries use approximations to handle far more points.',
    tries: ['Hide the digits. Would you have found ten groups?', 'Run it again. What stays, and what changes?', 'Set perplexity to 3. Would you trust these groups?'] },
  overfit: { lesson: 'overfitting', real: 'Curves are fitted exactly by least squares. The true curve is known only because we made the data, which never happens in practice.',
    tries: ['Find the degree with the lowest error on new points, for three different samples.', 'With degree 13, raise the number of training points. What happens?', 'Show thirty samples at degree 1, 4 and 12.'] },
  folds: { lesson: 'cross-validation', real: 'Each experiment builds a table of 40 rows and 400 random columns and trains a small nearest-average model. The leak is real, and it is a mistake that appears in published studies.',
    tries: ['Use coin tosses, choose columns once, and press “20 more tables”. Then choose inside each round and do it again.', 'How much do single rounds differ?', 'Explain the gap between the two piles in one sentence.'] },
  cutoff: { lesson: 'precision-and-recall', real: 'The 400 scores are simulated, so that you can choose how good the model is. The counts and curves are exact.',
    tries: ['Make positives 2% of all cases. What accuracy does “always no” get?', 'With rare positives, compare the ROC curve with the precision and recall curve.', 'Set the separation to zero. Where does the ROC curve go?'] },
  shrink: { lesson: 'regularization', algorithm: 'ridge-and-lasso', real: 'The answers are exact for an error surface with two weights. With hundreds of features the same corners exist in hundreds of dimensions, and lasso lands on them even more often.',
    tries: ['Drag the unpenalised best close to an axis. Which penalty drops the small weight first?', 'Can you make ridge give an exact zero?', 'Find λ where both lasso weights vanish.'] },
};

export default function playground({ args, onDestroy }) {
  if (args[0]) return lab(args[0], onDestroy);
  const live = LABS.filter((l) => l.live), later = LABS.filter((l) => !l.live);
  return { title: 'Playground', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Playground'), h('p', {}, 'Laboratories where the model is real and small enough to run in your browser. Break them. Nothing here can go wrong in a way that Reset does not fix.')),
    LAB_GROUPS.map((group) => h('section', { class: 'lab-group' }, h('h2', {}, group), h('ul', { class: 'labs' }, live.filter((l) => l.group === group).map((l) => h('li', {}, h('a', { href: `#/playground/${l.id}` }, preview(l.id), h('b', {}, l.title), h('span', {}, l.text))))))),
    h('section', { class: 'later' }, h('h2', {}, 'Being built'), h('ul', {}, later.map((l) => h('li', {}, h('b', {}, l.title), h('span', {}, l.text), h('i', { class: 'tag' }, `Phase ${l.phase}`)))))) };
}

function lab(id, onDestroy) {
  const meta = labById(id);
  if (!meta?.live) return notFound();
  const host = h('div', { class: 'lab-stage' });
  onDestroy(mount(id, host));
  const note = NOTES[id], lesson = LESSONS.find((l) => l.id === note.lesson);
  const goals = Object.entries(progress.LAB_GOALS).filter(([key]) => key.startsWith(`${id}:`));
  const list = h('ul', { class: 'goals' });
  const draw = () => list.replaceChildren(...goals.map(([key, [title, how]]) => { const got = Object.hasOwn(progress.get().labs, key); return h('li', { class: got ? 'got' : null }, h('span', { class: 'mk', 'aria-hidden': 'true' }, got ? '✓' : ''), h('div', {}, h('b', {}, title, got && h('span', { class: 'sr' }, ' (done)')), h('span', {}, how))); }));
  draw(); onDestroy(progress.onChange(draw));
  return { title: meta.title, el: h('div', { class: 'wrap page lab-page' },
    h('header', { class: 'page-head' }, h('a', { class: 'crumb', href: '#/playground' }, 'All laboratories'), h('h1', {}, meta.title), h('p', {}, meta.text)),
    host,
    h('div', { class: 'lab-notes' },
      h('section', {}, h('h2', {}, 'Things to try'), h('ol', {}, note.tries.map((t) => h('li', {}, t)))),
      goals.length > 0 && h('section', {}, h('h2', {}, 'Discoveries'), list),
      h('section', {}, h('h2', {}, 'How real is this?'), h('p', {}, note.real), h('div', { class: 'btn-row' }, lesson && h('a', { class: 'btn', href: `#/learn/${lesson.id}` }, 'Read the lesson'), note.algorithm ? h('a', { class: 'btn quiet', href: `#/algorithms/${note.algorithm}` }, 'See the code') : h('a', { class: 'btn quiet', target: '_blank', rel: 'noopener', href: `https://github.com/harshithreddy179-ops/ml/blob/main/js/visualizations/${id}.js` }, 'See the source'))))) };
}
