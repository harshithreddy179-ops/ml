import { h } from '../dom.js';
import { LABS, labById } from '../data/labs.js';
import { LESSONS } from '../data/curriculum.js';
import { mount } from '../visualizations/index.js';
import * as progress from '../progress.js';
import { preview } from './previews.js';
import notFound from './not-found.js';

const NOTES = {
  regression: { lesson: 'linear-regression', algorithm: 'linear-regression', real: 'The gradients, the exact solution and the stability limit are computed from the points on screen, with nothing pre-recorded. A production library solves the same equations with more careful numerical methods and for many features at once.',
    tries: ['Pull one point far away from the rest. Compare how much squared error moves with how much absolute error moves.', 'Set the learning rate just above the limit, then just below it.', 'Delete points until two are left. Why is the best possible error now zero, and is that good news?'] },
  boundary: { lesson: null, algorithm: 'logistic-regression', real: 'This is a genuine logistic regression with three weights, trained by plain gradient descent with a little regularization. Library versions use faster optimizers and reach the same kind of answer.',
    tries: ['Turn the certainty up to its maximum with a few points still wrong. What happens to log loss, and why?', 'On the crescents, find the best line you can. What would the model need in order to do better?', 'Beat the machine’s mistake count, then compare log loss.'] },
  digits: { lesson: null, algorithm: 'logistic-regression', real: 'The 650 weights were trained in Python on 1,347 real digits and score 96.9% on 450 others. Predictions, explanations and the learning from your corrections all run here. Your drawing is processed on this device only.',
    tries: ['Draw a star or a letter. It still names a digit, because nothing in it can say “none of these”.', 'Draw a 7 with and without a bar through it. Which votes change?', 'Teach it one odd drawing, then try the examples again. What did it forget?'] },
  descent: { lesson: 'gradient-descent', algorithm: 'gradient-descent', real: 'Slopes come from exact derivatives and every step is really taken. A real model has many parameters, so its surface cannot be drawn like this. The rule is the same.',
    tries: ['On the bowl, find the learning rate that lands on the bottom in a single step.', 'With two valleys, find a learning rate large enough to jump out of the shallow one.', 'On the plateau, start far to the left. How many steps does it take to get going?'] },
  threshold: { lesson: 'what-is-machine-learning', algorithm: 'threshold-search', real: 'The machine tries every cut-off that could change the count. Decision trees do the same on each feature, with a smoother score than the number of mistakes.',
    tries: ['Let the machine search, then test on new mangoes several times. Is it always as good as on the first 16?', 'Try different mangoes. How far does the learned cut-off wander with only 16 examples?'] },
};

export default function playground({ args, onDestroy }) {
  if (args[0]) return lab(args[0], onDestroy);
  const live = LABS.filter((l) => l.live), later = LABS.filter((l) => !l.live);
  return { title: 'Playground', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Playground'), h('p', {}, 'Laboratories where the model is real and small enough to run in your browser. Break them. Nothing here can go wrong in a way that Reset does not fix.')),
    h('ul', { class: 'labs' }, live.map((l) => h('li', {}, h('a', { href: `#/playground/${l.id}` }, preview(l.id), h('b', {}, l.title), h('span', {}, l.text))))),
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
      h('section', {}, h('h2', {}, 'How real is this?'), h('p', {}, note.real), h('div', { class: 'btn-row' }, lesson && h('a', { class: 'btn', href: `#/learn/${lesson.id}` }, 'Read the lesson'), h('a', { class: 'btn quiet', href: `#/algorithms/${note.algorithm}` }, 'See the code'))))) };
}
