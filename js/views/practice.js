import { h, swap, plural } from '../dom.js';
import { codeBlock, inlineNodes } from '../render.js';
import { inline } from '../markdown.js';
import { problemCard } from '../practice.js';
import { lessonById } from '../data/curriculum.js';
import { backLink } from '../nav.js';
import * as progress from '../progress.js';
import notFound from './not-found.js';

let data = null;
export const loadPractice = () => (data ??= fetch(new URL('../../assets/data/practice.json', import.meta.url)).then((r) => { if (!r.ok) throw new Error(`practice.json: ${r.status}`); return r.json(); }).catch((e) => { data = null; throw e; }));
const key = (topic, id) => `practice:${topic}:${id}`;
const solved = (topic, p) => Object.hasOwn(progress.get().exercises, key(topic.id, p.id));
const REPO = 'harshithreddy179-ops/ml';
export const colab = (file) => `https://colab.research.google.com/github/${REPO}/blob/main/${file}`;

export default async function practice({ args }) {
  const topics = await loadPractice();
  if (!args[0]) return index(topics);
  const topic = topics.find((t) => t.id === args[0]);
  return topic ? page(topic, args[1], topics[topics.indexOf(topic) + 1]) : notFound();
}

function index(topics) {
  const count = topics.reduce((n, t) => n + t.problems.length, 0), writing = topics.reduce((n, t) => n + t.writing.length, 0);
  return { title: 'Practice', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Practice'), h('p', {}, `${count} short problems to answer here, and ${writing} functions to write in a notebook. Every answer was checked by running real Python.`)),
    h('ul', { class: 'topic-list' }, topics.map((t) => {
      const done = t.problems.filter((p) => solved(t, p)).length;
      return h('li', {}, h('a', { href: `#/practice/${t.id}` }, h('b', {}, t.title), h('span', {}, `${plural(t.problems.length, 'problem')}, ${t.writing.length} to write`), h('div', { class: 'meter', role: 'img', 'aria-label': `${done} of ${t.problems.length} solved` }, h('i', { style: { width: `${(done / t.problems.length) * 100}%` } })), h('small', { class: 'num' }, `${done}/${t.problems.length}`)));
    }))) };
}

function page(topic, wanted, next) {
  let at = topic.problems.findIndex((p) => p.id === wanted);
  if (at < 0) at = Math.max(0, topic.problems.findIndex((p) => !solved(topic, p)));
  const dots = h('div', { class: 'dots', role: 'group', 'aria-label': 'Problems' }), stage = h('div', { class: 'stage' });
  const show = (i, focus) => {
    at = i;
    const problem = topic.problems[at], last = at === topic.problems.length - 1;
    const card = problemCard(problem, { onsolve: () => { const xp = progress.solveExercise(key(topic.id, problem.id)); mark(); return xp; } });
    swap(stage, card, h('div', { class: 'btn-row turn' }, h('button', { type: 'button', class: 'btn quiet', disabled: at === 0, onclick: () => show(at - 1, true) }, 'Back'),
      last ? (next && h('a', { class: 'btn', href: `#/practice/${next.id}` }, 'Next topic: ', next.title)) : h('button', { type: 'button', class: 'btn', onclick: () => show(at + 1, true) }, 'Next problem')));
    mark();
    if (focus) { const ask = stage.querySelector('.problem-ask'); ask.tabIndex = -1; ask.focus({ preventScroll: true }); if (stage.getBoundingClientRect().top < 60) stage.scrollIntoView(); }
  };
  const mark = () => swap(dots, topic.problems.map((p, i) => h('button', { type: 'button', class: solved(topic, p) ? 'done' : null, 'aria-pressed': String(i === at), 'aria-label': `Problem ${i + 1}${solved(topic, p) ? ', solved' : ''}`, onclick: () => show(i) }, i + 1)));
  show(at);
  const lesson = lessonById(topic.lesson), file = `notebooks/practice-${topic.id}.ipynb`;
  return { title: `Practice: ${topic.title}`, el: h('div', { class: 'wrap page practice' },
    h('header', { class: 'page-head' }, backLink('#/practice', 'All practice'), h('h1', {}, topic.title), lesson && h('p', {}, 'Stuck? The lesson is ', h('a', { href: `#/learn/${lesson.id}` }, lesson.title), '.')),
    dots, stage,
    h('section', { class: 'writing' }, h('h2', {}, 'Now write it yourself'),
      h('p', {}, 'Reading code is half of the skill. These tasks come with tests that tell you when you are right. The notebook runs free of charge in Google Colab, or on your own computer.'),
      h('div', { class: 'btn-row' }, h('a', { class: 'btn primary', href: colab(file), target: '_blank', rel: 'noopener' }, 'Open in Colab'), h('a', { class: 'btn', href: file, download: '' }, 'Download the notebook')),
      topic.writing.map((w, i) => h('article', { class: 'task' }, h('h3', {}, `Task ${i + 1}`), h('p', {}, inlineNodes(inline(w.prompt))), codeBlock({ lang: 'python', title: 'Start here', text: `${w.starter}\n\n\n# Tests\n${w.tests}` }),
        h('details', {}, h('summary', {}, 'One solution, once you have tried'), codeBlock({ lang: 'python', title: 'One solution', text: w.solution })))))) };
}
