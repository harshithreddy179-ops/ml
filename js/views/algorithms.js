import { h } from '../dom.js';
import { math } from '../math.js';
import { ALGORITHMS, PLANNED, TASKS } from '../data/algorithms.js';
import { codeBlock } from '../render.js';
import { backLink, filterBar, pager } from '../nav.js';
import { preview } from './previews.js';
import notFound from './not-found.js';

export default async function algorithms({ args }) {
  if (args[0]) return detail(args[0]);
  const rows = ALGORITHMS.map((a) => ({ a, text: `${a.title} ${a.task} ${a.short}`, el: h('li', {}, h('a', { href: `#/algorithms/${a.id}` }, h('span', { class: 'tag' }, a.task), h('b', {}, a.title), h('span', {}, a.short))) }));
  const filter = filterBar('algorithms', { label: 'What you want to do', groups: TASKS, hint: 'Find an algorithm', one: 'algorithm', many: 'algorithms', apply: (task, matches) => {
    rows.forEach(({ a, text, el }) => { el.hidden = !(task === 'all' || a.task.includes(task)) || !matches(text); });
    return rows.filter((r) => !r.el.hidden).length;
  } });
  return { title: 'Algorithms', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Algorithms'), h('p', {}, 'A reference you can run. Each entry shows the real source file that powers its laboratory.')),
    filter, h('ul', { class: 'algos' }, rows.map((r) => r.el)),
    PLANNED.length > 0 && h('section', { class: 'later' }, h('h2', {}, 'Coming later'), h('ul', {}, PLANNED.map(([phase, names]) => h('li', {}, h('b', {}, `Phase ${phase}`), h('span', {}, names.join(', '))))))) };
}

async function detail(id) {
  const a = ALGORITHMS.find((x) => x.id === id);
  if (!a) return notFound();
  let source;
  try { const r = await fetch(a.source); if (!r.ok) throw new Error(r.status); source = codeBlock({ lang: 'js', title: a.source, text: (await r.text()).trim() }); } catch { source = h('p', {}, 'The source file did not load. Reload the page to try again.'); }
  return { title: a.title, el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, backLink('#/algorithms', 'All algorithms'), h('h1', {}, a.title), h('p', {}, a.idea)),
    h('div', { class: 'algo' },
      h('div', {}, h('h2', {}, 'In one line'), math(a.tex, true), h('p', {}, a.short), h('h2', {}, 'When to reach for it'), h('p', {}, a.use),
        h('div', { class: 'pros' }, h('div', {}, h('h3', {}, 'Strengths'), h('ul', {}, a.good.map((t) => h('li', {}, t)))), h('div', {}, h('h3', {}, 'Weaknesses'), h('ul', {}, a.bad.map((t) => h('li', {}, t))))),
        h('div', { class: 'btn-row' }, h('a', { class: 'btn primary', href: `#/playground/${a.lab}` }, 'Open its laboratory'), a.lesson && h('a', { class: 'btn', href: `#/learn/${a.lesson}` }, 'Read the lesson'))),
      h('div', { class: 'algo-pic' }, preview(a.lab))),
    h('section', { class: 'algo-code' }, h('h2', {}, 'The code running on this site'), source),
    pager('Previous and next algorithm', ALGORITHMS, a, (x) => [x.title, `#/algorithms/${x.id}`])) };
}
