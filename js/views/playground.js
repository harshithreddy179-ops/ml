import { h } from '../dom.js';
import { LABS, LAB_GROUPS, labById } from '../data/labs.js';
import { LAB_NOTES } from '../data/lab-notes.js';
import { lessonById } from '../data/curriculum.js';
import { mount } from '../visualizations/index.js';
import { backLink, filterBar, pager } from '../nav.js';
import * as progress from '../progress.js';
import { preview } from './previews.js';
import notFound from './not-found.js';

/** Live laboratories in the order in which the page shows them. */
const LIVE = LAB_GROUPS.flatMap((group) => LABS.filter((l) => l.live && l.group === group));

export default function playground({ args, onDestroy }) {
  if (args[0]) return lab(args[0], onDestroy);
  const later = LABS.filter((l) => !l.live);
  const cards = LIVE.map((l) => ({ l, text: `${l.title} ${l.text} ${l.topics}`, el: h('li', {}, h('a', { href: `#/playground/${l.id}` }, preview(l.id), h('b', {}, l.title), h('span', {}, l.text))) }));
  const groups = LAB_GROUPS.map((group) => ({ group, el: h('section', { class: 'lab-group' }, h('h2', {}, group), h('ul', { class: 'labs' }, cards.filter((c) => c.l.group === group).map((c) => c.el))) }));
  const filter = filterBar('playground', { label: 'Kind of laboratory', groups: LAB_GROUPS.map((g) => [g, g]), hint: 'Find a laboratory', one: 'laboratory', many: 'laboratories', apply: (wanted, matches) => {
    cards.forEach(({ l, text, el }) => { el.hidden = (wanted !== 'all' && l.group !== wanted) || !matches(text); });
    groups.forEach(({ group, el }) => { el.hidden = !cards.some((c) => c.l.group === group && !c.el.hidden); });
    return cards.filter((c) => !c.el.hidden).length;
  } });
  return { title: 'Playground', el: h('div', { class: 'wrap page' },
    h('header', { class: 'page-head' }, h('h1', {}, 'Playground'), h('p', {}, 'Laboratories with real models. Almost all of them run in your browser. A few replay measurements from networks that are too large for it, and say so. Break them. Nothing here can go wrong in a way that Reset does not fix.')),
    filter, groups.map((g) => g.el),
    later.length > 0 && h('section', { class: 'later' }, h('h2', {}, 'Being built'), h('ul', {}, later.map((l) => h('li', {}, h('b', {}, l.title), h('span', {}, l.text), h('i', { class: 'tag' }, `Phase ${l.phase}`)))))) };
}

function lab(id, onDestroy) {
  const meta = labById(id);
  if (!meta?.live) return notFound();
  const host = h('div', { class: 'lab-stage' });
  onDestroy(mount(id, host));
  const note = LAB_NOTES[id], lesson = lessonById(note.lesson);
  const goals = Object.entries(progress.LAB_GOALS).filter(([key]) => key.startsWith(`${id}:`));
  const list = h('ul', { class: 'goals' });
  const draw = () => list.replaceChildren(...goals.map(([key, [title, how]]) => { const got = Object.hasOwn(progress.get().labs, key); return h('li', { class: got ? 'got' : null }, h('span', { class: 'mk', 'aria-hidden': 'true' }, got ? '✓' : ''), h('div', {}, h('b', {}, title, got && h('span', { class: 'sr' }, ' (done)')), h('span', {}, how))); }));
  draw(); onDestroy(progress.onChange(draw));
  return { title: meta.title, el: h('div', { class: 'wrap page lab-page' },
    h('header', { class: 'page-head' }, backLink('#/playground', 'All laboratories'), h('h1', {}, meta.title), h('p', {}, meta.text)),
    host,
    h('div', { class: 'lab-notes' },
      h('section', {}, h('h2', {}, 'Things to try'), h('ol', {}, note.tries.map((t) => h('li', {}, t)))),
      goals.length > 0 && h('section', {}, h('h2', {}, 'Discoveries'), list),
      h('section', {}, h('h2', {}, 'How real is this?'), h('p', {}, note.real), h('div', { class: 'btn-row' }, lesson && h('a', { class: 'btn', href: `#/learn/${lesson.id}` }, 'Read the lesson'), note.algorithm ? h('a', { class: 'btn quiet', href: `#/algorithms/${note.algorithm}` }, 'See the code') : h('a', { class: 'btn quiet', target: '_blank', rel: 'noopener', href: `https://github.com/harshithreddy179-ops/ml/blob/main/js/visualizations/${id}.js` }, 'See the source')))),
    pager('Previous and next laboratory', LIVE, meta, (l) => [l.title, `#/playground/${l.id}`])) };
}
