import { h } from '../dom.js';
import { PAPERS } from '../data/papers.js';
import { lessonsOf } from '../data/curriculum.js';
import { linkList, projectLink, projectsOf } from '../nav.js';
import * as progress from '../progress.js';
export default () => ({ title: 'Research', el: h('div', { class: 'wrap page' },
  h('header', { class: 'page-head' }, h('h1', {}, 'Research'), h('p', {}, 'Papers look like walls until you know how to climb them. Here is a method you can use today, and a short list in the order it starts to make sense.')),
  h('section', { class: 'passes' }, h('h2', {}, 'Read in three passes'),
    h('ol', {}, [['Ten minutes', 'Title, abstract, introduction, headings, conclusion. Then say in one sentence what they claim. If you cannot, or you do not care, stop here without guilt.'], ['One hour', 'Read it properly but skip the proofs. Study every figure and ask what would have to be true for it to look like that.'], ['A day or more', 'Rebuild it in your head, or in code. At each step ask what you would have done, and why they did something else.']].map(([t, d]) => h('li', {}, h('b', {}, t), h('p', {}, d)))),
    h('p', { class: 'fine' }, 'The three passes come from S. Keshav’s “How to Read a Paper”, the first item below.')),
  h('section', { class: 'level' }, h('header', {}, h('h2', {}, 'Reading list'), h('p', {}, 'Links go to the papers themselves. All are free to read.')),
    h('ol', { class: 'papers' }, PAPERS.map((p) => h('li', {}, h('a', { href: p.href, target: '_blank', rel: 'noopener' }, p.title), h('span', {}, [p.by, p.year].filter(Boolean).join(', ')), h('p', {}, p.why), h('i', { class: 'tag' }, p.ready))))),
  h('section', { class: 'level' }, h('h2', {}, 'From reading to finding out'), linkList([...lessonsOf('m23').map((l) => ['Lesson', l.title, l.summary, progress.lessonHref(l.id)]), ...projectsOf('m23').map(projectLink), ['Page', 'Specializations', 'Ten directions, each with three papers in a sensible order.', '#/specializations']]))) });
