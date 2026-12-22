import { h } from '../dom.js';
import { math } from '../math.js';
import { GLOSSARY, termById } from '../data/glossary.js';
import { lessonById } from '../data/curriculum.js';
import { filterBar } from '../nav.js';
import notFound from './not-found.js';

const initial = (g) => g.term.normalize('NFD')[0].toUpperCase();

export default function glossary({ args }) {
  const target = termById(args[0]);
  if (args[0] && !target) return notFound();
  const entry = (g) => h('article', { id: `term-${g.id}`, class: g === target ? 'on' : null, tabindex: -1 },
    h('h2', {}, g.term), h('p', {}, g.plain), g.tex && math(g.tex, true), h('p', { class: 'eg' }, h('b', {}, 'Example. '), g.example),
    h('p', { class: 'see' }, 'Related: ', g.related.map((id, i) => [i ? ', ' : '', h('a', { href: `#/glossary/${id}` }, termById(id).term)])),
    g.lessons.length > 0 && h('p', { class: 'see' }, 'Taught in: ', g.lessons.map((id, i) => [i ? ', ' : '', h('a', { href: `#/learn/${id}` }, lessonById(id).title)])));
  const cards = GLOSSARY.map((g) => ({ g, el: entry(g), text: `${g.term} ${g.plain}` }));
  const letters = [...new Set(GLOSSARY.map(initial))].map((x) => [x, x]);
  // A link to one term shows the whole list with that term in the middle, so it starts without a filter.
  const filter = filterBar(target ? `glossary/${target.id}` : 'glossary', { label: 'First letter', groups: letters, hint: 'Find a term', one: 'term', many: 'terms', apply: (letter, matches) => {
    cards.forEach(({ g, el, text }) => { el.hidden = (letter !== 'all' && initial(g) !== letter) || !matches(text); });
    return cards.filter((c) => !c.el.hidden).length;
  } });
  if (target) queueMicrotask(() => requestAnimationFrame(() => requestAnimationFrame(() => { const card = document.getElementById(`term-${target.id}`); if (!card) return; const go = () => card.scrollIntoView({ block: 'center' }); go(); card.focus({ preventScroll: true }); setTimeout(go, 350); })));
  return { title: target ? target.term : 'Glossary', el: h('div', { class: 'wrap page glossary' }, h('header', { class: 'page-head' }, h('h1', {}, 'Glossary'), h('p', {}, `${GLOSSARY.length} terms so far, each in plain English first. The list grows with the lessons.`)), filter, h('div', { class: 'terms' }, cards.map((c) => c.el))) };
}
