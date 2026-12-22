import { h, announce, debounce } from '../dom.js';
import { math } from '../math.js';
import { GLOSSARY, termById } from '../data/glossary.js';
import { lessonById } from '../data/curriculum.js';
import { fold } from '../search.js';

export default function glossary({ args }) {
  const target = termById(args[0]);
  const list = h('div', { class: 'terms' });
  const none = h('p', { class: 'planned', hidden: true });
  const say = debounce((n) => announce(`${n} terms`), 400);
  const entry = (g) => h('article', { id: `term-${g.id}`, class: g === target ? 'on' : null, tabindex: -1 },
    h('h2', {}, g.term), h('p', {}, g.plain), g.tex && math(g.tex, true), h('p', { class: 'eg' }, h('b', {}, 'Example. '), g.example),
    h('p', { class: 'see' }, 'Related: ', g.related.map((id, i) => [i ? ', ' : '', h('a', { href: `#/glossary/${id}` }, termById(id).term)])),
    g.lessons.length > 0 && h('p', { class: 'see' }, 'Taught in: ', g.lessons.map((id, i) => [i ? ', ' : '', h('a', { href: `#/learn/${id}` }, lessonById(id).title)])));
  const cards = GLOSSARY.map((g) => [g, entry(g), fold(`${g.term} ${g.plain}`)]);
  const input = h('input', { class: 'field', id: 'term-filter', type: 'search', placeholder: 'Filter terms', autocomplete: 'off', 'aria-label': 'Filter terms', oninput: () => {
    const text = fold(input.value.trim());
    let n = 0;
    cards.forEach(([, card, hay]) => { card.hidden = !hay.includes(text); if (!card.hidden) n += 1; });
    none.hidden = n > 0; none.textContent = `No term contains “${input.value.trim()}”.`;
    say(n);
  } });
  list.append(...cards.map(([, card]) => card));
  if (target) queueMicrotask(() => requestAnimationFrame(() => requestAnimationFrame(() => { const card = document.getElementById(`term-${target.id}`); if (!card) return; const go = () => card.scrollIntoView({ block: 'center' }); go(); card.focus({ preventScroll: true }); setTimeout(go, 350); })));
  return { title: target ? target.term : 'Glossary', el: h('div', { class: 'wrap page' }, h('header', { class: 'page-head' }, h('h1', {}, 'Glossary'), h('p', {}, `${GLOSSARY.length} terms so far, each in plain English first. The list grows with the lessons.`)), input, none, list) };
}
