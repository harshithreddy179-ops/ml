import { h, swap } from '../dom.js';
import { lessonById, lessonsOf, moduleById, LESSONS } from '../data/curriculum.js';
import { RUNGS, STARTS } from '../data/placement.js';
import { codeBlock } from '../render.js';
import { backLink } from '../nav.js';

const begin = (id, text = 'Start here') => { const l = lessonById(id); return h('a', { class: 'btn primary', href: `#/learn/${l.id}` }, `${text}: ${l.title}`); };

export default function start() {
  return { title: 'Find your starting point', el: h('div', { class: 'wrap page start' },
    h('header', { class: 'page-head' }, backLink('#/path', 'Learning path'), h('h1', {}, 'Find your starting point'), h('p', {}, 'Pick the sentence that sounds like you, or answer a few questions and let the answers decide. Nothing on this site is locked, so a wrong guess costs you nothing.')),
    h('ol', { class: 'starts' }, STARTS.map(([who, about, id]) => { const l = lessonById(id), m = moduleById(l.module); return h('li', {}, h('a', { href: `#/learn/${id}` }, h('b', {}, who), h('span', {}, about), h('small', {}, `Module ${m.n}, `, h('u', {}, l.title)))); })),
    h('section', { class: 'placement' }, h('h2', {}, 'Not sure? Answer up to eight questions'), h('p', { class: 'fine' }, 'Four steps with two questions each. It stops at the first step where something is missing, because that is the place to begin. Nothing is saved or sent.'), placement())) };
}

/** Two questions per rung. The first rung with a slip is where to begin. */
function placement() {
  const stage = h('div', { class: 'placement-stage' });
  const ladder = h('ol', { class: 'ladder', 'aria-label': 'Steps' });
  let rung = 0, n = 0, slips = 0;
  const mark = (end) => swap(ladder, RUNGS.map((r, i) => h('li', { class: i < rung ? 'done' : i === rung ? 'now' : null, 'aria-current': i === rung && !end ? 'step' : null }, h('span', { class: 'mk', 'aria-hidden': 'true' }, i < rung ? '✓' : i + 1), r.name, i < rung && h('span', { class: 'sr' }, ' (you know this)'))));
  const ask = (focus) => {
    mark();
    const { q, code, options } = RUNGS[rung].questions[n];
    const title = h('h3', { tabindex: -1 }, q), after = h('div', { class: 'after', role: 'status' });
    const buttons = [...options, ['I do not know yet', false, '']].map(([text, ok], i) => {
      const b = h('button', { type: 'button', class: 'opt', onclick: () => {
        if (b.getAttribute('aria-disabled')) return;
        buttons.forEach((x, j) => { x.setAttribute('aria-disabled', 'true'); const good = options[j]?.[1]; if (good || x === b) { x.classList.add(good ? 'right' : 'wrong'); x.querySelector('.mk').textContent = good ? '✓' : '✕'; } });
        if (!ok) slips += 1;
        const last = n === RUNGS[rung].questions.length - 1, end = last && (slips > 0 || rung === RUNGS.length - 1);
        const go = h('button', { type: 'button', class: 'btn primary', onclick: () => { if (!last) n += 1; else if (slips === 0) { rung += 1; n = 0; } if (end) result(); else ask(true); } }, end ? 'See where to begin' : 'Next question');
        swap(after, h('p', {}, h('b', {}, ok ? 'Right. ' : 'Not quite. '), RUNGS[rung].questions[n].why), go);
        go.focus();
      } }, h('span', { class: 'mk', 'aria-hidden': 'true' }, 'ABCDE'[i]), h('span', {}, text));
      return b;
    });
    swap(stage, title, code && codeBlock({ lang: 'python', title: 'Python', text: code }), h('div', { role: 'group', 'aria-label': 'Answers' }, buttons), after);
    if (focus) title.focus();
  };
  const result = () => {
    mark(true);
    const passed = RUNGS.slice(0, rung).map((r) => r.know), here = RUNGS[rung];
    const title = h('h3', { tabindex: -1 }, here ? `Begin with ${here.begin}` : 'You are past the foundations');
    swap(stage, title,
      h('p', {}, passed.length ? `You can already ${passed.length > 1 ? `${passed.slice(0, -1).join(', ')} and ${passed.at(-1)}` : passed[0]}. ` : '', here ? here.advice : 'Begin with better columns, the skill that moves a score most, then follow your interest. Any module is open to you.'),
      h('div', { class: 'btn-row' }, begin(here ? here.lesson : 'crafting-features'), h('button', { type: 'button', class: 'btn quiet', onclick: () => { rung = 0; n = 0; slips = 0; ask(true); } }, 'Answer again')));
    title.focus();
  };
  ask(false);
  return h('div', { class: 'placement-box' }, ladder, stage);
}
