// Who grades the graders? You mark sixteen answers, and four automatic grades are compared with you.
import { h, s, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { agreement, kappa } from '../algorithms/agreement.js';
import { scope, slider, layout, button, readouts, board, linear, num } from './kit.js';

const WAYS = [['exact', 'Exactly equal'], ['overlap', 'Shared words (F1)'], ['near', 'Closeness of meaning'], ['judge', 'A model as judge']];

export default async function grades() {
  const list = await fetch('assets/data/grades.json').then((r) => r.json()), sc = scope(), mine = []; let limit = 0.5, look = null;
  const card = h('div', { class: 'stack' }), sheet = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }), reads = readouts({ right: ['You agree with the handbook in', 'lead'], best: ['Closest to you'], kappa: ['Its kappa'] });
  const pass = (g, way) => g[way] >= (way === 'exact' ? 1 : limit), judged = () => list.slice(0, mine.length);
  function bars(g) { return h('ol', { class: 'near-list marks' }, WAYS.map(([w, name]) => { const ok = pass(g, w), same = ok === Boolean(g.right); return h('li', {}, h('b', {}, name), h('span', { class: 'lane' }, h('i', { style: { width: `${100 * g[w]}%` } }), w === 'exact' ? null : h('s', { style: { left: `${100 * limit}%` } })), h('span', { class: 'num' }, num(g[w], 2)), h('span', { class: `flag ${same ? 'good' : 'bad'}` }, `${ok ? 'right' : 'wrong'} ${same ? '✓' : '✗'}`)); })); }
  function mark(v) {
    const g = list[mine.length]; mine.push(v); look = g; draw(); card.querySelector('button')?.focus({ preventScroll: true });
    if (!g.right && g.near > 0.9 && labMilestone('grades:fooled')) toast('Close is not right', `“${g.said}” gets a closeness of ${num(g.near, 2)}, and it is wrong.`);
    if (mine.length === list.length && labMilestone('grades:all')) toast('All sixteen graded', 'Now compare the graders with you.');
  }
  const curve = board(sc, { label: 'Agreement with you for every limit', height: 210, role: 'img', draw(g, w, hgt) {
    const x = linear(0, 1, 40, w - 10), y = linear(0, 1, hgt - 28, 12), me = mine; g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, 0.5, 1].map((v) => [s('line', { x1: 40, x2: w - 10, y1: y(v), y2: y(v) }), s('text', { x: 34, y: y(v) + 4, 'text-anchor': 'end' }, `${100 * v}%`), s('text', { x: x(v), y: hgt - 9, 'text-anchor': v === 1 ? 'end' : 'middle' }, String(v))])), s('line', { class: 'zero-line', x1: x(limit), x2: x(limit), y1: 8, y2: y(0) }),
      ...['overlap', 'near', 'judge'].map((way, k) => s('path', { class: `grader g${k}`, d: `M${Array.from({ length: 51 }, (_, i) => i / 50).map((c) => `${x(c).toFixed(1)} ${y(agreement(me, judged().map((v) => v[way] >= c))).toFixed(1)}`).join('L')}` })));
  } });
  function draw() {
    const n = mine.length, g = list[n];
    swap(card, g ? [h('p', { class: 'pixel-name' }, `Answer ${n + 1} of ${list.length}`), h('div', { class: 'exam' }, h('p', { class: 'asked' }, g.q), h('dl', {}, h('dt', {}, 'The handbook says'), h('dd', {}, g.truth), h('dt', {}, 'The answer to grade'), h('dd', { class: 'said' }, g.said))), h('div', { class: 'btn-row' }, button('Right', () => mark(true), 'primary'), button('Wrong', () => mark(false), 'primary'))] : [h('p', { class: 'pixel-name' }, 'All sixteen graded'), h('p', {}, 'Move the limit and look for a place at which one of the graders thinks like you. Then ask which mistakes it still makes.'), h('div', { class: 'btn-row' }, button('Grade them again', () => { mine.length = 0; look = null; draw(); }, 'quiet'))]);
    swap(sheet, look ? [h('p', { class: 'pixel-name' }, 'The last one: ', h('b', {}, `“${look.said}”`)), h('p', { class: 'status', role: 'status' }, `You said ${mine.at(-1) ? 'right' : 'wrong'}, and the handbook says ${look.right ? 'right' : 'wrong'}. ${look.why}`), bars(look), h('p', { class: 'fine' }, '✓ and ✗: does this grade agree with the handbook?')] : h('p', { class: 'fine' }, 'Four automatic grades wait behind each answer. You see them after your own verdict.'),
      n === list.length ? h('div', { class: 'matrix-wrap' }, h('table', { class: 'chance verdicts' }, h('caption', {}, 'Every answer and every grader'), h('thead', {}, h('tr', {}, ['Answer', 'You', 'Equal', 'Words', 'Close', 'Judge'].map((t) => h('th', { scope: 'col' }, t)))), h('tbody', {}, list.map((v, i) => h('tr', {}, h('th', { scope: 'row' }, v.said), [mine[i], ...WAYS.map(([w]) => pass(v, w))].map((ok) => h('td', { class: ok === Boolean(v.right) ? 'fit' : 'unfit' }, ok ? 'right' : 'wrong'))))))) : null);
    if (n >= 4) {
      const all = WAYS.map(([w, name]) => { const his = judged().map((v) => pass(v, w)); return [name, agreement(mine, his), kappa(mine, his), w]; }), best = [...all].sort((a, b) => b[2] - a[2])[0]; reads.set({ right: `${mine.filter((v, i) => v === Boolean(list[i].right)).length} of ${n}`, best: best[1] === 0 ? 'none' : best[0], kappa: num(best[2], 2) });
      swap(side, reads.el, h('div', { class: 'matrix-wrap' }, h('table', { class: 'chance' }, h('caption', {}, `Agreement with you on ${n} answers`), h('thead', {}, h('tr', {}, ['Grader', 'Equal', 'Kappa'].map((t) => h('th', { scope: 'col' }, t)))), h('tbody', {}, all.map(([name, a, k]) => h('tr', {}, h('th', { scope: 'row' }, name), h('td', { style: { '--share': `${Math.round(58 * a)}%` } }, `${Math.round(100 * a)}%`), h('td', {}, num(k, 2))))))),
        slot, h('p', { class: 'pixel-name' }, 'Agreement with you for every limit'), curve.box, h('p', { class: 'key' }, h('span', { class: 'g0' }, '― words'), h('span', { class: 'g1' }, '― closeness'), h('span', { class: 'g2' }, '― judge')), h('p', { class: 'fine' }, 'Kappa takes away the agreement that comes from luck: 1 is perfect, 0 is no better than chance, and below 0 is worse than chance.')); curve.redraw();
    } else swap(side, h('div', { class: 'meter', 'aria-hidden': 'true' }, h('i', { style: { width: `${(100 * n) / list.length}%` } })), h('p', {}, 'Imagine an assistant that answers questions about a hostel. You want to know every evening how good it was. Can a program do the grading?'), h('p', { class: 'fine' }, 'After four verdicts, the comparison between you and the machines appears here.'));
  }
  const slot = slider({ label: 'A grade counts as “right” from', min: 0, max: 1, step: 0.02, value: limit, format: (v) => num(v, 2), oninput: (v) => { limit = v; draw(); } }).el;
  draw(); return { el: layout(h('div', { class: 'stack' }, card, sheet), side), destroy: sc.destroy };
}
