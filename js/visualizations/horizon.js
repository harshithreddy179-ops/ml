// How far back does a model have to look? One page, read by GPT-2 with a longer and longer memory.
import { h, s, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { scope, slider, segmented, layout, readouts, board, linear, num } from './kit.js';

const whole = (v) => Math.round(v).toLocaleString('en-US'), percent = (loss) => { const p = 100 * Math.exp(-loss); return p < 0.1 ? 'less than 0.1%' : p < 1 ? `${num(p, 1)}%` : `${Math.round(p)}%`; }, clean = (t) => t.trim() || (t.includes('\n') ? 'new line' : 'space');
/** Places that a short memory cannot guess and a long one can: [[place, gain in chance], ...], best first. */
export function lateHits(seen, short = 5, long = 8) { return seen[long].map((v, i) => [i, Math.exp(-v[0]) - Math.exp(-seen[short][i][0])]).sort((a, b) => b[1] - a[1]); }

export default async function horizon() {
  const file = await fetch('assets/data/window.json').then((r) => r.json()), sc = scope(), { tokens, views, seen, curve } = file, found = lateHits(seen); let view = 3, at = found[0][0] + 1;
  const page = h('p', { class: 'tale page' }), told = h('p', { class: 'guess' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ mean: ['It hesitates between', 'lead'], back: ['Tokens it can see'], loss: ['Surprise per token'] });
  const mean = (k) => seen[k].reduce((t, v) => t + v[0], 0) / seen[k].length;
  const one = board(sc, { label: 'Chance of the chosen token for every length of the memory', height: 190, role: 'img', draw(g, w, hgt) {
    const x = (i) => 34 + ((w - 40) * (i + 0.5)) / views.length, y = linear(0, 1, hgt - 30, 14), wide = ((w - 40) / views.length) * 0.66;
    g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, 0.5, 1].map((v) => [s('line', { x1: 34, x2: w - 4, y1: y(v), y2: y(v) }), s('text', { x: 28, y: y(v) + 4, 'text-anchor': 'end' }, `${100 * v}%`)]), views.map((v, i) => s('text', { x: x(i), y: hgt - 11, 'text-anchor': 'middle' }, String(v)))),
      ...views.map((v, i) => { const p = Math.exp(-seen[i][at - 1][0]); return s('rect', { class: i === view ? 'px-b' : 'px-a', x: x(i) - wide / 2, y: y(p), width: wide, height: Math.max(1.5, y(0) - y(p)) }); }));
  } });
  const both = board(sc, { label: 'Surprise per token for longer and longer memories, on this page and on the lessons of this site', height: 210, role: 'img', draw(g, w, hgt) {
    const x = linear(0, Math.log2(1024), 34, w - 14), y = linear(2, 7, hgt - 30, 20), path = (l) => `M${l.map(([v, z]) => `${x(Math.log2(v))} ${y(z)}`).join('L')}`, mine = views.map((v, i) => [v, mean(i)]);
    g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [2, 4, 6].map((v) => [s('line', { x1: 34, x2: w - 14, y1: y(v), y2: y(v) }), s('text', { x: 28, y: y(v) + 4, 'text-anchor': 'end' }, String(v))]), [1, 8, 64, 1024].map((v) => s('text', { x: x(Math.log2(v)), y: hgt - 11, 'text-anchor': v === 1024 ? 'end' : 'middle' }, whole(v))), s('text', { class: 'axis-name', x: 34, y: 11 }, 'surprise')),
      s('path', { class: 'size-line', d: path(curve) }), s('path', { class: 'size-line on', d: path(mine) }), s('circle', { class: 'curve-dot', cx: x(Math.log2(views[view])), cy: y(mean(view)), r: 6 }));
  } });
  function draw() {
    const now = seen[view], start = Math.max(0, at - views[view]);
    swap(page, tokens.map((t, i) => { const v = now[i - 1]; return h('span', { class: `${i === at ? 'chosen' : ''} ${i >= start && i < at ? 'inview' : ''}`, 'data-at': i, style: v ? { '--share': `${Math.round(Math.min(62, 9 * v[0]))}%` } : {} }, t.replace(/\n/g, ''), t.includes('\n') ? h('br') : null); }));
    const [loss, guess, p] = now[at - 1], right = guess === tokens[at];
    swap(told, 'Chosen: ', h('b', {}, `“${clean(tokens[at])}”`), `. With ${views[view]} ${views[view] === 1 ? 'token' : 'tokens'} before it, the model gives it ${percent(loss)}. `, right ? 'That is its first idea.' : ['Its first idea is ', h('b', {}, `“${clean(guess)}”`), ` with ${percent(-Math.log(p))}.`]);
    reads.set({ mean: `${whole(Math.exp(mean(view)))} tokens`, back: whole(views[view]), loss: num(mean(view), 2) });
    const gain = Math.exp(-seen.at(-1)[at - 1][0]) - Math.exp(-seen[5][at - 1][0]); one.redraw(); both.redraw();
    say.textContent = view < 3 ? 'With so little memory the model knows grammar at best. Every name is a surprise, each time.' : view < 6 ? 'Sentences hold together now. What stands one paragraph earlier is already forgotten.' : 'Now the names, the number and the clock from the beginning are still in view.';
    if (gain > 0.5 && labMilestone('horizon:far')) toast('A long memory pays', `“${clean(tokens[at])}” can only be guessed by somebody who still sees the beginning.`);
  }
  sc.on(page, 'click', (e) => { const i = Number(e.target.closest('[data-at]')?.dataset.at); if (i > 0) { at = i; draw(); } });
  sc.on(page, 'keydown', (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); at = Math.min(tokens.length - 1, Math.max(1, at + d)); draw(); } });
  page.tabIndex = 0; page.setAttribute('role', 'application'); page.setAttribute('aria-label', 'The page, token by token. Use the left and right arrow keys to choose a token.');
  at = 24; draw();
  return { el: layout(h('div', { class: 'stack' }, slider({ label: 'Tokens the model may look back', min: 0, max: views.length - 1, step: 1, value: view, format: (v) => String(views[Math.round(v)]), oninput: (v) => { view = Math.round(v); draw(); } }).el, page, told, h('p', { class: 'key' }, h('span', { class: 'k1' }, '■ surprise'), h('span', {}, 'underlined: what the model sees before the chosen token'))),
    say, reads.el, h('p', { class: 'pixel-name' }, 'Chance of the chosen token, by memory'), one.box, h('p', { class: 'pixel-name' }, 'All tokens: this page (blue) and 24 pages of our lessons'), both.box), destroy: sc.destroy };
}
