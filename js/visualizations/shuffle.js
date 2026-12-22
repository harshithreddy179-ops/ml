// Permutation importance: spoil one column and see how much worse a trained model becomes.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { boost, boosted } from '../algorithms/tree.js';
import { shuffled } from '../algorithms/shapley.js';
import { scope, checkbox, button, readouts, board, layout, linear, axes, num } from './kit.js';

const clip = (v, a, b) => Math.min(b, Math.max(a, v));
const COLUMNS = ['Size', 'Distance to metro', 'Age', 'Door number', 'Size in m²'];
/** Invented flats. The door number has nothing to do with the price; the last column repeats the first with small rounding errors. */
export function flats(seed, n, twin) {
  const r = rng(seed), X = [], y = [];
  for (let i = 0; i < n; i += 1) { const size = clip(1050 + 330 * gaussian(r), 450, 2100), metro = clip(3.6 + 2.1 * gaussian(r), 0.2, 10), age = clip(9 + 6 * gaussian(r), 0, 30), row = [size, metro, age, Math.ceil(400 * r())]; if (twin) row.push(size / 10.764 + 1.5 * gaussian(r)); X.push(row); y.push(20 + 0.075 * size * (1 - 0.03 * metro) - 0.75 * age + 3 * gaussian(r)); }
  return { X, y };
}
export default function shuffle({ twin: first = false } = {}) {
  const sc = scope(); let twin = first, model, test, says, base, bars = [], hot = null, spoiled = null; const r = rng(9);
  const error = (X) => X.reduce((t, x, i) => t + Math.abs(boosted(model, x) - test.y[i]), 0) / X.length;
  const plot = board(sc, { label: 'Predicted against real price for 150 flats the model has not seen', height: 340, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 44, r: 12, t: 24, b: 38 }, sx = linear(20, 180, pad.l, w - pad.r), sy = linear(20, 180, hgt - pad.b, pad.t), p = spoiled ? spoiled.map((x) => boosted(model, x)) : says;
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [20, 60, 100, 140, 180], yTicks: [20, 60, 100, 140, 180], xLabel: 'Real price (lakh)', yLabel: 'Predicted price' }), s('path', { class: 'line-truth', d: `M${sx(20)} ${sy(20)}L${sx(180)} ${sy(180)}` }),
      spoiled && p.map((v, i) => s('line', { class: 'residual', x1: sx(test.y[i]), x2: sx(test.y[i]), y1: sy(says[i]), y2: sy(v) })), p.map((v, i) => s('circle', { class: `mark ${spoiled ? 'g5' : 'g0'}`, cx: sx(clip(test.y[i], 20, 180)), cy: sy(clip(v, 20, 180)), r: 3.6 }))]);
  } });
  const reads = readouts({ now: ['Average error now', 'lead'], base: ['Error with every column intact'] }), say = h('p', { class: 'status', role: 'status' }), list = h('div', { class: 'cols' });
  function draw() {
    plot.redraw(); reads.set({ now: `${num(spoiled ? error(spoiled) : base, 1)} lakh`, base: `${num(base, 1)} lakh` });
    const top = Math.max(1, ...bars.filter(Boolean));
    const names = COLUMNS.slice(0, twin ? 5 : 4), kids = names.map((name, j) => h('button', { type: 'button', class: 'col-row', 'aria-pressed': String(hot === j), 'aria-label': `Shuffle ${name}`, onclick: () => spoil(j) }, h('b', {}, name), h('span', { class: 'lane' }, h('i', { style: { width: `${bars[j] ? Math.max(0, (bars[j] / top) * 100) : 0}%` } })), h('span', { class: 'num' }, bars[j] === undefined ? 'Shuffle' : `+${num(Math.max(0, bars[j]), 1)}`)));
    const focus = [...list.children].indexOf(document.activeElement); list.replaceChildren(...kids); if (focus >= 0) kids[focus]?.focus();
    if (hot === null) say.textContent = 'Every dot is a flat. On the dashed line the prediction is exact. Now shuffle one column among the flats.';
    else if (hot === 3) say.textContent = 'Nothing happened. The model never used the door number, so spoiling it costs nothing.';
    else if (twin && (hot === 0 || hot === 4)) say.textContent = 'Size now looks less important than before, because its twin still carries the information. Two related columns hide each other.';
    else say.textContent = `The model still believes the column, but the column now belongs to other flats. The error grew by ${num(bars[hot], 1)} lakh. That number is the importance.`;
  }
  function spoil(j) { hot = j; spoiled = shuffled(test.X, j, r); let t = 0; for (let k = 0; k < 12; k += 1) t += error(shuffled(test.X, j, r)); bars[j] = t / 12 - base; draw(); if (twin && bars[0] !== undefined && bars[4] !== undefined && labMilestone('shuffle:twin')) toast('Twins', 'Each of two related columns looks weak while the other one covers for it.'); }
  function make() { const train = flats(3, 320, twin); test = flats(77, 150, twin); model = boost(train.X, train.y, { rounds: 120, rate: 0.12, depth: 2, minLeaf: 8 }); says = test.X.map((x) => boosted(model, x)); base = error(test.X); bars = []; hot = null; spoiled = null; draw(); }
  const pair = checkbox('Add a twin: the size again, in square metres', twin, (v) => { twin = v; make(); });
  make();
  return { el: layout([plot.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● Prediction'), h('span', { class: 'k1' }, '● Prediction with one column shuffled'), h('span', {}, '– – Exact'))], reads.el, say, h('p', { class: 'lab-name' }, 'Press a column to shuffle it'), list, pair.el, h('div', { class: 'btn-row' }, button('Put everything back', () => { hot = null; spoiled = null; draw(); }))), destroy: sc.destroy };
}
