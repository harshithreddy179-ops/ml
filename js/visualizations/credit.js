// Who gets the credit for a prediction? Features join one by one, in every possible order, and the average decides.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { shapley, walk } from '../algorithms/shapley.js';
import { scope, slider, segmented, button, readouts, board, layout, linear, axes, ticks, num } from './kit.js';

const NAMES = ['Size', 'Metro', 'Age', 'Area'];
const clip = (v, a, b) => Math.min(b, Math.max(a, v));
/** Price in lakh rupees from [square feet, km to the metro, age in years, popular area 0/1]. The parts multiply, so features interact. */
export const PRICE = { real: (x) => x[0] * (0.066 + 0.038 * x[3]) * (1 - 0.028 * x[1]) * (1 - 0.009 * x[2]), plain: (x) => 18 + 0.06 * x[0] - 2.6 * x[1] - 0.7 * x[2] + 34 * x[3] };
const r0 = rng(21), FLATS = Array.from({ length: 60 }, () => [clip(1050 + 330 * gaussian(r0), 450, 2100), clip(3.4 + 2 * gaussian(r0), 0.3, 10), clip(9 + 6 * gaussian(r0), 0, 30), r0() < 0.35 ? 1 : 0]);
const ORDINAL = ['first', 'second', 'third', 'last'];

export default function credit({ order = false } = {}) {
  const sc = scope(); let x = [1500, 1.2, 14, 1], kind = 'real', fair, joined = [], current = null, step = 0; const r = rng(4);
  const fall = board(sc, { label: 'From the average price to this price', height: 262, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 58, r: 62, t: 12, b: 42 }, use = current ? current.order.slice(0, step) : [0, 1, 2, 3], v = current ? current.steps : fair.values, stops = [fair.base]; use.forEach((j) => stops.push(stops.at(-1) + v[j]));
    const all = [fair.base, ...stops, PRICE[kind](x)], lo = Math.min(...all), hi = Math.max(...all), gap = (hi - lo) * 0.08 + 1, sx = linear(lo - gap, hi + gap, pad.l, w - pad.r), row = (hgt - pad.t - pad.b) / 6, y = (i) => pad.t + row * i;
    const names = [['Average', null], ...use.map((j) => [NAMES[j], v[j]])];
    add(layer, [axes({ x: sx, y: (q) => q, w, hgt, pad, xTicks: ticks(lo - gap, hi + gap, 4), yTicks: [], xLabel: 'Price in lakh rupees' }),
      names.map(([name, d], i) => { const from = i ? stops[i - 1] : lo - gap, to = stops[i], a = sx(Math.min(from, to)), b = sx(Math.max(from, to)); return [
        s('text', { class: 'row-name', x: pad.l - 8, y: y(i) + row / 2 + 4, 'text-anchor': 'end' }, name), s('rect', { class: i === 0 ? 'px-none' : d >= 0 ? 'px-a' : 'px-b', x: a, y: y(i) + 4, width: Math.max(1.5, b - a), height: row - 9 }),
        s('line', { class: 'step-line', x1: sx(to), x2: sx(to), y1: y(i) + 4, y2: y(i + 1) + row - 5 }), s('text', { class: 'row-num', x: (i && d < 0 ? a : b) + (i && d < 0 ? -5 : 5), 'text-anchor': i && d < 0 ? 'end' : 'start', y: y(i) + row / 2 + 4 }, i ? `${d >= 0 ? '+' : '−'}${num(Math.abs(d), 1)}` : num(to, 1))]; }),
      (!current || step === 4) && [s('text', { class: 'row-name', x: pad.l - 8, y: y(5) + row / 2 + 4, 'text-anchor': 'end' }, 'This flat'), s('circle', { class: 'p-dot', cx: sx(stops.at(-1)), cy: y(5) + row / 2, r: 6 }), s('text', { class: 'row-num', x: sx(stops.at(-1)) + 11, y: y(5) + row / 2 + 4 }, num(stops.at(-1), 1))]]);
  } });
  const cloud = board(sc, { label: 'Contribution of each feature in every order tried so far', height: 212, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 58, r: 62, t: 24, b: 42 }, all = fair.orders.flatMap((o) => walk(fair.worth, o)), lo = Math.min(0, ...all), hi = Math.max(0, ...all), g = (hi - lo) * 0.06 + 0.5, sx = linear(lo - g, hi + g, pad.l, w - pad.r), row = (hgt - pad.t - pad.b) / 4;
    add(layer, [axes({ x: sx, y: (q) => q, w, hgt, pad, xTicks: ticks(lo - g, hi + g, 4), yTicks: [], xLabel: 'What the feature added when it joined', yLabel: `${joined.length} of 24 orders` }), s('line', { class: 'step-line', x1: sx(0), x2: sx(0), y1: pad.t, y2: hgt - pad.b }),
      NAMES.map((name, j) => { const cy = pad.t + row * (j + 0.5), mean = joined.length ? joined.reduce((t, o) => t + o[j], 0) / joined.length : null; return [s('text', { class: 'row-name', x: pad.l - 8, y: cy + 4, 'text-anchor': 'end' }, name), joined.map((o, i) => s('circle', { class: 'mark g0 soft', cx: sx(o[j]), cy: cy + ((i % 5) - 2) * 3, r: 3.6 })), mean !== null && [s('path', { class: 'mean-bar', d: `M${sx(mean)} ${cy - row * 0.42}V${cy + row * 0.42}` }), s('text', { class: 'row-num', x: w - pad.r + 8, y: cy + 4 }, num(mean, 1))]]; })]);
  } });
  const reads = readouts({ now: ['Predicted price', 'lead'], base: ['Average price'], sum: ['Sum of the shares'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    fall.redraw(); cloud.redraw(); const p = PRICE[kind](x);
    reads.set({ now: `₹ ${num(p, 1)} lakh`, base: num(fair.base, 1), sum: `${p >= fair.base ? '+' : '−'}${num(Math.abs(p - fair.base), 1)}` });
    if (current && step < 4) say.textContent = step ? `${NAMES[current.order[step - 1]]} joined ${ORDINAL[step - 1]} and moved the prediction by ${num(current.steps[current.order[step - 1]], 1)}.` : 'Nobody has joined yet, so we can only guess the average.';
    else if (current) say.textContent = kind === 'plain' ? 'In this model features only add up, so every order gives the same amounts. All dots sit on one spot.' : `This order gave size ${num(current.steps[0], 1)}. In another order size gets a different amount, because it is worth more in a popular area. That is why we average.`;
    else say.textContent = joined.length === 24 ? 'All 24 orders are in. The averages are the Shapley values, and they add up exactly from the average flat to this one.' : 'Blue pushes the price up, orange pulls it down. Press the button to see where these amounts come from.';
  }
  function change() { fair = shapley(PRICE[kind], x, FLATS); joined = []; current = null; clearInterval(timer); draw(); }
  let timer = 0; sc.add(() => clearInterval(timer));
  function one() {
    clearInterval(timer); const o = fair.orders[Math.floor(r() * 24)]; current = { order: o, steps: walk(fair.worth, o) }; step = 0; draw();
    timer = setInterval(() => { step += 1; if (step === 4) { clearInterval(timer); if (joined.length < 24) joined.push(current.steps); } draw(); }, 620);
  }
  function every(byHand) { clearInterval(timer); current = null; joined = fair.orders.map((o) => walk(fair.worth, o)); draw(); if (byHand && labMilestone('credit:fair')) toast('Shared fairly', 'You averaged over every order. That is the whole definition of a Shapley value.'); }
  const dials = [[0, 'Size', 450, 2100, 10, (v) => `${v} sq ft`], [1, 'Distance to the metro', 0.3, 10, 0.1, (v) => `${v.toFixed(1)} km`], [2, 'Age', 0, 30, 1, (v) => `${v} years`]].map(([j, label, min, max, st, format]) => slider({ label, min, max, step: st, value: x[j], format, oninput: (v) => { x[j] = v; change(); } }).el);
  const area = segmented({ show: true, label: 'Area', value: '1', options: [['0', 'Ordinary'], ['1', 'Popular']], onchange: (v) => { x[3] = Number(v); change(); } });
  const models = segmented({ show: true, label: 'Model', value: kind, options: [['real', 'Features interact'], ['plain', 'Features only add']], onchange: (v) => { kind = v; change(); } });
  change(); if (order) every(false);
  return { el: layout([fall.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ Raises the price'), h('span', { class: 'k1' }, '■ Lowers it')), cloud.box], reads.el, say, h('div', { class: 'btn-row' }, button('Join in a random order', one, 'primary'), button('All 24 orders', () => every(true))), ...dials, area.el, models.el), destroy: sc.destroy };
}
