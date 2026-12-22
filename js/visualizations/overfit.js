// Curves of any degree through noisy points: too simple, about right, and far too eager.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { ridge, curveAt, mse } from '../algorithms/polynomial.js';
import { scope, slider, segmented, readouts, button, board, layout, linear, axes, ticks, num } from './kit.js';

const truth = (x) => 50 + 26 * Math.sin(0.72 * x) + 1.6 * (x - 5);
function draw1(seed, n, noise) { const r = rng(seed); return Array.from({ length: n }, (_, i) => { const x = 0.35 + (9.3 * (i + 0.8 * r())) / n; return [x, truth(x) + noise * gaussian(r)]; }); }

export default function overfit({ degree = 3, many = false } = {}) {
  const sc = scope(); let d = degree, n = 15, lam = 0, seed = 12, crowd = many;
  const NOISE = 7, MAX = 13, PAD = { l: 38, r: 12, t: 26, b: 38 };
  let train, fresh, w, errors, group = [];
  const chart = board(sc, { label: 'Points and a fitted curve', height: 360, role: 'img', draw(layer, wd, hgt) {
    const sx = linear(0, 10, PAD.l, wd - PAD.r), sy = linear(0, 100, hgt - PAD.b, PAD.t), id = 'overfit-clip';
    const line = (f) => { let p = ''; for (let i = 0; i <= 200; i += 1) { const x = i / 20; p += `${i ? 'L' : 'M'}${sx(x).toFixed(1)} ${sy(Math.max(-400, Math.min(500, f(x)))).toFixed(1)}`; } return p; };
    add(layer, [s('clipPath', { id }, s('rect', { x: PAD.l, y: PAD.t - 8, width: wd - PAD.l - PAD.r, height: hgt - PAD.t - PAD.b + 8 })), axes({ x: sx, y: sy, w: wd, hgt, pad: PAD, xTicks: ticks(0, 10), yTicks: ticks(0, 100), xLabel: 'x', yLabel: 'y' }),
      s('g', { 'clip-path': `url(#${id})` }, crowd ? group.map((g) => s('path', { class: 'line-ghost', d: line((x) => curveAt(g, x)) })) : null,
        s('path', { class: 'line-truth', d: line(truth) }), crowd ? s('path', { class: 'line-b', d: line((x) => group.reduce((t, g) => t + curveAt(g, x), 0) / group.length) }) : s('path', { class: 'line-a', d: line((x) => curveAt(w, x)) })),
      !crowd && [fresh.filter((_, i) => i % 3 === 0).map(([x, y]) => s('circle', { class: 'mark g4 fresh', cx: sx(x), cy: sy(y), r: 3.6 })), train.map(([x, y]) => s('circle', { class: 'p-dot', cx: sx(x), cy: sy(y), r: 5 }))]]);
  } });
  const bend = board(sc, { label: 'Error on training points and on new points for every degree', height: 220, role: 'img', draw(layer, wd, hgt) {
    const top = 400, sx = linear(0, MAX, PAD.l, wd - 84), sy = linear(0, top, hgt - PAD.b, PAD.t), cap = (v) => Math.min(top, v);
    const path = (key) => errors.map((e, i) => `${i ? 'L' : 'M'}${sx(i).toFixed(1)} ${sy(cap(e[key])).toFixed(1)}`).join('');
    add(layer, [axes({ x: sx, y: sy, w: wd - 72, hgt, pad: PAD, xTicks: [0, 3, 6, 9, 12], yTicks: [0, 100, 200, 300, 400], xLabel: 'Degree', yLabel: 'Mean squared error' }),
      s('line', { class: 'now-line', x1: sx(d), x2: sx(d), y1: PAD.t, y2: hgt - PAD.b }), s('path', { class: 'line-a', d: path('train') }), s('path', { class: 'line-b', d: path('fresh') }),
      s('circle', { class: 'curve-dot', cx: sx(d), cy: sy(cap(errors[d].train)), r: 5 }), s('circle', { class: 'mark g5', cx: sx(d), cy: sy(cap(errors[d].fresh)), r: 5 }),
      s('text', { class: 'end-label a', x: wd - 74, y: sy(cap(errors[MAX].train)) + 4 }, 'Training'), s('text', { class: 'end-label b', x: wd - 74, y: Math.min(sy(cap(errors[MAX].fresh)) + 4, sy(cap(errors[MAX].train)) - 14) }, 'New points')]);
  } });
  const reads = readouts({ fresh: ['Error on new points', 'lead'], train: ['Error on training points'], big: ['Largest weight'] }), say = h('p', { class: 'status', role: 'status' });
  const key = h('p', { class: 'key' });
  let found = false;
  function make() { train = draw1(seed, n, NOISE); fresh = draw1(seed + 900, 240, NOISE); calc(); }
  function calc() {
    errors = Array.from({ length: MAX + 1 }, (_, k) => { const v = ridge(train, k, lam); return { train: mse(v, train), fresh: mse(v, fresh) }; });
    w = ridge(train, d, lam); if (crowd) group = Array.from({ length: 30 }, (_, i) => ridge(draw1(2000 + i, n, NOISE), d, lam));
    draw();
  }
  function draw() {
    chart.redraw(); bend.redraw();
    const e = errors[d], best = errors.reduce((b, q, i) => (q.fresh < errors[b].fresh ? i : b), 0);
    reads.set({ fresh: num(e.fresh, 0), train: num(e.train, 0), big: num(Math.max(...w.slice(1).map(Math.abs), 0), 0) });
    key.replaceChildren(...(crowd ? [h('span', {}, '– – The true curve'), h('span', { class: 'k0' }, '— 30 fits, each on its own sample'), h('span', { class: 'k1' }, '— Their average')] : [h('span', {}, '● Training points'), h('span', { class: 'k0' }, '○ New points'), h('span', {}, '– – The true curve, which a real project never shows you')]));
    if (crowd) say.textContent = d <= 1 ? 'High bias: all thirty curves agree with each other, and all of them are wrong in the same way.' : d <= 5 ? 'The curves agree with each other, and their average sits on the truth. Bias and variance are both small.' : 'High variance: the average may be close, but each single curve is thrown around by the particular points it saw. You only ever get one of them.';
    else say.textContent = d < 3 ? 'Too simple. It is wrong about the training points and the new points alike. This is underfitting.' : e.fresh > 1.6 * errors[best].fresh ? 'It has learned the noise. Training error keeps falling while error on new points rises. This is overfitting.' : `A sensible range. For this sample, degree ${best} does best on new points.`;
    if (!crowd && d >= 10 && lam > 0 && e.fresh < 1.35 * errors[best].fresh && !found) { found = true; if (labMilestone('overfit:tamed')) toast('Tamed', 'A flexible curve, kept calm by a penalty on its weights.'); }
  }
  const degrees = slider({ label: 'Degree of the curve', min: 0, max: MAX, step: 1, value: d, format: (v) => String(v), oninput: (v) => { d = v; calc(); } });
  const sizes = slider({ label: 'Training points', min: 8, max: 80, step: 1, value: n, format: (v) => String(v), oninput: (v) => { n = v; make(); } });
  const STEPS = [0, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100], calm = slider({ label: 'Penalty on large weights (λ)', min: 0, max: 7, step: 1, value: 0, format: (v) => String(STEPS[v]), oninput: (v) => { lam = STEPS[v]; calc(); } });
  const views = segmented({ show: true, label: 'View', value: crowd ? 'many' : 'one', options: [['one', 'One sample'], ['many', 'Thirty samples']], onchange: (v) => { crowd = v === 'many'; calc(); } });
  make();
  return { el: layout([chart.box, key, bend.box], reads.el, say, degrees.el, calm.el, sizes.el, views.el, h('div', { class: 'btn-row' }, button('New sample', () => { seed += 1; make(); }))), destroy: sc.destroy };
}
