// Gradient boosting on one feature: every small tree is fitted to what the others left over.
import { h, s, add } from '../dom.js';
import { rng, gaussian } from '../algorithms/random.js';
import { boost, boosted } from '../algorithms/tree.js';
import { scope, slider, readouts, button, board, layout, linear, axes, ticks, num, segmented } from './kit.js';

const truth = (x) => 50 + 24 * Math.sin(0.8 * x) + (x > 6.2 ? 14 : 0);
const sample = (seed, n) => { const r = rng(seed); return Array.from({ length: n }, () => { const x = 0.2 + 9.6 * r(); return [x, truth(x) + 6 * gaussian(r)]; }); };
export default function boosting({ rounds = 1, rate = 0.5 } = {}) {
  const sc = scope(), MAX = 200, PAD = { l: 38, r: 12, t: 26, b: 36 }, train = sample(4, 45), fresh = sample(77, 300), X = train.map((p) => [p[0]]), Y = train.map((p) => p[1]);
  let n = rounds, lr = rate, depth = 1, model, errors;
  const fit = () => { model = boost(X, Y, { rounds: MAX, rate: lr, depth }); const err = (pts) => { const now = pts.map(() => model.start), out = [mean(pts, now)]; for (const t of model.trees) { const one = { start: 0, rate: lr, trees: [t] }; pts.forEach((p, i) => { now[i] += boosted(one, [p[0]]); }); out.push(mean(pts, now)); } return out; }; errors = { train: err(train), fresh: err(fresh) }; draw(); };
  const mean = (pts, now) => pts.reduce((t, p, i) => t + (p[1] - now[i]) ** 2, 0) / pts.length;
  const step = (f, sx, sy) => { let d = '', prev = null; for (let i = 0; i <= 400; i += 1) { const x = i / 40, y = f(x); d += prev === null ? `M${sx(x)} ${sy(y).toFixed(1)}` : y !== prev ? `H${sx(x).toFixed(1)}V${sy(y).toFixed(1)}` : ''; prev = y; } return `${d}H${sx(10)}`; };
  const top = board(sc, { label: 'Data and the sum of all trees so far', height: 270, role: 'img', draw(layer, w, hgt) {
    const sx = linear(0, 10, PAD.l, w - PAD.r), sy = linear(0, 100, hgt - PAD.b, PAD.t); let d = ''; for (let i = 0; i <= 200; i += 1) d += `${i ? 'L' : 'M'}${sx(i / 20).toFixed(1)} ${sy(truth(i / 20)).toFixed(1)}`;
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad: PAD, xTicks: ticks(0, 10), yTicks: [0, 25, 50, 75, 100], xLabel: 'x', yLabel: 'The model so far' }), s('path', { class: 'line-truth', d, 'stroke-opacity': 0.5 }), train.map(([x, y]) => s('line', { class: 'residual', x1: sx(x), x2: sx(x), y1: sy(y), y2: sy(boosted(model, [x], n)) })), s('path', { class: 'line-a', d: step((x) => boosted(model, [x], n), sx, sy) }), train.map(([x, y]) => s('circle', { class: 'p-dot', cx: sx(x), cy: sy(y), r: 3.8 }))]);
  } });
  const low = board(sc, { label: 'What is left over, and the next tree fitted to it', height: 210, role: 'img', draw(layer, w, hgt) {
    const sx = linear(0, 10, PAD.l, w - PAD.r), sy = linear(-45, 45, hgt - PAD.b, PAD.t), next = model.trees[Math.min(n, MAX - 1)], one = { start: 0, rate: 1, trees: [next] };
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad: PAD, xTicks: ticks(0, 10), yTicks: [-40, -20, 0, 20, 40], xLabel: 'x', yLabel: 'What is left over, and the next tree' }), s('line', { class: 'ink-line', x1: sx(0), x2: sx(10), y1: sy(0), y2: sy(0) }), train.map(([x, y]) => { const r = y - boosted(model, [x], n); return s('circle', { class: 'mark g5', cx: sx(x), cy: sy(r), r: 3.6 }); }), n < MAX && s('path', { class: 'line-c', d: step((x) => boosted(one, [x]), sx, sy) })]);
  } });
  const reads = readouts({ fresh: ['Error on new points', 'lead'], train: ['Error on training points'], n: ['Trees added'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    top.redraw(); low.redraw();
    const best = errors.fresh.indexOf(Math.min(...errors.fresh));
    reads.set({ fresh: num(errors.fresh[n], 1), train: num(errors.train[n], 1), n: String(n) });
    say.textContent = n === 0 ? 'No trees yet. The model predicts the average for everyone, and everything else is left over.' : errors.fresh[n] > 1.25 * errors.fresh[best] && n > best ? `Too many. New points were predicted best with ${best} trees. The later ones are fitting noise.` : n < best / 3 ? 'There is still a clear pattern in what is left over. Add another tree.' : `Close to the best. With this learning rate the lowest error on new points comes at ${best} trees.`;
  }
  const count = slider({ label: 'Trees', min: 0, max: MAX, step: 1, value: n, format: (v) => String(v), oninput: (v) => { n = v; draw(); } });
  const more = (k) => { n = Math.min(MAX, n + k); count.set(n); draw(); };
  const rates = segmented({ show: true, label: 'Learning rate', value: String(rate), options: [['0.05', '0.05'], ['0.2', '0.2'], ['0.5', '0.5'], ['1', '1']], onchange: (v) => { lr = Number(v); fit(); } });
  const depths = segmented({ show: true, label: 'Questions in a row per tree', value: '1', options: [['1', '1'], ['2', '2'], ['4', '4']], onchange: (v) => { depth = Number(v); fit(); } });
  fit();
  return { el: layout([top.box, low.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— Sum of all trees'), h('span', { class: 'k1' }, '| What is left over'), h('span', { class: 'k2' }, '— The next tree'))], reads.el, say, h('div', { class: 'btn-row' }, button('Add one tree', () => more(1), 'primary'), button('Add ten', () => more(10)), button('Start again', () => { n = 0; count.set(0); draw(); }, 'quiet')), count.el, rates.el, depths.el), destroy: sc.destroy };
}
