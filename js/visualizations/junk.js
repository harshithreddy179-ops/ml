// Three columns that matter, and as many useless ones as you like. The model cannot tell them apart by itself.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { leastSquares, lassoTable, linearly, correlation, squaredError } from '../algorithms/columns.js';
import { scope, slider, segmented, readouts, board, layout, linear, axes, ticks, num, button } from './kit.js';

const REAL = [3, -2, 1.5], N = 60, MOST = 50, NOISE = 2;
/** A table in which only the first three columns matter. */
export function table(seed, n) {
  const r = rng(seed), X = Array.from({ length: n }, () => Array.from({ length: 3 + MOST }, () => gaussian(r)));
  return { X, y: X.map((row) => 10 + REAL.reduce((t, w, j) => t + w * row[j], 0) + NOISE * gaussian(r)) };
}
const keep = (X, list) => X.map((row) => list.map((j) => row[j]));
/** Returns the weights of all columns that were offered: 0 for those left out. */
export function choose(way, X, y, count) {
  const offered = [...Array(count).keys()], spread = (list, w) => { const out = Array(count + 1).fill(0); out[0] = w[0]; list.forEach((j, i) => { out[j + 1] = w[i + 1]; }); return out; };
  if (way === 'filter') { const list = offered.map((j) => [j, Math.abs(correlation(X.map((r) => r[j]), y))]).sort((a, b) => b[1] - a[1]).slice(0, 5).map((q) => q[0]); return spread(list, leastSquares(keep(X, list), y)); }
  if (way === 'lasso') return lassoTable(keep(X, offered), y, 0.42);
  return leastSquares(keep(X, offered), y);
}
export default function junk({ way: first = 'all', count: begin = 0 } = {}) {
  const sc = scope(); let way = first, extra = begin, seed = 4, own, fresh, curves;
  const miss = (w, set, k) => Math.sqrt(squaredError(linearly(w, keep(set.X, [...Array(k).keys()])), set.y));
  const graph = board(sc, { label: 'Typical miss for every number of useless columns', height: 280, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 40, r: 74, t: 28, b: 42 }, top = 7, sx = linear(0, MOST, pad.l, w - pad.r), sy = linear(0, top, hgt - pad.b, pad.t), line = (key) => curves.map((c, i) => `${i ? 'L' : 'M'}${sx(c.k).toFixed(1)} ${sy(Math.min(top, c[key])).toFixed(1)}`).join(''), now = curves.find((c) => c.k === extra), last = curves.at(-1), gap = Math.abs(sy(Math.min(top, last.out)) - sy(last.own)) < 16 ? 9 : 0;
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [0, 10, 20, 30, 40, 50], yTicks: ticks(0, top, 4), xLabel: 'Useless columns', yLabel: 'Typical miss' }), s('path', { class: 'part', d: `M${pad.l} ${sy(NOISE)}H${w - pad.r}` }), s('path', { class: 'line-a', d: line('own') }), s('path', { class: 'line-b', d: line('out') }), s('line', { class: 'now-line', x1: sx(extra), x2: sx(extra), y1: pad.t, y2: hgt - pad.b }),
      s('circle', { class: 'mark g0', cx: sx(extra), cy: sy(now.own), r: 5.5 }), s('circle', { class: 'mark g5', cx: sx(extra), cy: sy(Math.min(top, now.out)), r: 5.5 }), s('text', { class: 'end-label b', x: w - pad.r + 8, y: sy(Math.min(top, last.out)) + 4 - gap }, 'New rows'), s('text', { class: 'end-label a', x: w - pad.r + 8, y: sy(last.own) + 4 + gap }, 'Its own')]);
  } });
  const bars = board(sc, { label: 'The weight given to every column', height: 190, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 40, r: 74, t: 28, b: 16 }, weights = curves.find((c) => c.k === extra).w.slice(1), sy = linear(-4, 4, hgt - pad.b, pad.t), wide = (w - pad.l - pad.r) / (3 + MOST);
    add(layer, [axes({ x: sy, y: sy, w, hgt, pad, xTicks: [], yTicks: [-3, 0, 3], yLabel: 'Learned weight of each column' }), s('line', { class: 'step-line', x1: pad.l, x2: w - pad.r, y1: sy(0), y2: sy(0) }), weights.map((v, j) => { const q = Math.max(-4, Math.min(4, v)); return s('rect', { class: `bar ${j < 3 ? 'g0' : 'g5'}`, x: pad.l + j * wide + 0.5, width: Math.max(1.5, wide - 1.5), y: Math.min(sy(q), sy(0)), height: Math.max(0.6, Math.abs(sy(q) - sy(0))) }); })]);
  } });
  const reads = readouts({ out: ['Typical miss on 500 new rows', 'lead'], own: [`On its own ${N} rows`], used: ['Columns used'] }), say = h('p', { class: 'status', role: 'status' });
  function learn() { curves = []; for (let k = 0; k <= MOST; k += 2) { const w = choose(way, own.X, own.y, 3 + k); curves.push({ k, w, own: miss(w, own, 3 + k), out: miss(w, fresh, 3 + k) }); } show(); }
  function show() {
    const now = curves.find((c) => c.k === extra), used = now.w.slice(1).filter((v) => v !== 0).length, real = now.w.slice(1, 4).filter((v) => v !== 0).length; graph.redraw(); bars.redraw();
    reads.set({ out: num(now.out), own: num(now.own), used: String(used) });
    say.textContent = extra === 0 ? 'Three useful columns and nothing else. Now add some useless ones: columns of pure chance.' : way === 'all' ? (now.out > 1.5 * curves[0].out ? 'It has found “patterns” in columns of pure chance. Its own rows look better and better, new rows get worse.' : 'The useless columns receive small weights. Each one is a little bit of noise added to every prediction.')
      : way === 'filter' ? `The five columns with the strongest correlation are kept, ${real} of them real. Some chance columns look good by luck, but there are few of them.` : `The penalty has set ${3 + extra - used} of ${3 + extra} weights to exactly zero. The price is that the real weights are a little too small.`;
    if (way !== 'all' && extra >= 40 && now.out < 0.6 * miss(choose('all', own.X, own.y, 3 + extra), fresh, 3 + extra) && labMilestone('junk:sorted')) toast('Sorted out', 'Forty columns of noise, and the predictions survived.');
  }
  function fresher() { own = table(seed, N); fresh = table(seed + 900, 500); learn(); }
  const many = slider({ label: 'Useless columns', min: 0, max: MOST, step: 2, value: extra, format: String, oninput: (v) => { extra = v; show(); } });
  const pick = segmented({ show: true, label: 'Which columns may stay?', value: way, options: [['all', 'All of them'], ['filter', 'Best five by correlation'], ['lasso', 'Let the lasso decide']], onchange: (v) => { way = v; learn(); } });
  fresher();
  return { el: layout([graph.box, bars.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ Real columns'), h('span', { class: 'k1' }, '■ Useless columns'), h('span', {}, '– – The noise nobody can predict'))], reads.el, say, many.el, pick.el, h('div', { class: 'btn-row' }, button('New data', () => { seed += 1; fresher(); }))), destroy: sc.destroy };
}
