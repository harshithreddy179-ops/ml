// Calibration: does "70% sure" come true 70% of the time?
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { bins, ece, brier, platt, isotonic } from '../algorithms/calibration.js';
import { auc } from '../algorithms/metrics.js';
import { scope, slider, segmented, button, readouts, board, layout, linear, axes, num } from './kit.js';

const sigmoid = (z) => 1 / (1 + Math.exp(-z));
/** Cases with a true chance q. The model reports sigmoid(heat · logit(q) + shift): right order, wrong confidence. */
export function forecasts(seed, n, heat, shift) { const r = rng(seed); return Array.from({ length: n }, () => { const z = 1.7 * gaussian(r); return { p: sigmoid(heat * z + shift), y: r() < sigmoid(z) ? 1 : 0 }; }); }
export default function promises({ heat: first = 2.4 } = {}) {
  const sc = scope(); let heat = first, shift = 0, fix = 'none', n = 3000, seed = 5, raw, held, now;
  const chart = board(sc, { label: 'What the model promised against what happened', height: 470, role: 'img', draw(layer, w, hgt) {
    const side = Math.min(w - 60, hgt - 140), l = 46 + (w - 60 - side) / 2, pad = { l, r: w - l - side, t: 24, b: hgt - 24 - side }, sx = linear(0, 1, l, l + side), sy = linear(0, 1, 24 + side, 24), list = bins(now), most = Math.max(...list.map((b) => b.n)), base = hgt - 8, tall = 62, pct = (v) => `${Math.round(100 * v)}%`, filled = list.filter((b) => b.n >= 5);
    add(layer, [axes({ x: sx, y: sy, w, hgt: 24 + side + pad.b, pad, xTicks: [0, 0.25, 0.5, 0.75, 1], yTicks: [0, 0.25, 0.5, 0.75, 1], fx: pct, fy: pct, yLabel: 'How often it came true' }), s('path', { class: 'line-truth', d: `M${sx(0)} ${sy(0)}L${sx(1)} ${sy(1)}` }),
      filled.map((b) => s('line', { class: 'residual', x1: sx(b.p), x2: sx(b.p), y1: sy(b.p), y2: sy(b.y) })), s('path', { class: 'line-a', d: filled.map((b, i) => `${i ? 'L' : 'M'}${sx(b.p)} ${sy(b.y)}`).join('') }), filled.map((b) => s('circle', { class: 'p-dot', cx: sx(b.p), cy: sy(b.y), r: 5.5 })),
      list.map((b, i) => s('rect', { class: 'px-none', x: sx(i / 10) + 1, width: side / 10 - 2, y: base - (tall * b.n) / most, height: (tall * b.n) / most })), s('g', { class: 'axes' }, s('text', { class: 'axis-name', x: l + side, y: base - tall - 5, 'text-anchor': 'end' }, 'How many predictions of each size'))]);
  } });
  const reads = readouts({ gap: ['Average gap (ECE)', 'lead'], brier: ['Brier score'], auc: ['Order (AUC)'] }), say = h('p', { class: 'status', role: 'status' });
  function calc() {
    raw = forecasts(seed, n, heat, shift); held = forecasts(seed + 500, 600, heat, shift); const f = fix === 'platt' ? platt(held) : fix === 'isotonic' ? isotonic(held) : (p) => p; now = raw.map(({ p, y }) => ({ p: f(p), y })); chart.redraw();
    const e = ece(now), hi = now.filter((q) => q.p > 0.85), came = hi.reduce((t, q) => t + q.y, 0) / Math.max(1, hi.length), said = hi.reduce((t, q) => t + q.p, 0) / Math.max(1, hi.length);
    reads.set({ gap: `${num(100 * e, 1)} points`, brier: num(brier(now), 3), auc: num(auc(now.map(({ p, y }) => ({ s: p, y }))), 3) });
    say.textContent = fix !== 'none' ? `Repaired on 600 separate cases. The promises now hold, while the order of the cases, and so AUC, ${fix === 'platt' ? 'is exactly the same' : 'has hardly moved'}.` : e < 0.03 ? 'Well calibrated. When it says 70%, it is right about 70% of the time.' : hi.length > 20 ? `When this model says about ${Math.round(100 * said)}%, it comes true ${Math.round(100 * came)}% of the time. ${came < said ? 'It is too sure of itself.' : 'It is too timid.'}` : 'It never dares to say more than 85%, even where it could. It is too timid.';
    if (fix !== 'none' && ece(raw) > 0.06 && e < 0.035 && labMilestone('promises:kept')) toast('Promises kept', 'Same ranking, honest numbers.');
  }
  const hotter = slider({ label: 'Confidence of the model', min: 0.25, max: 5, log: true, value: heat, format: (v) => (v < 0.85 ? 'too timid' : v < 1.18 ? 'about right' : v < 3 ? 'too sure' : 'far too sure'), oninput: (v) => { heat = v; calc(); } });
  const lean = slider({ label: 'Leaning towards yes or no', min: -2, max: 2, step: 0.1, value: 0, format: (v) => (Math.abs(v) < 0.05 ? 'none' : v > 0 ? `yes, ${v.toFixed(1)}` : `no, ${(-v).toFixed(1)}`), oninput: (v) => { shift = v; calc(); } });
  const fixes = segmented({ show: true, label: 'Repair', value: fix, options: [['none', 'None'], ['platt', 'Platt (a curve)'], ['isotonic', 'Isotonic (steps)']], onchange: (v) => { fix = v; calc(); } });
  calc();
  return { el: layout([chart.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● Predictions grouped by size'), h('span', {}, '– – Every promise kept'))], reads.el, say, hotter.el, lean.el, fixes.el, h('div', { class: 'btn-row' }, button('New cases', () => { seed += 1; calc(); }))), destroy: sc.destroy };
}
