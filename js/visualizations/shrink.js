// Two weights, one bowl of error, and a budget. A round budget shrinks weights; a pointed one removes them.
import { h, s, add } from '../dom.js';
import { soft } from '../algorithms/polynomial.js';
import { scope, slider, segmented, readouts, board, handle, layout, linear, axes, num } from './kit.js';

const A = [1, 0.35, 0.8]; // curvature of the error: a, b, c in a u² + 2 b u v + c v²
const error = (w, o) => { const u = w[0] - o[0], v = w[1] - o[1]; return A[0] * u * u + 2 * A[1] * u * v + A[2] * v * v; };
/** Minimises error + λ‖w‖² (ridge) or error + λ‖w‖₁ (lasso). */
export function solveTwo(o, lambda, kind) {
  if (kind === 'ridge') { const a = A[0] + lambda, c = A[2] + lambda, p = A[0] * o[0] + A[1] * o[1], q = A[1] * o[0] + A[2] * o[1], det = a * c - A[1] ** 2; return [(c * p - A[1] * q) / det, (a * q - A[1] * p) / det]; }
  let w = [...o];
  for (let i = 0; i < 300; i += 1) { w = [soft(A[0] * o[0] - A[1] * (w[1] - o[1]), lambda / 2) / A[0], w[1]]; w = [w[0], soft(A[2] * o[1] - A[1] * (w[0] - o[0]), lambda / 2) / A[2]]; }
  return w;
}
export default function shrink({ kind: first = 'lasso' } = {}) {
  const sc = scope(), LIM = 4; let kind = first, lam = 1, o = [2.6, 1.1], sx = linear(-LIM, LIM, 0, 1), sy = sx;
  const put = (v) => { o = v.map((q) => Math.round(Math.max(-3.6, Math.min(3.6, q)) * 20) / 20); draw(); };
  const grip = handle(sc, { label: 'Best weights without a penalty', move: (x, y) => put([sx.invert(x), sy.invert(y)]), nudge: (dx, dy) => put([o[0] + dx * 0.1, o[1] + dy * 0.1]) });
  const map = board(sc, { label: 'Error contours, the penalty budget and the best allowed weights', height: 400, over: [grip.node], draw(layer, w, hgt) {
    const side = Math.min(w - 44, hgt - 62), l = 34 + (w - 44 - side) / 2, pad = { l, r: w - l - side, t: 26, b: hgt - 26 - side }; sx = linear(-LIM, LIM, l, l + side); sy = linear(-LIM, LIM, 26 + side, 26);
    const best = solveTwo(o, lam, kind), e = error(best, o), size = kind === 'ridge' ? Math.hypot(...best) : Math.abs(best[0]) + Math.abs(best[1]);
    const ring = (level) => { let d = ''; for (let i = 0; i <= 72; i += 1) { const t = (i / 36) * Math.PI, u = Math.cos(t), v = Math.sin(t), r = Math.sqrt(level / (A[0] * u * u + 2 * A[1] * u * v + A[2] * v * v)); d += `${i ? 'L' : 'M'}${sx(o[0] + r * u).toFixed(1)} ${sy(o[1] + r * v).toFixed(1)}`; } return d; };
    const id = 'shrink-clip', budget = kind === 'ridge' ? s('circle', { class: 'reach', cx: sx(0), cy: sy(0), r: sx(size) - sx(0) }) : s('path', { class: 'reach', d: `M${sx(size)} ${sy(0)}L${sx(0)} ${sy(size)}L${sx(-size)} ${sy(0)}L${sx(0)} ${sy(-size)}Z` });
    let trail = ''; for (let i = 0; i <= 80; i += 1) { const q = solveTwo(o, 10 ** (-3 + i / 16) - 0.001, kind); trail += `${i ? 'L' : 'M'}${sx(q[0]).toFixed(1)} ${sy(q[1]).toFixed(1)}`; }
    add(layer, [s('clipPath', { id }, s('rect', { x: l, y: 26, width: side, height: side })), axes({ x: sx, y: sy, w, hgt, pad, xTicks: [-4, -2, 0, 2, 4], yTicks: [-4, -2, 0, 2, 4], xLabel: 'Weight 1', yLabel: 'Weight 2' }),
      s('g', { 'clip-path': `url(#${id})` }, s('path', { class: 'part', d: `M${sx(-LIM)} ${sy(0)}H${sx(LIM)}M${sx(0)} ${sy(-LIM)}V${sy(LIM)}` }), [0.3, 1.2, 2.7, 4.8, 8].map((v) => s('path', { class: 'level', 'stroke-opacity': 0.4, d: ring(v) })), e > 0.001 && s('path', { class: 'level', 'stroke-width': 2.6, d: ring(e) }), budget, s('path', { class: 'path-ghost', d: trail }), s('circle', { class: 'mark g5', cx: sx(best[0]), cy: sy(best[1]), r: 8 }))]);
    grip.put(sx(o[0]), sy(o[1]), `Best weights without a penalty: ${num(o[0], 1)} and ${num(o[1], 1)}. Arrow keys move them.`);
  } });
  grip.wire(map.box);
  const reads = readouts({ w1: ['Weight 1'], w2: ['Weight 2'], e: ['Extra error accepted'], z: ['Weights at exactly zero'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    map.redraw();
    const b = solveTwo(o, lam, kind), zero = b.filter((v) => Math.abs(v) < 1e-9).length;
    reads.set({ w1: num(b[0]), w2: num(b[1]), e: num(error(b, o)), z: String(zero) });
    say.textContent = kind === 'ridge' ? 'Ridge: the budget is a circle. The error rings touch it anywhere, so both weights shrink and neither becomes exactly zero.' : zero === 1 ? 'Lasso: the budget is a diamond, and the rings touched it at a corner. One weight is exactly zero, so that feature has been dropped.' : zero === 2 ? 'The penalty is so strong that both weights are zero. The model now predicts the average for everyone.' : 'Lasso: both weights are still in use. Raise λ and watch the orange point slide into a corner.';
  }
  const kinds = segmented({ show: true, label: 'Penalty', value: kind, options: [['ridge', 'Ridge (squares)'], ['lasso', 'Lasso (absolute values)']], onchange: (v) => { kind = v; draw(); } });
  const dial = slider({ label: 'Strength λ', min: 0.01, max: 20, log: true, value: lam, format: (v) => num(v), oninput: (v) => { lam = v; draw(); } });
  draw();
  return { el: layout([map.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● Best without a penalty (drag it)'), h('span', { class: 'k1' }, '◆ Best with the penalty'), h('span', {}, '··· Its path as λ grows'))], reads.el, say, dial.el, kinds.el), destroy: sc.destroy };
}
