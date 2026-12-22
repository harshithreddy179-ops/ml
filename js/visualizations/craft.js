// A linear model that is handed extra columns. The line stays straight in the bigger table and looks curved in this one.
import { h, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { logistic, linearly } from '../algorithms/columns.js';
import { sigmoid } from '../algorithms/logistic-regression.js';
import { scope, segmented, checkbox, readouts, layout, button, num } from './kit.js';
import { plane, glyph } from './plane.js';

const COLUMNS = [['x₁', (x) => x, true], ['x₂', (x, y) => y, true], ['x₁²', (x) => x * x], ['x₂²', (x, y) => y * y], ['x₁·x₂', (x, y) => x * y]];
export const SHAPES = {
  ring: ['A ring', (x, y) => (Math.hypot(x, y) < 1.75 ? 0 : 1), (r, u, v) => { const inner = r() < 0.5, a = 2 * Math.PI * r(), d = inner ? 1.35 * Math.sqrt(r()) : 2 + 0.85 * r(); return [d * Math.cos(a), d * Math.sin(a), inner ? 0 : 1, u, v]; }],
  corners: ['Four corners', null, (r) => { const sx = r() < 0.5 ? -1 : 1, sy = r() < 0.5 ? -1 : 1; return [sx * (0.35 + 2.3 * r()), sy * (0.35 + 2.3 * r()), sx === sy ? 0 : 1]; }],
  bowl: ['A bowl', null, (r) => { const x = -2.7 + 5.4 * r(), edge = 0.62 * x * x - 1.9, y = -2.8 + 5.6 * r(); return [x, Math.abs(y - edge) < 0.25 ? edge + 0.3 * Math.sign(y - edge || 1) : y, y > edge ? 1 : 0]; }],
  slope: ['A plain slope', null, (r) => { const x = -2.7 + 5.4 * r(), y = -2.7 + 5.4 * r(), d = 0.7 * x + y - 0.2; return [x, y + 0.25 * Math.sign(d), d > 0 ? 1 : 0]; }],
};
/** Points between −3 and 3 as [x, y, group], with a little noise. */
export function cloud(kind, n, seed) {
  const r = rng(seed), out = [];
  while (out.length < n) { const [x, y, g] = SHAPES[kind][2](r), p = [x + 0.13 * gaussian(r), y + 0.13 * gaussian(r), r() < 0.03 ? 1 - g : g]; if (Math.abs(p[0]) < 3 && Math.abs(p[1]) < 3) out.push(p); }
  return out;
}
export function fit(points, chosen) {
  const row = (x, y) => chosen.map((j) => COLUMNS[j][1](x, y)), w = logistic(points.map(([x, y]) => row(x, y)), points.map((p) => p[2]), 0.3);
  const model = (x, y) => sigmoid(linearly(w, [row(x, y)])[0]);
  return Object.assign(model, { w, right: (list) => list.filter(([x, y, g]) => (model(x, y) > 0.5 ? 1 : 0) === g).length / list.length });
}
export default function craft({ shape = 'ring' } = {}) {
  const sc = scope(); let kind = shape, seed = 3, on = new Set([0, 1]), points, fresh, model;
  const view = plane(sc, { label: 'Two groups of points and what the model says about every place', height: 400, range: [-3, 3, -3, 3], names: ['x₁', 'x₂'], ground: () => (x, y) => { const p = model(x, y); return [p > 0.5 ? 1 : 0, Math.min(1, 0.15 + 1.7 * Math.abs(p - 0.5))]; }, draw: (sx, sy) => points.map(([x, y, g]) => glyph(g, sx(x), sy(y), 4)) });
  const reads = readouts({ fresh: ['Right on 400 new points', 'lead'], own: ['Right on these points'], n: ['Columns in the table'] }), say = h('p', { class: 'status', role: 'status' }), rule = h('p', { class: 'formula-line num' });
  const boxes = COLUMNS.map(([name], j) => checkbox(name, on.has(j), (v) => { if (v) on.add(j); else on.delete(j); run(true); }));
  function run(byHand) {
    const chosen = [...on].sort(); if (!chosen.length) { on.add(0); boxes[0].input.checked = true; run(byHand); return; }
    model = fit(points, chosen); view.redraw(); const own = model.right(points), out = model.right(fresh), extra = chosen.filter((j) => j > 1);
    reads.set({ fresh: `${Math.round(100 * out)}%`, own: `${Math.round(100 * own)}%`, n: String(chosen.length) });
    rule.textContent = `score = ${num(model.w[0], 1)}${chosen.map((j, i) => ` ${model.w[i + 1] < 0 ? '−' : '+'} ${num(Math.abs(model.w[i + 1]), 1)}·${COLUMNS[j][0]}`).join('')}`;
    say.textContent = out > 0.9 ? (extra.length ? `The formula is still a plain weighted sum. Only the ${extra.length === 1 ? 'column is' : 'columns are'} new.` : 'A straight line is enough here. More columns would only add work, and a chance to overfit.')
      : !extra.length ? 'With the raw columns the border can only be a straight line. No amount of training will bend it.' : kind === 'corners' ? 'The group depends on both signs together. Which column is positive in two opposite corners and negative in the others?' : kind === 'ring' ? 'What matters is the distance from the centre, and that is made of both squares.' : 'Closer. Look at the shape of the true border and ask which column would straighten it.';
    if (byHand && out > 0.93 && extra.length === { ring: 2, corners: 1, bowl: 1, slope: 0 }[kind] && kind !== 'slope' && labMilestone('craft:bent')) toast('A better column', 'You gave a straight-line model exactly the columns that it needed.');
  }
  function fresher() { points = cloud(kind, 180, seed); fresh = cloud(kind, 400, seed + 500); run(false); }
  const pick = segmented({ show: true, label: 'True shape', value: kind, options: Object.entries(SHAPES).map(([id, q]) => [id, q[0]]), onchange: (id) => { kind = id; fresher(); } });
  fresher();
  return { el: layout([view.box, rule], reads.el, say, h('p', { class: 'lab-name' }, 'Columns the model may use'), h('div', { class: 'check-row' }, boxes.map((b) => b.el)), pick.el, h('div', { class: 'btn-row' }, button('New points', () => { seed += 1; fresher(); }))), destroy: sc.destroy };
}
