// Try many settings, keep the one with the best score, and its score is too good. Here every setting is equally able.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { scope, slider, readouts, board, layout, linear, axes, button, checkbox } from './kit.js';

const TRUE = 0.7;
/** Measured accuracy of `tries` settings on `rows` rows. Each setting is right with its own true chance. */
export function measure(tries, rows, seed, differ = false) {
  const r = rng(seed);
  return Array.from({ length: tries }, () => { const skill = differ ? TRUE - 0.05 + 0.1 * r() : TRUE; let right = 0; for (let i = 0; i < rows; i += 1) if (r() < skill) right += 1; return { skill, score: right / rows }; });
}
const best = (list) => list.reduce((a, b) => (b.score > a.score ? b : a));
export default function winner({ tries: many = 60, rows: size = 100 } = {}) {
  const sc = scope(); let tries = many, rows = size, seed = 8, differ = false, list = [], fresh = null;
  const pc = (v, d = 1) => `${(100 * v).toFixed(d)}%`;
  const field = board(sc, { label: 'The measured score of every setting', height: 330, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 12, r: 12, t: 40, b: 42 }, sx = linear(0.5, 0.95, pad.l, w - pad.r), base = hgt - pad.b, top = best(list), bin = Math.max(1 / rows, 8.5 / (sx(0.51) - sx(0.5)) / 100), heap = new Map();
    const dots = list.map((q) => { const k = Math.round(q.score / bin), at = heap.get(k) || 0; heap.set(k, at + 1); return { q, k, at }; }), high = Math.max(...heap.values()), gap = Math.min(9, (base - pad.t - 14) / high);
    add(layer, [axes({ x: sx, y: linear(0, 1, base, pad.t), w, hgt, pad, xTicks: [0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [], fx: (v) => pc(v, 0), xLabel: 'Share correct in validation' }), s('line', { class: 'cutline', x1: sx(TRUE), x2: sx(TRUE), y1: pad.t, y2: base }), s('text', { class: 'tree-word', x: sx(TRUE), y: pad.t - 10, 'text-anchor': 'middle' }, differ ? 'average true skill: 70%' : 'true skill of all: 70%'),
      dots.map(({ q, k, at }) => s('circle', { class: `mark ${q === top ? 'g5' : 'g0 soft'}`, cx: sx(Math.min(0.95, Math.max(0.5, k * bin))), cy: base - 6 - at * gap, r: q === top ? 6.5 : Math.min(3.8, gap * 0.45 + 0.6) })),
      fresh && [s('path', { class: 'ink-line', d: `M${sx(fresh)} ${base}V${pad.t + 18}` }), s('text', { class: 'tree-word', x: sx(fresh) + (fresh > 0.78 ? -6 : 6), y: pad.t + 30, 'text-anchor': fresh > 0.78 ? 'end' : 'start' }, 'on 5,000 fresh rows')]]);
  } });
  const reads = readouts({ top: ['Score of the winner', 'lead'], skill: ['What it can really do'], gap: ['Too good by'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    const top = best(list), gap = top.score - top.skill; field.redraw(); reads.set({ top: pc(top.score), skill: fresh || !differ ? pc(top.skill) : 'test it', gap: fresh || !differ ? `${(100 * gap).toFixed(1)} points` : 'test it' });
    say.textContent = tries === 1 ? 'One setting, one score. It may be lucky or unlucky, but on average it is right.' : fresh ? `On fresh rows the winner scores ${pc(fresh)}. That is the number to report.` : gap > 0.06 ? `The best of ${tries} looks strong because it was the luckiest. Nothing about it is special.` : gap > 0.02 ? 'Still flattering, but less so. More rows leave less room for luck.' : 'With this many rows, luck hardly matters any more.';
  }
  function run() { list = measure(tries, rows, seed, differ); fresh = null; draw(); }
  const test = () => { const top = best(list), r = rng(seed + 77); let right = 0; for (let i = 0; i < 5000; i += 1) if (r() < top.skill) right += 1; fresh = right / 5000; draw(); if (tries >= 30 && best(list).score - fresh > 0.05 && labMilestone('winner:sober')) toast('A sober second look', 'The winner lost its lead on rows it had not been chosen on.'); };
  const t = slider({ label: 'Settings tried', min: 1, max: 300, step: 1, value: tries, format: String, oninput: (v) => { tries = v; run(); } });
  const n = slider({ label: 'Rows in the validation set', min: 30, max: 3000, log: true, value: rows, format: (v) => String(Math.round(v)), oninput: (v) => { rows = Math.round(v); run(); } });
  run();
  return { el: layout([field.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● One setting'), h('span', { class: 'k1' }, '● The winner'))], reads.el, say, h('div', { class: 'btn-row' }, button('Test the winner on fresh rows', test, 'primary'), button('Measure again', () => { seed += 1; run(); })), t.el, n.el, checkbox('Let the settings differ a little in true skill', false, (v) => { differ = v; run(); }).el), destroy: sc.destroy };
}
