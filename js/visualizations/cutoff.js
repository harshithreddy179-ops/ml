// One threshold, four kinds of outcome, and the whole curve of trade-offs behind it.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { confusion, precision, recall, falseAlarms, accuracyOf, f1, curve, auc } from '../algorithms/metrics.js';
import { scope, slider, segmented, readouts, board, handle, layout, linear, axes, num } from './kit.js';

const pc = (v) => (Number.isFinite(v) ? `${Math.round(100 * v)}%` : 'none');
/** Scores between 0 and 1 for `n` cases, of which `rare` percent are positive. */
export function cases(seed, n, rare, apart) {
  const r = rng(seed), pos = Math.max(1, Math.round((n * rare) / 100));
  return Array.from({ length: n }, (_, i) => { const y = i < pos ? 1 : 0, z = (y ? apart / 2 : -apart / 2) + gaussian(r); return { y, s: 1 / (1 + Math.exp(-1.3 * z)) }; });
}
export default function cutoff({ view = 'roc', rare = 30, costs = false } = {}) {
  const sc = scope(); let cut = 0.5, share = rare, apart = 1.9, kind = view, missCost = 5, items = [], shape = [], sx = linear(0, 1, 0, 1);
  const set = (v) => { cut = Math.min(0.995, Math.max(0.005, v)); draw(); };
  const grip = handle(sc, { label: 'Threshold', move: (x) => set(sx.invert(x)), nudge: (dx, dy) => set(cut + (dx + dy) * 0.01) });
  const field = board(sc, { label: 'Scores of negative and positive cases, divided by a threshold', height: 290, over: [grip.node], draw(layer, w, hgt) {
    const pad = { l: 12, r: 12, t: 30, b: 38 }, bins = 30, mid = pad.t + (hgt - pad.t - pad.b) / 2; sx = linear(0, 1, pad.l, w - pad.r);
    const count = [0, 1].map((y) => { const c = Array(bins).fill(0); items.forEach((i) => { if (i.y === y) c[Math.min(bins - 1, Math.floor(i.s * bins))] += 1; }); return c; }), top = count.map((c) => Math.max(1, ...c)), room = (hgt - pad.t - pad.b) / 2 - 6;
    add(layer, [s('rect', { class: 'side-raw', x: sx(0), y: pad.t, width: sx(cut) - sx(0), height: hgt - pad.t - pad.b }), s('rect', { class: 'side-ripe', x: sx(cut), y: pad.t, width: sx(1) - sx(cut), height: hgt - pad.t - pad.b }),
      axes({ x: sx, y: linear(0, 1, hgt - pad.b, pad.t), w, hgt, pad, xTicks: [0, 0.25, 0.5, 0.75, 1], yTicks: [], xLabel: 'Score from the model' }),
      count.map((c, y) => c.map((n, i) => { if (!n) return null; const tall = Math.max(2, (n / top[y]) * room), mine = (i + 0.5) / bins >= cut; return s('rect', { class: `bar g${y}`, 'fill-opacity': mine === Boolean(y) ? 0.9 : 0.4, x: sx(i / bins) + 1, width: sx(1 / bins) - sx(0) - 2, y: y ? mid - tall : mid + 1, height: tall }); })),
      s('line', { class: 'ink-line', x1: sx(0), x2: sx(1), y1: mid, y2: mid }), s('text', { class: 'end-label b', x: pad.l + 6, y: pad.t + 16 }, 'Really positive'), s('text', { class: 'end-label a', x: pad.l + 6, y: hgt - pad.b - 8 }, 'Really negative'),
      s('line', { class: 'cutline', x1: sx(cut), x2: sx(cut), y1: pad.t - 8, y2: hgt - pad.b }), s('text', { class: 'tree-word', x: sx(cut) + (cut > 0.6 ? -14 : 14), y: pad.t - 10, 'text-anchor': cut > 0.6 ? 'end' : 'start' }, cut > 0.6 ? 'say “yes” →' : 'say “yes” →')]);
    grip.put(sx(cut), pad.t - 6, `Threshold ${num(cut)}. Arrow keys move it.`);
  } });
  grip.wire(field.box);
  const graph = board(sc, { label: 'All thresholds at once', height: 290, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 44, r: 14, t: 26, b: 38 }, side = Math.min(w - pad.l - pad.r, 330), x = linear(0, 1, pad.l, pad.l + side), y = linear(0, 1, hgt - pad.b, pad.t), c = confusion(items, cut), box = { ...pad, r: w - pad.l - side };
    const roc = kind === 'roc', pts = shape.filter((p) => roc || Number.isFinite(p[2])).map((p) => (roc ? [p[0], p[1]] : [p[1], p[2]])), at = roc ? [falseAlarms(c), recall(c)] : [recall(c), precision(c)];
    let d = ''; pts.forEach((p, i) => { d += i ? (roc ? `L${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}` : `L${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`) : `M${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`; });
    const base = items.filter((i) => i.y).length / items.length, t = [0, 0.25, 0.5, 0.75, 1];
    add(layer, [axes({ x, y, w, hgt, pad: box, xTicks: t, yTicks: t, fx: pc, fy: pc, xLabel: roc ? 'False alarm rate' : 'Recall', yLabel: roc ? 'Recall' : 'Precision' }), roc && s('path', { class: 'ground', d: `${d}L${x(1)} ${y(0)}L${x(0)} ${y(0)}Z` }),
      s('path', { class: 'part', d: roc ? `M${x(0)} ${y(0)}L${x(1)} ${y(1)}` : `M${x(0)} ${y(base)}H${x(1)}` }), s('path', { class: 'line-a', d }), Number.isFinite(at[1]) && s('circle', { class: 'mark g5', cx: x(at[0]), cy: y(at[1]), r: 7 })]);
  } });
  const box = h('div', { class: 'confusion' }), say = h('p', { class: 'status', role: 'status' });
  const reads = readouts({ p: ['Precision'], r: ['Recall'], f: ['F1 score'], a: ['Accuracy'], auc: ['Area under ROC'], c: [costs ? 'Total cost' : 'False alarm rate'] });
  function draw() {
    const c = confusion(items, cut), cell = (v, text, good) => h('div', { class: `n ${good ? 'good' : 'bad'}` }, h('b', { class: 'num' }, String(v)), text);
    field.redraw(); graph.redraw();
    box.replaceChildren(h('span'), h('span', { class: 'h' }, 'Model says yes'), h('span', { class: 'h' }, 'Model says no'), h('span', { class: 'h' }, 'Really yes'), cell(c.tp, 'found', true), cell(c.fn, 'missed', false), h('span', { class: 'h' }, 'Really no'), cell(c.fp, 'false alarms', false), cell(c.tn, 'left alone', true));
    const cost = (k) => missCost * k.fn + k.fp;
    reads.set({ p: pc(precision(c)), r: pc(recall(c)), f: num(f1(c)), a: pc(accuracyOf(c)), auc: num(auc(items)), c: costs ? String(cost(c)) : pc(falseAlarms(c)) });
    const lazy = 1 - items.filter((i) => i.y).length / items.length;
    if (costs) { const best = shape.reduce((b, p) => { const v = cost(confusion(items, p[3])); return v < b[0] ? [v, p[3]] : b; }, [Infinity, 0]); say.textContent = cost(c) <= best[0] * 1.03 ? `This threshold is as cheap as it gets: ${cost(c)}. ${missCost > 1 ? 'Misses are expensive, so it says yes even when it is unsure.' : ''}` : `Cost now: ${cost(c)}. The cheapest threshold is ${num(Math.min(1, best[1]))}, with ${best[0]}. Can you find it?`; if (cost(c) <= best[0] * 1.03 && moved && labMilestone('cutoff:cheap')) toast('Cheapest threshold', 'You set it by cost, not by habit.'); }
    else say.textContent = accuracyOf(c) < lazy ? `A program that always says “no” would be right ${pc(lazy)} of the time. That beats this accuracy, and finds nobody.` : cut < 0.2 ? 'It says yes to almost anything. Few cases are missed, and many alarms are false.' : cut > 0.8 ? 'It speaks only when it is sure. Its yes can be trusted, but it misses many.' : 'Move the threshold. Precision and recall pull in opposite directions; the curve on the right does not move, because it already contains every threshold.';
  }
  let moved = false; sc.on(grip.node, 'pointerdown', () => { moved = true; }); sc.on(grip.node, 'keydown', () => { moved = true; });
  const make = () => { items = cases(8, 400, share, apart); shape = curve(items); draw(); };
  const views = segmented({ show: true, label: 'Curve', value: kind, options: [['roc', 'ROC'], ['pr', 'Precision and recall']], onchange: (v) => { kind = v; draw(); } });
  const far = slider({ label: 'How well the model separates them', min: 0, max: 4, step: 0.1, value: apart, format: (v) => (v < 0.3 ? 'not at all' : num(v, 1)), oninput: (v) => { apart = v; make(); } });
  const few = slider({ label: 'Share of positive cases', min: 1, max: 50, step: 1, value: share, format: (v) => `${v}%`, oninput: (v) => { share = v; make(); } });
  const price = costs ? slider({ label: 'One miss costs as much as this many false alarms', min: 1, max: 50, step: 1, value: missCost, format: (v) => String(v), oninput: (v) => { missCost = v; draw(); } }).el : null;
  make();
  return { el: layout([field.box, h('div', { class: 'pair' }, h('div', {}, box), graph.box)], reads.el, say, price, far.el, few.el, views.el), destroy: sc.destroy };
}
