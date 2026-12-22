// Five models, each tested on the part it never saw. And the quiet mistake that makes noise look like skill.
import { h, s, add, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { scope, segmented, readouts, button, board, layout, linear, axes, num } from './kit.js';

export const ROWS = 40, COLUMNS = 400, KEEP = 8;
/** A table of random numbers. With `signal`, the first five columns really do depend on the label. */
export function table(seed, signal) {
  const r = rng(seed), y = Array.from({ length: ROWS }, (_, i) => i % 2);
  for (let i = ROWS - 1; i > 0; i -= 1) { const j = Math.floor(r() * (i + 1)); [y[i], y[j]] = [y[j], y[i]]; }
  return { y, X: y.map((v) => Array.from({ length: COLUMNS }, (_, j) => gaussian(r) + (signal && j < 5 ? (v ? 0.75 : -0.75) : 0))) };
}
const means = (X, y, rows, j) => { const t = [0, 0], n = [0, 0]; rows.forEach((i) => { t[y[i]] += X[i][j]; n[y[i]] += 1; }); return [t[0] / n[0], t[1] / n[1]]; };
/** The columns whose averages differ most between the two classes. */
export const choose = (X, y, rows) => Array.from({ length: COLUMNS }, (_, j) => { const [a, b] = means(X, y, rows, j); return [Math.abs(a - b), j]; }).sort((a, b) => b[0] - a[0]).slice(0, KEEP).map((q) => q[1]);
/** Nearest class average on the chosen columns. */
export function score({ X, y }, folds, early) {
  const all = y.map((_, i) => i), ahead = early ? choose(X, y, all) : null;
  return Array.from({ length: folds }, (_, f) => {
    const learn = all.filter((i) => i % folds !== f), held = all.filter((i) => i % folds === f), cols = ahead || choose(X, y, learn), m = cols.map((j) => means(X, y, learn, j));
    return held.filter((i) => { let d = 0; cols.forEach((j, c) => { d += (X[i][j] - m[c][0]) ** 2 - (X[i][j] - m[c][1]) ** 2; }); return (d > 0 ? 1 : 0) === y[i]; }).length / held.length;
  });
}
const avg = (v) => v.reduce((a, b) => a + b, 0) / v.length;

export default function folds({ data = 'signal', early = false, leak = false } = {}) {
  const sc = scope(); let kind = data, soon = early, k = 5, seed = 3, scores = [], shown = 0, past = { true: [], false: [] };
  const rows = h('div', { class: 'folds-grid' }), reads = readouts({ mean: ['Average of the rounds', 'lead'], low: ['Lowest round'], high: ['Highest round'] }), say = h('p', { class: 'status', role: 'status' });
  const hist = board(sc, { label: 'Average scores from many different tables', height: 150, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 8, r: 8, t: 26, b: 36 }, x = linear(0.2, 1, pad.l + 10, w - pad.r - 14), stack = {};
    add(layer, [axes({ x, y: linear(0, 1, hgt - pad.b, pad.t), w, hgt, pad, xTicks: [0.2, 0.4, 0.6, 0.8, 1], yTicks: [], fx: (v) => `${Math.round(100 * v)}%`, yLabel: 'Each mark is one whole experiment' }),
      s('line', { class: 'now-line', x1: x(0.5), x2: x(0.5), y1: pad.t, y2: hgt - pad.b }), s('text', { class: 'tree-word', x: x(0.5) + 5, y: pad.t + 10 }, 'coin toss'),
      ['false', 'true'].flatMap((e) => past[e].map((v) => { const b = Math.round(v * 40); stack[b] = (stack[b] || 0) + 1; const at = [x(b / 40), hgt - pad.b - 5 - (stack[b] - 1) * 8]; return e === 'true' ? s('path', { class: 'mark g1', d: `M${at[0] - 3} ${at[1] - 3}l6 6m0 -6l-6 6` }) : s('circle', { class: 'mark g0', cx: at[0], cy: at[1], r: 3.6 }); }))]);
  } });
  let last = 0;
  const loop = sc.loop(rows, () => { const now = performance.now(); if (now - last < 420) return true; last = now; shown += 1; draw(); return shown < k; });
  function go() { scores = score(table(seed, kind === 'signal'), k, soon); past[String(soon)].push(avg(scores)); if (past[String(soon)].length > 60) past[String(soon)].shift(); shown = reducedMotion() ? k : 0; draw(); if (!reducedMotion()) loop.start(); }
  function draw() {
    rows.replaceChildren(...Array.from({ length: k }, (_, f) => h('div', { class: `folds-row${f < shown ? '' : ' wait'}` }, h('span', {}, `Round ${f + 1}`), h('div', { class: 'strip', role: 'img', 'aria-label': `Round ${f + 1} tests on part ${f + 1} of ${k}` }, Array.from({ length: k }, (__, i) => h('i', { class: i === f ? 'held' : '' }))), h('span', {}, f < shown ? `${Math.round(100 * scores[f])}%` : '…'))));
    const done = shown >= k, v = scores.slice(0, shown);
    reads.set({ mean: v.length ? `${Math.round(100 * avg(v))}%` : '–', low: v.length ? `${Math.round(100 * Math.min(...v))}%` : '–', high: v.length ? `${Math.round(100 * Math.max(...v))}%` : '–' });
    if (!done) say.textContent = 'Each round trains a new model on the blue parts and tests it on the orange one.';
    else if (kind === 'noise') say.textContent = soon ? 'These labels are coin tosses, so nothing can be learned. The score says otherwise, because the columns were chosen while looking at every row, including the ones used for testing.' : 'Coin-toss labels, and an honest score near 50%. The columns were chosen again inside each round, without the held-out part.';
    else say.textContent = soon ? 'There is a real pattern here, but the score is too good. The test rows helped to choose the columns.' : 'A real pattern, measured honestly. Notice how much single rounds differ: that is why one split is not enough.';
    if (done && kind === 'noise' && soon && avg(scores) > 0.75 && labMilestone('folds:leak')) toast('Skill from nothing', 'You got a high score on labels that were coin tosses.');
    hist.redraw();
  }
  const wipe = () => { past = { true: [], false: [] }; };
  const kinds = segmented({ show: true, label: 'Labels', value: kind, options: [['signal', 'A real pattern'], ['noise', 'Coin tosses']], onchange: (v) => { kind = v; wipe(); go(); } });
  const when = segmented({ show: true, label: 'Choose the 8 best of 400 columns', value: soon ? 'before' : 'inside', options: [['inside', 'Inside each round'], ['before', 'Once, before splitting']], onchange: (v) => { soon = v === 'before'; go(); } });
  const parts = segmented({ show: true, label: 'Parts', value: '5', options: [['2', '2'], ['5', '5'], ['10', '10']], onchange: (v) => { k = Number(v); wipe(); go(); } });
  const twenty = () => { for (let i = 0; i < 20; i += 1) { seed += 1; past[String(soon)].push(avg(score(table(seed, kind === 'signal'), k, soon))); } while (past[String(soon)].length > 60) past[String(soon)].shift(); go(); };
  go();
  return { el: layout([rows, h('div', { style: { marginTop: '22px' } }, hist.box), h('p', { class: 'key' }, h('span', { class: 'k0' }, '● Chosen inside each round'), h('span', { class: 'k1' }, '✕ Chosen before splitting'))], reads.el, say, h('div', { class: 'btn-row' }, button('New table', () => { seed += 1; go(); }, 'primary'), button('20 more tables', twenty)), leak ? null : parts.el, when.el, kinds.el), destroy: sc.destroy };
}
