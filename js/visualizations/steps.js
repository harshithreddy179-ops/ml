// Why long tasks fail: twenty attempts at a task in many steps, with and without checks.
import { h, s, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { attempt, chain, effort } from '../algorithms/chains.js';
import { rng } from '../algorithms/random.js';
import { scope, slider, layout, button, readouts, board, linear, num } from './kit.js';

const RUNS = 20, MANY = 5000;

export default function stepsLab() {
  const sc = scope(); let right = 0.95, count = 20, caught = 0, seed = 1, runs = [], shown = Infinity, share = 0;
  const tracks = board(sc, { label: 'Twenty attempts, one in each line. A line that reaches the right side is a finished task.', height: 360, role: 'img', draw(g, w, hgt) {
    const x = linear(0, count, 8, w - 30), y = (i) => 12 + i * ((hgt - 20) / RUNS), size = Math.min(5, (x(1) - x(0)) * 0.34);
    runs.forEach((run, i) => { const seen = run.track.slice(0, shown); g.append(s('line', { class: 'track-line', x1: x(0), x2: x(count), y1: y(i), y2: y(i) }), ...seen.map((q, k) => s('circle', { class: q.ok ? (q.again ? 'fixed' : 'fine-step') : 'broken', cx: x(k + 0.5), cy: y(i), r: q.ok ? size : size + 1.5 })), run.done && seen.length === count && s('path', { class: 'done-mark', d: `M${w - 22} ${y(i)}l4 5l8 -10` })); });
  } });
  const curve = board(sc, { label: 'Share of finished tasks for every length of the task', height: 190, role: 'img', draw(g, w, hgt) {
    const x = linear(1, 60, 34, w - 10), y = linear(0, 1, hgt - 26, 12), path = (c) => `M${Array.from({ length: 60 }, (_, i) => `${x(i + 1)} ${y(chain(right, i + 1, c))}`).join('L')}`;
    g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, 0.5, 1].map((v) => [s('line', { x1: 34, x2: w - 10, y1: y(v), y2: y(v) }), s('text', { x: 28, y: y(v) + 4, 'text-anchor': 'end' }, `${100 * v}%`)]), [1, 20, 40, 60].map((v) => s('text', { x: x(v), y: hgt - 8, 'text-anchor': 'middle' }, String(v))), s('text', { class: 'axis-name', x: w - 10, y: hgt - 32, 'text-anchor': 'end' }, 'steps')),
      s('path', { class: 'size-line', d: path(0) }), s('path', { class: 'size-line on', d: path(caught) }), s('circle', { class: 'curve-dot', cx: x(count), cy: y(chain(right, count, caught)), r: 6 }));
  } });
  const reads = readouts({ done: ['Tasks finished', 'lead'], each: ['One step right'], cost: ['Work for each step'] }), say = h('p', { class: 'status', role: 'status' });
  function change(fresh) {
    if (fresh) seed += 1; const r = rng(seed * 97 + 3); runs = Array.from({ length: RUNS }, () => attempt(right, count, caught, r)); share = 0; for (let i = 0; i < MANY; i += 1) share += attempt(right, count, caught, r).done; share /= MANY;
    const p = chain(right, count, caught), plain = chain(right, count); tracks.redraw(); curve.redraw();
    reads.set({ done: `${Math.round(100 * p)}%`, each: `${num(100 * right, right > 0.985 ? 1 : 0)}%`, cost: `${num(effort(right, caught), 2)}×` });
    say.textContent = `${num(100 * right, right > 0.985 ? 1 : 0)}% for one step sounds good. For ${count} steps in a row it leaves ${Math.round(100 * plain)}%${caught ? `. The checks lift this to ${Math.round(100 * p)}%.` : '.'} In ${MANY.toLocaleString('en-US')} attempts, ${Math.round(100 * share)}% were finished.`;
    if (count >= 30 && right <= 0.95 && p >= 0.8 && labMilestone('steps:checked')) toast('A long task that ends well', 'Not a better model, but checks that notice the mistakes.');
    if (right >= 0.9 && p < 0.1 && labMilestone('steps:chain')) toast('Nine times out of ten', 'And still the whole task fails nine times out of ten.');
  }
  let tick = 0; const loop = sc.loop(tracks.box, () => { tick += 1; if (tick % 4) return true; shown += 1; tracks.redraw(); if (shown >= count) { shown = Infinity; return false; } return true; });
  const go = () => { change(true); if (!reducedMotion()) { shown = 0; tick = 0; loop.start(); } };
  change();
  const set = (fn) => (v) => { fn(v); loop.stop(); shown = Infinity; change(); };
  return { el: layout(h('div', { class: 'stack' }, tracks.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● right at once'), h('span', { class: 'k2' }, '● wrong, noticed, done again'), h('span', { class: 'k1' }, '● wrong, not noticed')), h('p', { class: 'pixel-name' }, 'Finished tasks for every length, with checks (blue) and without'), curve.box),
    h('div', { class: 'btn-row' }, button('Twenty new attempts', go, 'primary')), say, reads.el, slider({ label: 'Chance that one step is right', min: 0.7, max: 0.999, step: 0.001, value: right, format: (v) => `${num(100 * v, 1)}%`, oninput: set((v) => { right = v; }) }).el, slider({ label: 'Steps in the task', min: 1, max: 60, step: 1, value: count, format: String, oninput: set((v) => { count = v; }) }).el, slider({ label: 'Mistakes that a check notices', min: 0, max: 1, step: 0.05, value: caught, format: (v) => `${Math.round(100 * v)}%`, oninput: set((v) => { caught = v; }) }).el), destroy: sc.destroy };
}
