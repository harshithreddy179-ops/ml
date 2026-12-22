// How long does a network remember? A plain recurrent cell against an LSTM, then a turn at being the gates yourself.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { fading, byHand } from '../algorithms/attention.js';
import { scope, slider, segmented, readouts, board, layout, button, linear, axes, num } from './kit.js';

/** Puzzles for the gates: what arrives, what has to be said (null: silence), and the task in words. */
const TASKS = [
  { name: 'Remember', tape: [7, 1, 4, 2, 5], want: [null, null, null, null, 7], says: 'Say the first number at the end. Ignore everything in between.' },
  { name: 'Newest', tape: [3, 8, 2, 9, 4], want: [3, 8, 2, 9, 4], says: 'Always say the number that has just arrived.' },
  { name: 'Add up', tape: [2, 5, 1, 4, 3], want: [null, null, null, null, 15], says: 'Say the total of all numbers at the end.' },
  { name: 'Two sums', tape: [6, 3, 5, 2, 4], want: [null, 9, null, null, 11], says: 'Say the total of the first two, then forget it, and say the total of the last three.' },
];
const GATES = [['keep', 'Keep', 'forget gate'], ['write', 'Write', 'input gate'], ['read', 'Read', 'output gate']];

export default function memory({ tab = 'fade' } = {}) {
  const sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }); let weight = 0.8, keep = 0.98, task = 0, solved = new Set(), gates = blank(0);
  function blank(k) { return TASKS[k].tape.map(() => ({ keep: false, write: false, read: false })); }
  const STEPS = 40, chart = board(sc, { label: 'How much of the first input is left', height: 320, role: 'img', draw(layer, w, hgt) {
    const run = fading({ weight, keep, steps: STEPS + 1 }), top = weight > 1.0001 ? Math.min(4, Math.max(1, ...run.plain)) : 1, pad = { l: 44, r: 14, t: 26, b: 42 }, x = linear(0, STEPS, pad.l, w - pad.r), y = linear(0, top, hgt - pad.b, pad.t), line = (list, cls) => s('path', { class: cls, d: list.filter((v) => v <= top * 1.001).map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('') });
    add(layer, [axes({ x, y, w, hgt, pad, xTicks: [0, 10, 20, 30, 40], yTicks: top > 1 ? [0, 1, 2, 3, 4].filter((v) => v <= top) : [0, 0.25, 0.5, 0.75, 1], fy: (v) => `${Math.round(v * 100)}%`, xLabel: 'Steps later', yLabel: 'Influence of the first input' }), line(run.store, 'line-a'), line(run.plain, 'line-b')]);
  } });
  const reads = readouts({ plain: ['Plain cell, 20 steps later', 'lead'], store: ['LSTM store, 20 steps later', 'whole'] }), say = h('p', { class: 'status', role: 'status' });
  function fade() {
    const run = fading({ weight, keep, steps: 21 }), a = run.plain[20], b = run.store[20], share = (v) => (v > 10 ? `${Math.round(v).toLocaleString('en-US')} ×` : v < 0.0001 ? '< 0.01%' : `${num(100 * v, v < 0.1 ? 2 : 0)}%`);
    chart.redraw(); reads.set({ plain: share(a), store: share(b) });
    say.textContent = weight > 1.0001 ? 'Above 1 the influence grows at every step until the numbers explode. In practice, gradients are cut off at a maximum size (gradient clipping).' : weight > 0.985 ? 'Close to 1 the memory lasts. But a plain cell cannot hold this value: learning anything else changes it at once.' : `Multiplying by ${num(weight, 2)} again and again leaves ${share(a)} after 20 steps. The gradient shrinks in the same way on its way back, so the network cannot learn what the first word was good for.`;
  }
  const dials = [slider({ label: 'Plain cell: multiplied at every step by', min: 0.5, max: 1.1, step: 0.01, value: weight, oninput: (v) => { weight = v; fade(); } }), slider({ label: 'LSTM: the forget gate keeps', min: 0.5, max: 1, step: 0.01, value: keep, format: (v) => `${Math.round(100 * v)}%`, oninput: (v) => { keep = v; fade(); } })];

  function hand() {
    const t = TASKS[task], run = byHand(t.tape, gates), right = t.want.map((v, i) => (v === null ? run[i].out === null : run[i].out === v)), done = right.every(Boolean);
    swap(main, segmented({ label: 'Task', options: TASKS.map((q, i) => [String(i), solved.has(i) ? `${q.name} ✓` : q.name]), value: String(task), onchange: (v) => { task = Number(v); gates = blank(task); hand(); } }).el, h('p', { class: 'task-line' }, t.says),
      h('div', { class: 'gate-table', role: 'group', 'aria-label': 'Gates for every step' }, h('span', { class: 'gate-name' }, 'Arrives'), t.tape.map((v) => h('b', { class: 'num' }, v)),
        GATES.map(([k, name, real]) => [h('span', { class: 'gate-name' }, name, h('small', {}, real)), t.tape.map((v, i) => h('button', { type: 'button', class: 'gate', 'aria-pressed': String(gates[i][k]), 'aria-label': `${name}, step ${i + 1}`, 'data-gate': `${k}${i}`, onclick: () => { gates[i][k] = !gates[i][k]; hand(); main.querySelector(`[data-gate='${k}${i}']`)?.focus(); } }, gates[i][k] ? 'open' : 'shut'))]),
        h('span', { class: 'gate-name' }, 'In the store'), run.map((r) => h('b', { class: 'num store' }, r.cell)), h('span', { class: 'gate-name' }, 'It says'), run.map((r, i) => h('b', { class: `num ${right[i] ? 'ok' : 'off'}` }, r.out ?? '–')), h('span', { class: 'gate-name' }, 'It should say'), t.want.map((v) => h('span', { class: 'num' }, v ?? '–'))));
    if (done) solved.add(task);
    swap(side, h('p', { class: 'status', role: 'status' }, done ? `Solved. ${task === 0 ? 'Write once, then keep and stay silent. That is how an LSTM carries the subject of a sentence to its verb.' : task === 2 ? 'Keep and write together: the store adds up. Adding instead of multiplying is why the memory does not fade.' : 'A trained LSTM learns when to open which gate, from examples alone.'}` : `${right.filter(Boolean).length} of 5 steps are right.`), h('p', {}, 'At every step: first the store is kept or cleared, then the new number is written into it (added) or not, and at last the store is read out or not.'), h('p', {}, 'In a real LSTM the gates are not switches but numbers between 0 and 1, calculated by small neurons from the input and the previous output.'), done && task < TASKS.length - 1 && h('div', { class: 'btn-row' }, button('Next task', () => { task += 1; gates = blank(task); hand(); }, 'primary')));
    if (solved.size === TASKS.length && labMilestone('memory:gates')) toast('Gatekeeper', 'You solved all four tasks by opening and closing the gates of an LSTM.');
  }
  const open = (v) => { if (v === 'fade') { swap(main, chart.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— store of an LSTM'), h('span', { class: 'k1' }, '— plain recurrent cell'))); swap(side, reads.el, say, dials.map((d) => d.el)); fade(); } else hand(); };
  open(tab);
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'View', options: [['fade', 'Fading memory'], ['hand', 'Be the gates']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
