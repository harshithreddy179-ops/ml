// One training, many machines: they calculate together, then they have to talk.
import { h, s, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { step, speedup } from '../algorithms/crew.js';
import { scope, slider, layout, readouts, board, linear, num } from './kit.js';

const ms = (v) => (v >= 1 ? `${num(v, 2)} s` : `${num(1000 * v, v < 0.01 ? 1 : 0)} ms`);
export default function crew() {
  const sc = scope(); let machines = 4, size = 200, link = 1250, compute = 0.8; const now = (n = machines) => ({ machines: n, compute, megabytes: size, link });
  const picture = board(sc, { label: 'How much faster the training becomes with more machines', height: 260, role: 'img', draw(g, w, hgt) {
    const x = linear(0, 6, 40, w - 14), y = linear(0, 6, hgt - 26, 12), at = (n) => Math.log2(n); g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [1, 4, 16, 64].map((v) => [s('line', { x1: 40, x2: w - 14, y1: y(at(v)), y2: y(at(v)) }), s('text', { x: 34, y: y(at(v)) + 4, 'text-anchor': 'end' }, `${v}×`), s('text', { x: x(at(v)), y: hgt - 7, 'text-anchor': v === 64 ? 'end' : 'middle' }, v === 64 ? '64 machines' : String(v))])), s('path', { class: 'size-line', d: `M${x(0)} ${y(0)}L${x(6)} ${y(6)}` }));
    const pts = Array.from({ length: 49 }, (_, i) => 2 ** (i / 8)).map((n) => `${x(at(n))} ${y(Math.max(-0.4, at(speedup(now(n)))))}`); g.append(s('path', { class: 'size-line on', d: `M${pts.join('L')}` }), s('circle', { class: 'curve-dot', cx: x(at(machines)), cy: y(Math.max(0, at(speedup(now())))), r: 6 })); } });
  const bars = h('ol', { class: 'device-list' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ gain: ['Faster than one machine', 'lead'], use: ['Of the time spent calculating'] });
  function draw() {
    const t = step(now()), one = step(now(1)).total, gain = one / t.total, line = (name, a, b) => h('li', {}, h('p', {}, h('b', {}, name), h('span', {}, ms(a + b))), h('div', { class: 'device-bar', role: 'img', 'aria-label': `${ms(a)} calculating, ${ms(b)} talking` }, h('i', { class: 'w', style: { width: `${(100 * a) / Math.max(one, t.total)}%` } }), h('i', { class: 'c', style: { width: `${(100 * b) / Math.max(one, t.total)}%` } }))); picture.redraw();
    swap(bars, line('One machine', one, 0), machines > 1 && line(`${machines} machines, each with 1/${machines} of the batch`, t.work, t.talk)); reads.set({ gain: `${num(gain, 1)}×`, use: `${Math.round((100 * t.work) / t.total)}%` });
    say.textContent = machines === 1 ? 'Alone, nobody has to talk.' : gain < 1 ? 'Slower than a single machine. All the time goes into talking.' : gain > 0.85 * machines ? 'Nearly perfect: the talking hardly counts.' : t.talk > t.work ? 'They talk longer than they calculate. More machines hardly help now. A faster link would, or a larger batch.' : 'Good, but every new machine brings less than the one before.';
    if (machines > 1 && gain < 1 && labMilestone('crew:slower')) toast('Too many cooks', 'More machines, and the training takes longer.'); if (machines >= 16 && gain >= 0.8 * machines && labMilestone('crew:good')) toast('A good crew', 'Sixteen machines or more, and hardly any time lost.');
  }
  draw(); const speed = (v) => (v >= 1000 ? `${num(v / 1000, 1)} GB per second` : `${Math.round(v)} MB per second`);
  return { el: layout(h('div', { class: 'stack' }, h('p', { class: 'pixel-name' }, 'One step of the training'), bars, h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ calculating'), h('span', { class: 'k1' }, '■ adding up the gradients')), h('p', { class: 'pixel-name' }, 'Speed with more machines. Grey: if nobody had to talk'), picture.box), say, reads.el, slider({ label: 'Machines', min: 1, max: 64, step: 1, value: machines, format: String, oninput: (v) => { machines = v; draw(); } }).el, slider({ label: 'Numbers to add up', min: 5, max: 20000, log: true, value: size, format: (v) => (v >= 1000 ? `${num(v / 1000, 1)} GB` : `${Math.round(v)} MB`), oninput: (v) => { size = v; draw(); } }).el, slider({ label: 'Speed of the link', min: 100, max: 100000, log: true, value: link, format: speed, oninput: (v) => { link = v; draw(); } }).el, slider({ label: 'Calculating time of the whole batch', min: 0.05, max: 10, log: true, value: compute, format: ms, oninput: (v) => { compute = v; draw(); } }).el), destroy: sc.destroy };
}
