// Two models answered the same 500 questions. Is one of them really better?
import { h, s, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { table, coin, redraw } from '../algorithms/duels.js';
import { scope, slider, layout, readouts, board, linear, num } from './kit.js';

export default async function paired() {
  const right = (await fetch('assets/data/luck.json').then((r) => r.json())).right, names = Object.keys(right), bits = Object.fromEntries(names.map((n) => [n, [...right[n]].map(Number)])), sc = scope(); let a = names[1], b = names[0], n = 500, gaps = [], t;
  const grid = board(sc, { label: 'Every question as one square', height: 230, role: 'img', draw(g, w, hgt) {
    const cols = Math.ceil(Math.sqrt((n * w) / hgt)), size = Math.min(w / cols, hgt / Math.ceil(n / cols)); g.append(...Array.from({ length: n }, (_, i) => { const p = bits[a][i], q = bits[b][i]; return s('rect', { class: p && q ? 'duel-both' : p ? 'px-a' : q ? 'px-b' : 'duel-none', x: (i % cols) * size, y: Math.floor(i / cols) * size, width: size - 1.5, height: size - 1.5 }); })); } });
  const spread = board(sc, { label: 'Differences after drawing the questions again 2,000 times', height: 150, role: 'img', draw(g, w, hgt) {
    const lo = Math.min(-1, gaps[0]), hi = Math.max(1, gaps[gaps.length - 1]), bins = Array(37).fill(0), x = linear(lo, hi, 10, w - 10); gaps.forEach((v) => { bins[Math.min(36, Math.floor((37 * (v - lo)) / (hi - lo)))] += 1; }); const y = linear(0, Math.max(...bins), hgt - 26, 8), wide = (w - 20) / 37;
    g.append(...bins.map((c, i) => s('rect', { class: lo + ((i + 0.5) * (hi - lo)) / 37 > 0 ? 'px-b' : 'px-a', x: 10 + i * wide, y: y(c), width: wide - 1.5, height: hgt - 26 - y(c) })), s('line', { class: 'now', x1: x(0), x2: x(0), y1: 4, y2: hgt - 22 }), s('text', { x: x(0), y: hgt - 6, 'text-anchor': 'middle', 'font-size': 13 }, 'equal'), ...(hi > 2 ? [s('text', { x: w - 10, y: hgt - 6, 'text-anchor': 'end', 'font-size': 13 }, `+${num(hi, 1)} points`)] : []), ...(lo < -2 ? [s('text', { x: 10, y: hgt - 6, 'font-size': 13 }, `${num(lo, 1)} points`)] : [])); } });
  const reads = readouts({ gap: ['B minus A, in points', 'lead'], range: ['Plausible (95%)'], p: ['p-value of the coin test'] }), say = h('p', { class: 'status', role: 'status' }), count = h('p', { class: 'key' });
  function draw() {
    const p = bits[a].slice(0, n), q = bits[b].slice(0, n); t = table(p, q); gaps = redraw(p, q, 2000, rng(1)); const odds = coin(t.onlyA, t.onlyB), low = gaps[50], high = gaps[1949], gap = (100 * (t.onlyB - t.onlyA)) / n, sign = (v) => (v > 0 ? '+' : '') + num(v, 1); grid.redraw(); spread.redraw();
    count.replaceChildren(h('span', {}, `▫ both right: ${t.both}`), h('span', { class: 'k0' }, `■ only A: ${t.onlyA}`), h('span', { class: 'k1' }, `■ only B: ${t.onlyB}`), h('span', { class: 'k3' }, `■ both wrong: ${t.none}`)); reads.set({ gap: sign(gap), range: `${sign(low)} to ${sign(high)}`, p: odds < 0.001 ? 'below 0.001' : num(odds, 3) });
    say.textContent = a === b ? 'A model compared with itself. There is nothing to see, and that is good.' : odds < 0.01 ? 'Zero is far away from everything plausible. This difference is real, on questions of this kind.' : odds < 0.05 ? 'Unlikely to be chance, but a single look like this is wrong now and then.' : `Only ${t.onlyA + t.onlyB} questions tell the two apart. The rest says nothing about who is better, and these few could also have fallen the other way.`;
    if (a !== b && odds > 0.3 && Math.abs(gap) >= 0.6 && labMilestone('paired:tie')) toast('Not proved', 'One has more points, and still nobody knows which one is better.'); if (odds < 0.001 && n <= 100 && labMilestone('paired:clear')) toast('Clear after 100', 'A large difference does not need many questions.');
  }
  const pick = (label, value, set) => h('label', { class: 'word-field' }, h('span', {}, label), h('select', { class: 'field', onchange: (e) => { set(e.target.value); draw(); } }, names.map((m) => h('option', { value: m, selected: m === value }, m)))); draw();
  return { el: layout(h('div', { class: 'stack' }, h('div', { class: 'choose' }, pick('Model A', a, (v) => { a = v; }), pick('Model B', b, (v) => { b = v; })), grid.box, count, h('p', { class: 'pixel-name' }, 'The difference, if other questions had been drawn (2,000 times)'), spread.box), say, reads.el, slider({ label: 'Questions in the test', min: 20, max: 500, step: 10, value: n, format: String, oninput: (v) => { n = v; draw(); } }).el), destroy: sc.destroy };
}
