// Eight cities as numbers. What a simple model can say about them depends entirely on how the names were written down.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { leastSquares, linearly } from '../algorithms/columns.js';
import { mean } from '../algorithms/series.js';
import { scope, slider, segmented, readouts, board, layout, linear, axes, ticks, num, button } from './kit.js';

/** Invented cities: [name, number of rows, true price level]. */
const CITIES = [['Asker', 60, 48], ['Belmar', 40, 96], ['Corda', 24, 61], ['Dunvale', 14, 112], ['Elsby', 6, 70], ['Farrow', 3, 88], ['Gorsk', 2, 54], ['Hallin', 1, 80]];
const SPREAD = 16;
export function rows(seed, size) {
  const r = rng(seed);
  return CITIES.flatMap(([, n, level], c) => Array.from({ length: size || n }, () => [c, level + SPREAD * gaussian(r)]));
}
/** Returns one predicted price per city, and what the encoded columns look like. */
export function encode(way, data, m) {
  const y = data.map((q) => q[1]), all = mean(y), own = CITIES.map((_, c) => data.filter((q) => q[0] === c).map((q) => q[1]));
  if (way === 'number') { const w = leastSquares(data.map((q) => [q[0] + 1]), y); return { guess: CITIES.map((_, c) => linearly(w, [[c + 1]])[0]), cells: (c) => [String(c + 1)], names: ['city'] }; }
  if (way === 'columns') return { guess: own.map(mean), cells: (c) => CITIES.map((_, j) => (j === c ? '1' : '0')), names: CITIES.map((q) => q[0]) };
  const guess = own.map((q) => (q.length * mean(q) + m * all) / (q.length + m)); return { guess, cells: (c) => [num(guess[c], 1)], names: ['city level'] };
}
export default function encodeLab({ way: first = 'number' } = {}) {
  const sc = scope(); let way = first, m = 0, seed = 2, data, fresh, out; const tried = new Set();
  const graph = board(sc, { label: 'Prices in eight cities and the price the model gives to each', height: 340, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 40, r: 10, t: 28, b: 46 }, sx = linear(-0.5, 7.5, pad.l, w - pad.r), sy = linear(20, 150, hgt - pad.b, pad.t), wide = (sx(1) - sx(0)) * 0.36, r = rng(5);
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [], yTicks: ticks(20, 150, 5), yLabel: 'Price (invented)' }), data.map(([c, v]) => s('circle', { class: 'mark g0 soft', cx: sx(c) + (r() - 0.5) * wide * 1.3, cy: sy(Math.max(20, Math.min(150, v))), r: 3.2 })),
      way === 'number' && s('path', { class: 'part', d: `M${sx(0)} ${sy(out.guess[0])}L${sx(7)} ${sy(out.guess[7])}` }), CITIES.map(([name, n, level], c) => [s('path', { class: 'mean-bar', d: `M${sx(c) - wide} ${sy(level)}h${2 * wide}`, 'stroke-opacity': 0.35 }), s('path', { class: 'line-b', d: `M${sx(c) - wide} ${sy(out.guess[c])}h${2 * wide}`, 'stroke-width': 4 }), s('text', { class: 'map-name', x: sx(c), y: hgt - pad.b + 17, 'text-anchor': 'middle' }, w < 420 ? name.slice(0, 3) : name), s('text', { class: 'map-name', x: sx(c), y: hgt - pad.b + 34, 'text-anchor': 'middle' }, w < 420 ? n : `${n} ${n === 1 ? 'row' : 'rows'}`)])]);
  } });
  const table = h('div', { class: 'stars-scroll', tabindex: 0, role: 'region', 'aria-label': 'What the model receives' }), reads = readouts({ miss: ['Miss on new rows', 'lead'], n: ['Columns'], rare: ['Miss in the four small cities'] }), say = h('p', { class: 'status', role: 'status' });
  const smooth = slider({ label: 'Smoothing: borrowed rows', min: 0, max: 30, step: 1, value: m, format: String, oninput: (v) => { m = v; draw(true); } });
  function draw(byHand) {
    out = encode(way, data, m); graph.redraw(); smooth.el.hidden = way !== 'target'; tried.add(way);
    const miss = (list) => Math.sqrt(mean(list.map(([c]) => (out.guess[c] - CITIES[c][2]) ** 2))), small = [4, 5, 6, 7].map((c) => [c]);
    swap(table, h('table', { class: 'star-table' }, h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Name'), out.names.map((n) => h('th', { scope: 'col' }, n)))), h('tbody', {}, CITIES.slice(0, 4).map(([name], c) => h('tr', {}, h('th', { scope: 'row' }, name), out.cells(c).map((v) => h('td', { class: v === '0' ? 'blank' : 'known' }, v)))))));
    reads.set({ miss: num(miss(fresh), 1), n: String(out.names.length), rare: num(miss(small), 1) });
    say.textContent = way === 'number' ? 'The model must believe that Hallin (8) is eight times Asker (1), and that prices change evenly along the alphabet. They do not.' : way === 'columns' ? 'One switch per city, so each city gets its own level. Honest, but eight columns, and cities with one row are pure luck.' : m === 0 ? 'One column: the average price of each city. As good as the switches, and just as gullible about tiny cities.' : m < 20 ? `Every city now borrows ${m} average ${m === 1 ? 'row' : 'rows'}. Large cities hardly notice. Tiny ones are pulled towards the overall average.` : 'So much borrowing that even large cities lose their own voice.';
    if (byHand && way === 'target' && m >= 1 && tried.size === 3 && miss(small) < 0.9 * Math.sqrt(mean(small.map(([c]) => (encode('columns', data, 0).guess[c] - CITIES[c][2]) ** 2))) && labMilestone('encode:borrow')) toast('Borrowed strength', 'Small groups became more reliable by leaning on the whole.');
  }
  function fresher() { data = rows(seed, 0); fresh = rows(seed + 60, 50); draw(false); }
  const pick = segmented({ show: true, label: 'How are the names written down?', value: way, options: [['number', 'Numbered'], ['columns', 'One column each'], ['target', 'Average of the answer']], onchange: (v) => { way = v; draw(true); } });
  fresher();
  return { el: layout([graph.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● One row'), h('span', { class: 'k1' }, '▬ What the model says'), h('span', {}, '▬ True level')), h('p', { class: 'lab-name' }, 'What the model receives (first four cities)'), table], reads.el, say, pick.el, smooth.el, h('div', { class: 'btn-row' }, button('New rows', () => { seed += 1; fresher(); }))), destroy: sc.destroy };
}
