// A hundred surveys of the same population. How many of their intervals contain the truth?
import { h, s, add } from '../dom.js';
import { rng, gaussian } from '../algorithms/random.js';
import { interval, SIZES } from '../algorithms/statistics.js';
import { scope, readouts, segmented, checkbox, button, board, layout, linear, num } from './kit.js';

const TRUTH = 50, SPREAD = 10;
export default function intervals() {
  const sc = scope(), random = rng(12);
  let n = 10, naive = false, rows = [], tally = [0, 0];
  const chart = board(sc, { label: 'One hundred confidence intervals', height: 440, role: 'img', draw(layer, w, hgt) {
    const reach = Math.min(45, Math.max(6, (4.4 * SPREAD) / Math.sqrt(n))), sx = linear(TRUTH - reach, TRUTH + reach, 12, w - 12), gap = (hgt - 58) / 100;
    const hold = (v) => Math.max(8, Math.min(w - 8, sx(v)));
    add(layer, [s('line', { class: 'ink-line', x1: sx(TRUTH), x2: sx(TRUTH), y1: 24, y2: hgt - 30 }), s('text', { class: 'curve-label', x: sx(TRUTH), y: 16, 'text-anchor': 'middle' }, `True average: ${TRUTH}`),
      rows.map((r, i) => { const hit = r.low <= TRUTH && r.high >= TRUTH, y = 30 + i * gap; return [s('line', { class: hit ? 'ci' : 'ci miss', x1: hold(r.low), x2: hold(r.high), y1: y, y2: y }), s('circle', { class: hit ? 'ci-dot' : 'ci-dot miss', cx: hold(r.mean), cy: y, r: hit ? 1.6 : 3 })]; }),
      s('g', { class: 'axes' }, [-1, -0.5, 0, 0.5, 1].map((k) => s('text', { x: sx(TRUTH + k * reach * 0.9), y: hgt - 8, 'text-anchor': 'middle' }, num(TRUTH + k * reach * 0.9, 0))))]);
  } });
  const reads = readouts({ now: ['Contain the truth, of these 100', 'lead'], all: ['Over every survey so far'], width: ['Typical width'] });
  const say = h('p', { class: 'status', role: 'status' });
  function survey() { rows = Array.from({ length: 100 }, () => interval(Array.from({ length: n }, () => TRUTH + SPREAD * gaussian(random)), naive)); tally[0] += hits(); tally[1] += 100; draw(); }
  const hits = () => rows.filter((r) => r.low <= TRUTH && r.high >= TRUTH).length;
  function draw() {
    chart.redraw();
    const mid = rows.map((r) => r.high - r.low).sort((a, b) => a - b)[50], share = (100 * tally[0]) / tally[1];
    reads.set({ now: String(hits()), all: `${num(share, 1)}% of ${tally[1].toLocaleString('en-US')}`, width: num(mid, 1) });
    say.textContent = naive && n <= 5 ? `With only ${n} measurements, multiplying by 1.96 is too optimistic: far fewer than 95% succeed. Student’s t widens the interval to pay for not knowing the true spread.` : 'Orange intervals missed. The 95% describes the method: about 95 in 100 surveys catch the truth. Any one interval either did or did not, and in real life you cannot see which.';
  }
  const again = () => { tally = [0, 0]; survey(); };
  const sizes = segmented({ label: 'People in each survey', value: String(n), options: SIZES.filter((k) => ![20, 50].includes(k)).map((k) => [String(k), String(k)]), onchange: (k) => { n = Number(k); again(); } });
  const box = checkbox('Always use 1.96, even for tiny samples', false, (v) => { naive = v; again(); });
  survey();
  return { el: layout(chart.box, reads.el, say, h('div', { class: 'btn-row' }, button('Run 100 more surveys', survey, 'primary')), h('p', { class: 'lab-name' }, 'People in each survey'), sizes.el, box.el), destroy: sc.destroy };
}
