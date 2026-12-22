// Turn the dials of a distribution, then draw from it and watch the pile take its shape.
import { h, s, add } from '../dom.js';
import { rng } from '../algorithms/random.js';
import { DISTRIBUTIONS, mean, sd } from '../algorithms/statistics.js';
import { scope, slider, readouts, segmented, button, board, layout, linear, axes, ticks, num } from './kit.js';

export default function distributions({ kind: first = 'normal', averages = false } = {}) {
  const sc = scope(), PAD = { l: 44, r: 12, t: 26, b: 38 };
  let kind = first, d = DISTRIBUTIONS[kind], v = d.dials.map((q) => q[4]), seen = [], size = 1, random = rng(9), queue = 0;
  const chart = board(sc, { label: 'The distribution as a curve, with samples as bars', height: 380, role: 'img', draw(layer, w, hgt) {
    const m = d.mean(...v), dev = d.sd(...v), avg = size > 1;
    const [lo, hi] = avg ? [m - Math.max(3.5 * dev * 0.75, 0.2), m + Math.max(3.5 * dev * 0.75, 0.2)] : d.whole ? [-0.5, Math.min(d.range[1], Math.max(6, Math.ceil(m + 4.5 * dev))) + 0.5] : d.range;
    const f = avg ? (x) => DISTRIBUTIONS.normal.p(x, m, dev / Math.sqrt(size)) : (x) => d.p(x, ...v);
    const bins = d.whole && !avg ? Math.round(hi - lo) : 44, width = (hi - lo) / bins, count = Array(bins).fill(0);
    seen.forEach((x) => { const i = Math.floor((x - lo) / width); if (i >= 0 && i < bins) count[i] += 1; });
    const dens = count.map((c) => (seen.length ? c / seen.length / width : 0));
    let top = 0; for (let i = 0; i <= 200; i += 1) top = Math.max(top, f(d.whole && !avg ? Math.round(lo + ((hi - lo) * i) / 200) : lo + ((hi - lo) * i) / 200));
    top = Math.min(Math.max(top, seen.length > 60 ? Math.max(...dens) : 0), top * 1.6) * 1.12;
    const sx = linear(lo, hi, PAD.l, w - PAD.r), sy = linear(0, top, hgt - PAD.b, PAD.t);
    const marks = [];
    if (d.whole && !avg) for (let k = 0; k < bins; k += 1) marks.push(s('line', { class: 'stem', x1: sx(k), x2: sx(k), y1: sy(0), y2: sy(f(k)) }), s('circle', { class: 'curve-dot', cx: sx(k), cy: sy(f(k)), r: 4 }));
    else { let path = ''; for (let i = 0; i <= 400; i += 1) { const x = lo + ((hi - lo) * i) / 400; path += `${i ? 'L' : 'M'}${sx(x).toFixed(1)} ${sy(f(x)).toFixed(1)}`; } marks.push(s('path', { class: 'curve', d: path })); }
    const inside = (x) => x >= lo && x <= hi;
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad: PAD, xTicks: ticks(Math.ceil(lo), Math.floor(hi), 6), yTicks: ticks(0, top, 4), xLabel: avg ? `Average of ${size}` : 'Value', yLabel: d.whole && !avg ? 'Probability' : 'Density' }),
      dens.map((q, i) => q > 0 && s('rect', { class: 'bar g0', x: sx(lo + i * width) + 1, width: Math.max(1, sx(lo + width) - sx(lo) - 2), y: sy(Math.min(q, top)), height: sy(0) - sy(Math.min(q, top)) })), marks,
      inside(m) && s('line', { class: 'mean-line', x1: sx(m), x2: sx(m), y1: PAD.t, y2: hgt - PAD.b })]);
  } });
  const reads = readouts({ n: ['Drawn so far', 'lead'], m: ['Mean, exact'], sm: ['Mean, drawn'], d: ['Spread σ, exact'], sd: ['Spread, drawn'] });
  const say = h('p', { class: 'status', role: 'status' }), dials = h('div', { class: 'stack' });
  const take = () => { let t = 0; for (let i = 0; i < size; i += 1) t += d.draw(random, ...v); return t / size; };
  const loop = sc.loop(chart.box, () => { for (let i = 0; i < Math.max(1, Math.ceil(queue / 12)) && queue > 0; i += 1, queue -= 1) seen.push(take()); draw(); return queue > 0; });
  const pull = (n) => { if (seen.length > 20000) seen = []; queue = n; loop.start(); };
  const wipe = () => { queue = 0; seen = []; random = rng(9); draw(); };
  function draw() {
    chart.redraw();
    const dev = d.sd(...v) / Math.sqrt(size);
    reads.set({ n: seen.length.toLocaleString('en-US'), m: num(d.mean(...v)), sm: seen.length ? num(mean(seen)) : '–', d: num(dev), sd: seen.length > 1 ? num(sd(seen)) : '–' });
    say.textContent = size > 1 ? `Each value drawn is the average of ${size}. Whatever the original shape, averages pile up in a bell, and the spread shrinks by √${size} ≈ ${num(Math.sqrt(size), 1)}.` : d.about;
  }
  function build() { dials.replaceChildren(...d.dials.map(([label, min, max, step, value], i) => slider({ label, min, max, step, value, format: (x) => num(x, step < 0.1 ? 2 : step < 1 ? 1 : 0), oninput: (x) => { v[i] = x; wipe(); } }).el)); }
  const pick = segmented({ label: 'Distribution', value: kind, options: Object.entries(DISTRIBUTIONS).map(([k, q]) => [k, q.name]), onchange: (k) => { kind = k; d = DISTRIBUTIONS[k]; v = d.dials.map((q) => q[4]); build(); wipe(); } });
  const sizes = segmented({ label: 'What to draw', value: '1', options: [['1', 'Single values'], ['5', 'Averages of 5'], ['30', 'Averages of 30']], onchange: (k) => { size = Number(k); wipe(); } });
  if (averages) { size = 30; sizes.set('30'); }
  build(); draw();
  return { el: layout(chart.box, reads.el, say, h('div', { class: 'btn-row' }, button('Draw 10', () => pull(10)), button('Draw 1,000', () => pull(1000), 'primary'), button('Clear', wipe, 'quiet')), sizes.el, dials, pick.el), destroy: sc.destroy };
}
