// How far does a signal get in a deep network? Twelve layers of random weights, measured forwards and backwards before any training.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { signals } from '../algorithms/signals.js';
import { ACTIVATIONS } from '../algorithms/network.js';
import { scope, slider, segmented, checkbox, readouts, board, layout, button, linear, num } from './kit.js';

const DEPTH = 12, BINS = 25, power = (v) => (v === 0 ? '0' : v >= 0.01 && v < 1000 ? num(v, v < 1 ? 2 : 1) : `10${String(Math.round(Math.log10(v))).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d])}`);

/** Small and large factors in words that need no powers of ten. */
const factor = (v) => { const tidy = (n) => { const m = 10 ** Math.max(0, Math.floor(Math.log10(n))); const r = Math.round(n / m) * m; return r >= 1e9 ? 'over a billion' : r >= 1e6 ? `${Math.round(r / 1e6)} million` : r.toLocaleString('en-US'); }; return v < 0.01 ? `1 ÷ ${tidy(1 / v)}` : v < 100 ? num(v, v < 1 ? 2 : 1) : tidy(v); };

export default function signal({ act = 'tanh', scale = 0.4 } = {}) {
  const sc = scope(); let kind = act, size = scale, norm = false, skip = false, run, wait = 0;
  const shapes = board(sc, { label: 'The values of the neurons in every layer', height: 260, role: 'img', draw(layer, w, hgt) {
    const top = 24, bottom = hgt - 40, x = linear(-0.5, DEPTH + 0.5, 34, w - 6), y = linear(-3, 3, bottom, top), half = (x(1) - x(0)) * 0.44;
    add(layer, [s('g', { class: 'axes' }, [-3, 0, 3].map((v) => [s('line', { x1: 34, x2: w - 6, y1: y(v), y2: y(v) }), s('text', { x: 26, y: y(v) + 4, 'text-anchor': 'end' }, num(v, 0))]), s('text', { class: 'axis-name', x: 34, y: 13 }, 'Value of a neuron'), s('text', { class: 'axis-name', x: w - 6, y: hgt - 5, 'text-anchor': 'end' }, 'Layer')),
      run.shapes.map((rows, l) => {
        const bins = new Array(BINS).fill(0); let n = 0; for (const r of rows) for (const v of r) { bins[Math.min(BINS - 1, Math.max(0, Math.floor(((v + 3) / 6) * BINS)))] += 1; n += 1; }
        const most = Math.max(...bins); return [bins.map((b, i) => b > 0 && s('rect', { class: l ? 'px-a' : 'px-b', x: x(l) - (half * b) / most, width: (2 * half * b) / most, y: y(-3 + ((i + 1) * 6) / BINS), height: Math.max(1, (bottom - top) / BINS - 1) })), s('g', { class: 'axes' }, s('text', { x: x(l), y: bottom + 17, 'text-anchor': 'middle' }, l ? String(l) : 'in'))];
      })]);
  } });
  const LOW = -8, HIGH = 6;
  const chart = board(sc, { label: 'The spread of the values forwards and of the slopes backwards, layer by layer', height: 270, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 44, r: 10, t: 26, b: 42 }, x = linear(0, DEPTH, pad.l, w - pad.r), y = linear(LOW, HIGH, hgt - pad.b, pad.t), at = (v) => y(Math.min(HIGH, Math.max(LOW, Math.log10(Math.max(1e-12, v))))), marks = [-8, -4, 0, 4];
    const line = (list, cls) => [s('path', { class: cls, d: list.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${at(v).toFixed(1)}`).join('') }), list.map((v, i) => s('circle', { class: `mark ${cls === 'line-a' ? 'g0' : 'g5'}`, cx: x(i), cy: at(v), r: 3.4 }))];
    add(layer, [s('rect', { class: 'healthy', x: pad.l, width: w - pad.l - pad.r, y: at(10), height: at(0.1) - at(10) }), s('g', { class: 'axes' }, marks.map((m) => [s('line', { x1: pad.l, x2: w - pad.r, y1: y(m), y2: y(m) }), s('text', { x: pad.l - 8, y: y(m) + 4, 'text-anchor': 'end' }, power(10 ** m))]), [0, 3, 6, 9, 12].map((l) => s('text', { x: x(l), y: hgt - pad.b + 17, 'text-anchor': 'middle' }, l ? String(l) : 'in')), s('text', { class: 'axis-name', x: pad.l, y: 13 }, 'Spread (each line: 10,000 times more)'), s('text', { class: 'axis-name', x: w - pad.r, y: hgt - 5, 'text-anchor': 'end' }, 'Layer')),
      line(run.forwards, 'line-a'), line(run.backwards, 'line-b')]);
  } });
  const reads = readouts({ out: ['Signal left at layer 12 (it started at 1)', 'lead'], back: ['Slope left at layer 1 (it started at 1)', 'whole'] }), say = h('p', { class: 'status', role: 'status' });
  const dial = slider({ label: 'Size of the first random weights', min: 0.2, max: 4, value: size, log: true, format: (v) => `${num(v, 2)} ÷ √n`, oninput: (v) => { size = v; draw(); } });
  function draw() {
    run = signals({ depth: DEPTH, act: kind, scale: size, norm, skip }); shapes.redraw(); chart.redraw();
    const out = run.forwards.at(-1), back = run.backwards[1] / run.backwards.at(-1), slope = Math.abs(Math.log10(Math.max(1e-12, back))), full = kind !== 'relu' && !skip && !norm && size > 1.6;
    reads.set({ out: factor(out), back: factor(back) });
    const flat = back < 0.03, wild = back > 30 || out > 100;
    say.textContent = flat ? (full ? 'The neurons are pushed to the ends of their range, where the curve is flat. A flat curve has no slope, so the first layers would learn next to nothing.' : `The slopes shrink on the way back. The first layer receives ${factor(back)} of what the last one gets, so it would hardly learn. This is the vanishing gradient.`) : wild ? 'The numbers grow with every layer. One step of learning would throw the weights far away. This is the exploding gradient.' : slope < 0.7 && out > 0.05 ? 'Signal and slopes pass through all twelve layers. A network like this can start to learn in every layer at once.' : 'Usable, but the layers get very different amounts of slope.';
    if (kind === 'relu' && !norm && !skip && slope < 0.35 && Math.abs(Math.log10(out)) < 0.35 && ++wait > 0 && labMilestone('signal:through')) toast('A clear line', 'You found a start at which a deep ReLU network passes everything through. Kaiming He and colleagues derived it in 2015: √2 ÷ √n.');
  }
  const acts = segmented({ label: 'Activation function', show: true, options: ['tanh', 'relu', 'sigmoid'].map((k) => [k, ACTIVATIONS[k][0]]), value: kind, onchange: (v) => { kind = v; draw(); } });
  const starts = [['Much too small', 0.4], ['Xavier: 1', 1], ['He: √2', Math.SQRT2], ['Too large', 3]];
  draw();
  return { el: layout([shapes.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ wide where many neurons have that value')), chart.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● signal, forwards'), h('span', { class: 'k1' }, '◆ slopes, backwards'), h('span', {}, 'Band: a healthy size'))], reads.el, say, acts.el, dial.el, h('div', { class: 'btn-row' }, starts.map(([t, v]) => button(t, () => { size = v; dial.set(v); draw(); }))), checkbox('Layer normalization after every layer', false, (v) => { norm = v; draw(); }).el, checkbox('Skip connections: add the input of a layer to its output', false, (v) => { skip = v; draw(); }).el), destroy: sc.destroy };
}
