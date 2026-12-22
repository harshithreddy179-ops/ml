// Today is an echo of yesterday plus a surprise. Turn up the echo and see what happens to the series and to its forecast.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { acf } from '../algorithms/series.js';
import { scope, slider, readouts, board, layout, linear, axes, ticks, num, button } from './kit.js';

const LONG = 160, AHEAD = 40;
/** x[t] = a·x[t−1] + e[t] + b·e[t−1]. The same surprises are used for every setting of the dials. */
export function echoes(a, b, seed) {
  const r = rng(seed), e = Array.from({ length: LONG + 60 }, () => gaussian(r)), x = [0];
  for (let t = 1; t < e.length; t += 1) x.push(a * x[t - 1] + e[t] + b * e[t - 1]);
  return { x: x.slice(60), e: e.slice(60) };
}
/** Best forecast and its uncertainty, computed from the dials: the echo fades, the surprises add up. */
export function ahead(a, b, last, surprise, steps) {
  const out = []; let guess = a * last + b * surprise, weight = 1, spread = 0;
  for (let k = 1; k <= steps; k += 1) { spread += weight ** 2; out.push([guess, Math.sqrt(spread)]); weight = k === 1 ? a + b : weight * a; guess *= a; }
  return out;
}
export const theory = (a, b, k) => { if (Math.abs(a) >= 1) return null; if (!k) return 1; const one = ((1 + a * b) * (a + b)) / (1 + 2 * a * b + b * b); return one * a ** (k - 1); };

export default function echo({ a: begin = 0.8 } = {}) {
  const sc = scope(); let a = begin, b = 0, seed = 6, data, fan;
  const main = board(sc, { label: 'The series, its forecast and the range of doubt', height: 310, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 40, r: 12, t: 28, b: 42 }, sx = linear(0, LONG + AHEAD, pad.l, w - pad.r), lim = Math.max(4, ...data.x.map(Math.abs), ...fan.map(([g, d]) => Math.abs(g) + 1.64 * d)) * 1.05, top = Math.min(lim, 40), sy = linear(-top, top, hgt - pad.b, pad.t), clip = (v) => Math.max(-top, Math.min(top, v)), n = LONG - 1;
    const band = `M${sx(n)} ${sy(data.x[n])}${fan.map(([g, d], i) => `L${sx(n + 1 + i).toFixed(1)} ${sy(clip(g + 1.64 * d)).toFixed(1)}`).join('')}${[...fan].reverse().map(([g, d], i) => `L${sx(n + fan.length - i).toFixed(1)} ${sy(clip(g - 1.64 * d)).toFixed(1)}`).join('')}Z`;
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [0, 40, 80, 120, 160, 200].filter((v) => v <= LONG + AHEAD), yTicks: ticks(-top, top, 4), xLabel: 'Step', yLabel: 'Distance from the usual level' }), s('path', { class: 'side-ripe', d: band }), s('line', { class: 'step-line', x1: pad.l, x2: w - pad.r, y1: sy(0), y2: sy(0) }), s('path', { class: 'line-a thin', d: data.x.map((v, i) => `${i ? 'L' : 'M'}${sx(i).toFixed(1)} ${sy(clip(v)).toFixed(1)}`).join('') }), s('path', { class: 'line-b', d: `M${sx(n)} ${sy(clip(data.x[n]))}${fan.map(([g], i) => `L${sx(n + 1 + i).toFixed(1)} ${sy(clip(g)).toFixed(1)}`).join('')}` })]);
  } });
  const memory = board(sc, { label: 'Autocorrelation: how much of a value is still there some steps later', height: 200, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 40, r: 12, t: 28, b: 42 }, bars = acf(data.x, 20), sx = linear(0, 20, pad.l + 10, w - pad.r - 10), sy = linear(-1, 1, hgt - pad.b, pad.t);
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [0, 5, 10, 15, 20], yTicks: [-1, 0, 1], xLabel: 'Steps apart', yLabel: 'Memory' }), s('line', { class: 'step-line', x1: pad.l, x2: w - pad.r, y1: sy(0), y2: sy(0) }), bars.map((v, k) => [s('line', { class: 'line-a', x1: sx(k), x2: sx(k), y1: sy(0), y2: sy(v) }), theory(a, b, k) !== null && s('circle', { class: 'mark g5', cx: sx(k), cy: sy(theory(a, b, k)), r: 3.6 })])]);
  } });
  const reads = readouts({ half: ['Half of a surprise is gone after', 'lead'], one: ['Memory, one step'], doubt: ['Doubt, 1 and 40 steps ahead'] }), say = h('p', { class: 'status', role: 'status' });
  function draw(byHand) {
    data = echoes(a, b, seed); fan = ahead(a, b, data.x.at(-1), data.e.at(-1), AHEAD); main.redraw(); memory.redraw();
    const size = Math.abs(a), half = size < 0.02 ? 1 : size >= 1 ? Infinity : Math.max(1, Math.ceil(Math.log(0.5) / Math.log(size)));
    reads.set({ half: half === Infinity ? 'never' : `${half} ${half === 1 ? 'step' : 'steps'}`, one: num(acf(data.x, 1)[1]), doubt: `±${num(1.64 * fan[0][1], 1)}, ±${num(1.64 * fan.at(-1)[1], 1)}` });
    say.textContent = a > 1.001 ? 'More than a full echo: every step feeds itself, and the series explodes. No real series does this for long.' : size > 0.995 && a > 0 ? 'A full echo. Nothing is ever forgotten, so this is a random walk. The best forecast is the last value, and the doubt grows without end.' : a > 0.85 ? 'A long memory. It wanders far from its usual level but is always pulled back. The forecast returns slowly.' : a > 0.25 ? 'A moderate echo. The forecast slides back to the usual level within a few steps.' : a >= -0.25 ? (Math.abs(b) > 0.25 ? 'Only the last surprise echoes, once. After one step the forecast is the usual level.' : 'Almost no echo. The past says nothing, and the best forecast is simply the usual level.') : 'A negative echo: high is followed by low. The forecast zigzags while it fades.';
    if (byHand && a > 0.995 && a < 1.001 && labMilestone('echo:walk')) toast('The edge of memory', 'At exactly 1 the series stops returning. That is the unit root that a test looks for.');
  }
  const first = slider({ label: 'Echo of yesterday (the AR weight)', min: -0.95, max: 1.03, step: 0.01, value: a, oninput: (v) => { a = v; draw(true); } });
  const second = slider({ label: 'Echo of yesterday’s surprise (the MA weight)', min: -0.9, max: 0.9, step: 0.05, value: b, oninput: (v) => { b = v; draw(true); } });
  draw(false);
  return { el: layout([main.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— The series'), h('span', { class: 'k1' }, '— Forecast, with the range that should hold 90% of the time')), memory.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '| Measured in this series'), h('span', { class: 'k1' }, '● Expected from the two weights'))], reads.el, say, first.el, second.el, h('div', { class: 'btn-row' }, button('Set the echo to 1', () => { a = 1; first.set(1); draw(true); }), button('New surprises', () => { seed += 1; draw(false); }))), destroy: sc.destroy };
}
