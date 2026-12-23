// Attention does not notice order. Positions are added as a pattern of waves, or by turning the vectors. Compare both.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { placeCode, speed } from '../algorithms/positions.js';
import { dot } from '../algorithms/attention.js';
import { scope, slider, segmented, board, layout, linear, axes, css, num } from './kit.js';

const SIZE = 32, LONG = 60;

export default function positions({ tab = 'waves' } = {}) {
  const sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }); let pos = 7, other = 12, gap = 5;
  const codes = Array.from({ length: LONG }, (_, p) => placeCode(p, SIZE)), clocks = [0, 2, 4, 6, 8];
  const hands = board(sc, { label: 'Clock hands: each pair of numbers turns at its own speed', height: 118, role: 'img', draw(layer, w, hgt) {
    const step = w / clocks.length, r = Math.min(38, step / 2 - 6);
    add(layer, clocks.map((k, i) => { const cx = step * (i + 0.5), cy = 46, a = pos * speed(k, SIZE), x = cx + r * Math.sin(a), y = cy - r * Math.cos(a); return [s('circle', { class: 'clock', cx, cy, r }), s('line', { class: 'clock-hand', x1: cx, y1: cy, x2: x, y2: y }), s('circle', { class: 'mark g5', cx: x, cy: y, r: 4 }), s('text', { class: 'map-name', x: cx, y: hgt - 8, 'text-anchor': 'middle' }, `pair ${k + 1}`)]; }));
  } });
  const canvas = h('canvas', { class: 'heat', role: 'img', 'aria-label': 'Codes of 60 positions, 32 numbers each' }), marker = h('i', { class: 'row-marker' }), heat = h('div', { class: 'heat-box' }, canvas, marker);
  const paint = () => {
    const c = canvas.getContext('2d'), rgb = (n) => { const v = parseInt((css(document.body, n) || '#808080').slice(1), 16); return [v >> 16, (v >> 8) & 255, v & 255]; }, paper = rgb('--sheet'), up = rgb('--amber'), down = rgb('--cobalt'); canvas.width = SIZE; canvas.height = LONG;
    const image = c.createImageData(SIZE, LONG); codes.forEach((row, p) => row.forEach((v, d) => { const to = v > 0 ? up : down, t = Math.abs(v); image.data.set([...paper.map((q, k) => q + (to[k] - q) * t), 255], (p * SIZE + d) * 4); })); c.putImageData(image, 0, 0);
  };
  const near = board(sc, { label: 'How alike the code of this position is to every other', height: 210, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 40, r: 10, t: 26, b: 42 }, list = codes.map((q) => dot(codes[pos], q) / (SIZE / 2)), x = linear(0, LONG - 1, pad.l, w - pad.r), y = linear(-0.2, 1, hgt - pad.b, pad.t);
    add(layer, [axes({ x, y, w, hgt, pad, xTicks: [0, 20, 40, 59], yTicks: [0, 0.5, 1], xLabel: 'Position in the sentence', yLabel: 'Alike' }), s('line', { class: 'now-line', x1: x(pos), x2: x(pos), y1: pad.t, y2: hgt - pad.b }), s('path', { class: 'line-a', d: list.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('') })]);
  } });
  const say = h('p', { class: 'status', role: 'status' }), dial = slider({ label: 'Position', min: 0, max: LONG - 1, step: 1, value: pos, format: (v) => String(v), oninput: (v) => { pos = v; waves(); } });
  function waves() {
    hands.redraw(); near.redraw(); marker.style.top = `${(100 * pos) / LONG}%`; marker.style.height = `${100 / LONG}%`;
    say.textContent = `Position ${pos}. The first pair turns fast and tells neighbours apart. The later pairs turn slowly and tell the beginning from the end. Together they give every position its own pattern, like the hands of a clock.`;
  }
  /* Rotary: one pair of numbers for a query and a key, turned by position. */
  const Q = [1, 0.35], K = [0.55, 0.95], angle = 0.18, turn = (v, p) => { const c = Math.cos(angle * p), n = Math.sin(angle * p); return [v[0] * c - v[1] * n, v[0] * n + v[1] * c]; };
  const wheel = board(sc, { label: 'A query and a key, each turned by its position', height: 320, role: 'img', draw(layer, w, hgt) {
    const cx = w / 2, cy = hgt / 2, r = Math.min(w, hgt) / 2 - 26, arrowTo = (v, cls, name) => { const x = cx + v[0] * r, y = cy - v[1] * r, d = Math.hypot(x - cx, y - cy), ux = (x - cx) / d, uy = (y - cy) / d; return [s('path', { class: `arrow ${cls}`, d: `M${cx} ${cy}L${x} ${y}M${x - 11 * ux - 6 * uy} ${y - 11 * uy + 6 * ux}L${x} ${y}L${x - 11 * ux + 6 * uy} ${y - 11 * uy - 6 * ux}` }), name && s('text', { class: 'map-word', x: x + 14 * ux, y: y + 14 * uy + 5, 'text-anchor': 'middle', 'font-size': 14 }, name)]; };
    add(layer, [s('circle', { class: 'clock', cx, cy, r }), arrowTo(Q, 'faint'), arrowTo(K, 'faint'), arrowTo(turn(Q, other), 'a', 'query'), arrowTo(turn(K, other - gap), 'b', 'key')]);
  } });
  const work = h('p', { class: 'formula-line wrap mono' }), told = h('p', { class: 'status', role: 'status' });
  const turnDials = [slider({ label: 'Position of the query', min: 0, max: 40, step: 1, value: other, format: (v) => String(v), oninput: (v) => { other = v; rotary(true); } }), slider({ label: 'Distance back to the key', min: 0, max: 20, step: 1, value: gap, format: (v) => String(v), oninput: (v) => { gap = v; rotary(); } })];
  let slid = 0;
  function rotary(moved) {
    wheel.redraw(); const a = turn(Q, other), b = turn(K, other - gap), score = a[0] * b[0] + a[1] * b[1]; work.textContent = `query · key = ${num(score, 3)}`;
    told.textContent = moved ? 'Both arrows turn together, so the angle between them stays the same, and so does the score. Only the distance counts, not the place in the sentence.' : `The key stands ${gap} ${gap === 1 ? 'word' : 'words'} before the query. Change the distance and the score changes; change the position and it does not.`;
    if (moved && ++slid > 6 && labMilestone('positions:distance')) toast('Only the distance counts', 'You turned both arrows and the score stayed the same.');
  }
  const open = (v) => { if (v === 'waves') { swap(main, hands.box, h('p', { class: 'pixel-name' }, 'The codes of 60 positions, one per row'), heat, near.box); swap(side, dial.el, say, h('p', {}, 'Without a code, attention sees a sentence as a bag of words: “dog bites man” and “man bites dog” would be the same to it.'), h('p', {}, 'This is the pattern of the first Transformer (2017): sine and cosine waves, added to the word vectors.')); paint(); waves(); } else { swap(main, wheel.box, work); swap(side, turnDials.map((d) => d.el), told, h('p', {}, 'Many language models of today use this idea, called rotary embeddings (RoPE, 2021). Queries and keys are turned by an angle that grows with the position, pair by pair, each pair at its own speed.')); rotary(); } };
  sc.on(document, 'themechange', paint); open(tab);
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'Method', options: [['waves', 'Waves, added'], ['rotary', 'Turning, today']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
