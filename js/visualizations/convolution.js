// A small window slides over a picture: nine pixels times nine weights, added up, give one pixel of the map.
import { h, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { KERNELS, convolve, outSize, pool, relu } from '../algorithms/images.js';
import { scope, segmented, checkbox, layout, button, num, rush, ARROWS } from './kit.js';
import { paintPixels, pixels, fromBase64 } from './pixels.js';

const TINY = ['00000000', '01111110', '01111110', '00011000', '00011000', '00011000', '00011000', '00000000'].join('');
const drawn = (side, fn) => ({ side, map: Float32Array.from({ length: side * side }, (_, i) => fn(i % side, Math.floor(i / side))) });
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), short = (v) => { const t = num(v, 2).replace(/0+$/, '').replace(/\.$/, ''); return t.replace(/^(−?)0\./, '$1.') || '0'; };

export default async function convolution({ picture = 'cat', filter = 'upright' } = {}) {
  const file = await (await fetch('assets/data/pictures.json')).json(), sc = scope();
  const PICTURES = { cat: ['Cat', { side: file.side, map: fromBase64(file.pictures.cat) }], coins: ['Coins', { side: file.side, map: fromBase64(file.pictures.coins) }], stripes: ['Stripes', drawn(32, (x) => (Math.floor(x / 4) % 2 ? 0.9 : 0.1))], tiny: ['Letter T', drawn(8, (x, y) => Number(TINY[y * 8 + x]))] };
  let kind = picture, name = filter, weights = [...KERNELS[filter][1]], pad = 0, stride = 1, bend = false, shrink = false, at = [20, 24], shown = Infinity, out, seen;

  const left = pixels('The picture, with the window that is being read'), right = pixels('The feature map made so far'), eye = h('i', { class: 'window-frame' }), spot = h('i', { class: 'window-frame out' });
  const leftBox = h('div', { class: 'pixel-box', tabindex: 0, role: 'group', 'aria-label': 'Picture. Move the window with the arrow keys.' }, left, eye), rightBox = h('div', { class: 'pixel-box' }, right, spot);
  const words = { in: h('p', { class: 'pixel-name' }), out: h('p', { class: 'pixel-name' }) };
  const nine = (cls) => h('div', { class: `nine ${cls}` }, Array.from({ length: 9 }, () => h('span')));
  const seenGrid = nine('seen'), timesGrid = nine('times'), sum = h('p', { class: 'nine-sum mono' }), say = h('p', { class: 'status', role: 'status' }), size = h('p', { class: 'formula-line wrap mono' });
  const inputs = Array.from({ length: 9 }, (_, i) => h('input', { type: 'number', step: 0.5, min: -9, max: 9, inputmode: 'decimal', 'aria-label': `Weight in row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}`, oninput: (e) => { const v = Number(e.target.value); if (!Number.isFinite(v)) return; weights[i] = clamp(v, -9, 9); name = 'own'; presets.set('own'); draw(); } }));

  const pic = () => PICTURES[kind][1];
  function draw() {
    const p = pic(), whole = convolve(p.map, p.side, p.side, weights, { stride, pad }), n = whole.w;
    at = [clamp(at[0], 0, n - 1), clamp(at[1], 0, n - 1)]; seen = whole; out = bend ? { ...whole, map: relu(whole.map) } : whole;
    if (shown < Infinity) { const k = Math.floor(shown); at = [k % n, Math.floor(k / n)]; out = { ...out, map: out.map.map((v, i) => (i <= k ? v : 0)) }; }
    const top = Math.max(...whole.map.map(Math.abs), 1e-9), final = shrink ? pool(out.map, n, n) : out;
    paintPixels(left, p.map, p.side, p.side); paintPixels(right, final.map, final.w, final.h, { style: 'signed', top });
    const [ox, oy] = at, k = oy * n + ox, x0 = ox * stride - pad, y0 = oy * stride - pad, pct = (v, all) => `${(100 * v) / all}%`;
    Object.assign(eye.style, { left: pct(x0, p.side), top: pct(y0, p.side), width: pct(3, p.side), height: pct(3, p.side) });
    const q = shrink ? [Math.min(final.w - 1, ox >> 1), Math.min(final.h - 1, oy >> 1)] : at; Object.assign(spot.style, { left: pct(q[0], final.w), top: pct(q[1], final.h), width: pct(1, final.w), height: pct(1, final.h) });
    const own = Array.from({ length: 9 }, (_, i) => { const x = x0 + (i % 3), y = y0 + Math.floor(i / 3); return x >= 0 && y >= 0 && x < p.side && y < p.side ? p.map[y * p.side + x] : null; });
    own.forEach((v, i) => { const a = seenGrid.children[i], b = timesGrid.children[i], t = (v ?? 0) * weights[i]; a.textContent = v === null ? '0' : short(v); a.classList.toggle('outside', v === null); a.style.setProperty('--g', `${Math.round(255 * (v ?? 0))}`); a.classList.toggle('light', (v ?? 0) > 0.55); b.textContent = short(t); b.className = Math.abs(t) < 0.005 ? '' : t > 0 ? 'up' : 'down'; });
    inputs.forEach((input, i) => { if (document.activeElement !== input) input.value = String(Math.round(weights[i] * 100) / 100); });
    sum.textContent = `Sum: ${num(whole.map[k], 2)}${bend ? ` → ReLU → ${num(Math.max(0, whole.map[k]), 2)}` : ''}`;
    words.in.textContent = `Picture, ${p.side} × ${p.side}`; words.out.textContent = `Map, ${final.w} × ${final.h}`;
    size.textContent = `(${p.side} + 2·${pad} − 3) ÷ ${stride} + 1 = ${outSize(p.side, 3, stride, pad)}${(p.side + 2 * pad - 3) % stride ? ' (rounded down)' : ''}${shrink ? `, then halved by pooling: ${final.w}` : ''}`;
    if (shown === Infinity) verdict(whole, top);
  }
  function verdict(whole, top) {
    const total = weights.reduce((a, b) => a + b, 0), silent = top < 1e-4 && weights.some((v) => v);
    say.textContent = weights.every((v) => !v) ? 'Nine zeros see nothing at all.' : silent ? 'This filter finds nothing here: the map is empty.' : name === 'upright' ? 'Amber: from dark to bright, going right. Cobalt: from bright to dark. Flat areas give zero, because the nine weights add up to 0.' : name === 'level' ? 'The same filter turned on its side. It answers where dark and bright lie above each other.' : name === 'outline' ? 'The centre against its eight neighbours: zero in flat areas, strong at every edge and every hair.' : name === 'blur' ? 'Nine times one ninth: the average of the neighbourhood. Fine detail disappears.' : name === 'sharpen' ? 'The centre is strengthened and its neighbours are taken away.' : name === 'same' ? 'A single 1 in the middle copies the picture.' : `Your own filter. The weights add up to ${short(total)}, so a flat area gives ${Math.abs(total) < 0.005 ? 'zero' : 'its brightness times that'}.`;
    if (silent && kind === 'stripes' && labMilestone('convolution:blind')) toast('Blind on purpose', 'The picture is full of edges, but not of the kind that this filter looks for.');
  }
  const speed = () => { const n = outSize(pic().side, 3, stride, pad); return Math.max(shown < n ? 0.25 : 0, (n * n) / 420); };
  const step = () => { const n = outSize(pic().side, 3, stride, pad); shown += speed(); if (shown >= n * n - 1) { shown = Infinity; draw(); slide.textContent = 'Watch it slide'; return false; } draw(); return true; };
  const runner = sc.loop(leftBox, step);
  const stop = () => { runner.stop(); shown = Infinity; slide.textContent = 'Watch it slide'; };
  const slide = button('Watch it slide', () => { if (runner.running) { stop(); draw(); return; } shown = 0; slide.textContent = 'Stop'; say.textContent = 'Row by row: the window reads nine pixels, and every stop gives one pixel of the map.'; if (!rush(step)) runner.start(); }, 'primary');
  for (const [box, isOut] of [[leftBox, false], [rightBox, true]]) {
    const move = (e) => { const r = box.getBoundingClientRect(), a = (e.clientX - r.left) / r.width, b = (e.clientY - r.top) / r.height, n = seen.w, side = pic().side; at = isOut ? [a, b].map((v) => Math.floor(v * n)) : [a, b].map((v) => Math.round((v * side - 1.5 + pad) / stride)); draw(); };
    sc.on(box, 'pointerdown', (e) => { stop(); box.setPointerCapture(e.pointerId); move(e); }); sc.on(box, 'pointermove', (e) => { if (e.buttons || e.pointerType === 'mouse') { if (!runner.running) move(e); } });
  }
  sc.on(leftBox, 'keydown', (e) => { const d = ARROWS[e.key]; if (!d) return; e.preventDefault(); stop(); at = [at[0] + d[0], at[1] - d[1]]; draw(); });
  sc.on(document, 'themechange', draw);
  const presets = segmented({ label: 'Filter', show: true, options: [...Object.entries(KERNELS).map(([k, v]) => [k, v[0]]), ['own', 'My own']], value: name, onchange: (v) => { stop(); name = v; weights = v === 'own' ? weights : [...KERNELS[v][1]]; draw(); } });
  const pick = segmented({ label: 'Picture', show: true, options: Object.entries(PICTURES).map(([k, v]) => [k, v[0]]), value: kind, onchange: (v) => { stop(); kind = v; at = v === 'tiny' ? [2, 1] : [Math.floor(pic().side / 3), Math.floor(pic().side / 2.6)]; draw(); } });
  const strides = segmented({ label: 'Stride: how far the window jumps', show: true, options: [['1', '1'], ['2', '2'], ['3', '3']], value: '1', onchange: (v) => { stop(); stride = Number(v); draw(); } });
  draw();
  const el = layout([pick.el, h('div', { class: 'twin' }, h('div', {}, words.in, leftBox), h('div', {}, words.out, rightBox)), h('p', { class: 'key' }, h('span', { class: 'k1' }, '■ above zero'), h('span', { class: 'k0' }, '■ below zero'), h('span', {}, 'Move over either picture')),
    h('div', { class: 'nine-row' }, h('div', {}, h('p', { class: 'pixel-name' }, 'Pixels'), seenGrid), h('b', { 'aria-hidden': 'true' }, '×'), h('div', {}, h('p', { class: 'pixel-name' }, 'Weights'), h('div', { class: 'nine edit' }, inputs)), h('b', { 'aria-hidden': 'true' }, '='), h('div', {}, h('p', { class: 'pixel-name' }, 'Products'), timesGrid)), sum],
  presets.el, say, h('div', { class: 'btn-row' }, slide), strides.el, checkbox('Padding: a frame of zeros around the picture', false, (v) => { stop(); pad = v ? 1 : 0; draw(); }).el, checkbox('ReLU: set everything below zero to zero', false, (v) => { stop(); bend = v; draw(); }).el, checkbox('Max pooling: keep the strongest of each 2 × 2', false, (v) => { stop(); shrink = v; draw(); }).el, h('p', { class: 'lab-name' }, 'Size of the map'), size);
  return { el, destroy: sc.destroy };
}
