// A real small convolutional network, opened up: every map it makes on the way from pixels to an answer, next to a rival without filters.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { readWithFilters, readPlainly, shift, unpackBytes } from '../algorithms/images.js';
import { softmax } from '../algorithms/attention.js';
import { scope, board, layout, button, linear, axes } from './kit.js';
import { paintPixels, pixels, fromHex } from './pixels.js';

const percent = (v) => (v > 0.995 ? '>99%' : v < 0.005 ? '<1%' : `${Math.round(v * 100)}%`), best = (p) => p.indexOf(Math.max(...p));

export default async function cnn({ sample = 6 } = {}) {
  const file = await (await fetch('assets/data/cnn.json')).json(), sc = scope(), parts = file.cnn.parts.map(unpackBytes), plain = file.plain.parts.map(unpackBytes);
  const samples = file.samples.map((q) => ({ digit: q.digit, map: fromHex(q.pixels) }));
  let start = samples[sample].map, truth = samples[sample].digit, move = [0, 0], chosen = null, pen = false, queued = false, own = false;

  const eye = pixels('The digit that the networks read, 28 by 28 pixels', 'ink'), frame = h('i', { class: 'window-frame', hidden: true }), box = h('div', { class: 'pixel-box' }, eye, frame);
  const maps = (n, layer) => Array.from({ length: n }, (_, i) => { const canvas = pixels(`Map ${i + 1} of layer ${layer}`); return { canvas, el: h('button', { type: 'button', class: 'map-key', 'aria-label': `Map ${i + 1} of layer ${layer}`, 'aria-pressed': 'false', onclick: () => { chosen = chosen?.[0] === layer && chosen[1] === i ? null : [layer, i]; draw(); } }, canvas) }; });
  const one = maps(8, 1), two = maps(16, 2), filter = pixels('The filter of this map, 5 by 5 weights'), about = h('div', { class: 'map-about' });
  const table = (label) => { const rows = Array.from({ length: 10 }, (_, d) => { const i = h('i'), t = h('span', { class: 'num' }); return { el: h('li', {}, h('b', {}, d), h('span', { class: 'lane' }, i), t), i, t }; }), says = h('p', { class: 'says' }); return { el: h('div', {}, h('p', { class: 'pixel-name' }, label), h('ol', { class: 'bars tight' }, rows.map((r) => r.el))), quick: h('div', {}, h('p', { class: 'pixel-name' }, label), says), rows, says }; };
  const seer = table('With filters'), rival = table('Without'), say = h('p', { class: 'status', role: 'status' }), where = h('p', { class: 'pixel-name' });

  const chart = board(sc, { label: 'Share of 10,000 test digits read correctly after moving them', height: 230, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 44, r: 12, t: 26, b: 42 }, x = linear(0, 8, pad.l, w - pad.r), y = linear(0, 1, hgt - pad.b, pad.t), far = Math.min(8, Math.max(Math.abs(move[0]), Math.abs(move[1])));
    const line = (list, cls) => s('path', { class: cls, d: list.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('') });
    add(layer, [axes({ x, y, w, hgt, pad, xTicks: [0, 2, 4, 6, 8], yTicks: [0, 0.5, 1], fy: (v) => `${v * 100}%`, xLabel: 'Moved by (pixels)', yLabel: 'Read correctly' }), s('line', { class: 'now-line', x1: x(far), x2: x(far), y1: pad.t, y2: hgt - pad.b }), line(file.cnn.shifted, 'line-a'), line(file.plain.shifted, 'line-b'), s('circle', { class: 'mark g0', cx: x(far), cy: y(file.cnn.shifted[far]), r: 5 }), s('circle', { class: 'mark g5', cx: x(far), cy: y(file.plain.shifted[far]), r: 5 })]);
  } });

  function fill(t, scores) { const p = softmax(scores), top = best(p); t.rows.forEach((r, d) => { r.i.style.width = `${100 * p[d]}%`; r.t.textContent = percent(p[d]); r.el.classList.toggle('top', d === top); }); t.says.textContent = `${top}`; t.says.classList.toggle('miss', truth !== null && top !== truth); return top; }
  function draw() {
    const image = shift(start, 28, ...move), empty = image.every((v) => v < 0.05), net = readWithFilters(parts, image), other = readPlainly(plain, image); let top = 0;
    paintPixels(eye, image, 28, 28, { style: 'ink', top: 1 });
    for (const [list, keys] of [[net.first, one], [net.second, two]]) { top = Math.max(...list.map((m) => Math.max(...m.map)), 1e-6); list.forEach((m, i) => paintPixels(keys[i].canvas, m.map, m.w, m.h, { style: 'signed', top })); }
    [...one, ...two].forEach((k, i) => k.el.setAttribute('aria-pressed', String(!!chosen && (chosen[0] === 1 ? i === chosen[1] : i === chosen[1] + 8))));
    const a = fill(seer, net.scores), b = fill(rival, other.scores), far = Math.abs(move[0]) + Math.abs(move[1]);
    where.textContent = far ? `Moved ${[move[0] && `${Math.abs(move[0])} ${move[0] > 0 ? 'right' : 'left'}`, move[1] && `${Math.abs(move[1])} ${move[1] > 0 ? 'down' : 'up'}`].filter(Boolean).join(', ')}` : 'In the middle';
    say.textContent = empty ? 'Nothing drawn yet.' : truth === null ? `The network with filters reads a ${a}, the one without reads a ${b}.` : a === truth && b === truth ? (far ? `Both still read the ${truth}. Move it further.` : `Both read the ${truth} correctly. Now move it with the arrows.`) : a === truth ? `The digit is still a ${truth}. The network without filters now reads a ${b}, because other pixels carry the ink.` : b === truth ? `The network with filters is wrong this time: it reads a ${a}. The rival reads the ${truth} correctly.` : `Both are wrong: ${a} and ${b} instead of ${truth}.`;
    if (far && truth !== null && a === truth && b !== truth && labMilestone('cnn:shift')) toast('Same digit, other place', 'You found a move that fools the network without filters, but not the one with them.');
    chart.redraw(); explain(net);
  }
  function explain(net) {
    frame.hidden = true;
    if (!chosen) { swap(about, h('p', { class: 'fine' }, 'Press a map to see what its filter looks for, and where it answers most.')); return; }
    const [layer, i] = chosen, m = (layer === 1 ? net.first : net.second)[i], at = m.map.indexOf(Math.max(...m.map)), x = at % m.w, y = Math.floor(at / m.w), quiet = m.map[at] <= 0;
    const [left, top, wide] = layer === 1 ? [x, y, 5] : [2 * x, 2 * y, 14];
    if (!quiet) { frame.hidden = false; Object.assign(frame.style, { left: `${(100 * left) / 28}%`, top: `${(100 * top) / 28}%`, width: `${(100 * wide) / 28}%`, height: `${(100 * wide) / 28}%` }); }
    if (layer === 1) { const w = parts[0].subarray(i * 25, i * 25 + 25); swap(about, h('div', { class: 'filter-box' }, filter), h('p', {}, h('b', {}, `Filter ${i + 1}, learned from 60,000 digits. `), quiet ? 'It finds nothing in this picture.' : 'It answers most where the frame is: ink under the amber weights, and none under the cobalt ones.')); paintPixels(filter, w, 5, 5, { style: 'signed' }); }
    else swap(about, h('p', {}, h('b', {}, `Map ${i + 1} of the second layer. `), quiet ? 'It finds nothing in this picture.' : 'It combines all eight maps of the first layer. One of its pixels sees 14 × 14 pixels of the picture: the frame shows where it answers most.'));
  }
  const queue = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; draw(); }); } };
  const ink = (e) => { const r = box.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * 28 - 0.5, py = ((e.clientY - r.top) / r.height) * 28 - 0.5; for (let y = 0; y < 28; y += 1) for (let x = 0; x < 28; x += 1) { const v = Math.max(0, Math.min(1, 1.9 - Math.hypot(x - px, y - py))); if (v > start[y * 28 + x]) start[y * 28 + x] = v; } queue(); };
  sc.on(box, 'pointerdown', (e) => { e.preventDefault(); if (!own) wipe(); if (move[0] || move[1]) { start = shift(start, 28, ...move); move = [0, 0]; } pen = true; box.setPointerCapture(e.pointerId); ink(e); });
  sc.on(box, 'pointermove', (e) => { if (pen) for (const q of e.getCoalescedEvents?.() || [e]) ink(q); }); sc.on(box, 'pointerup', () => { pen = false; }); sc.on(box, 'pointercancel', () => { pen = false; });
  const wipe = () => { start = new Float32Array(784); truth = null; own = true; move = [0, 0]; draw(); picks.forEach((p) => p.setAttribute('aria-pressed', 'false')); };
  const go = (dx, dy) => { move = [Math.max(-8, Math.min(8, move[0] + dx)), Math.max(-8, Math.min(8, move[1] + dy))]; draw(); };
  const order = [...samples.keys()].sort((a, b) => samples[a].digit - samples[b].digit), shown = order.filter((i, k) => k === 0 || samples[order[k - 1]].digit !== samples[i].digit || i >= 20);
  const picks = shown.map((i) => { const c = pixels('', 'ink'); const el = h('button', { type: 'button', class: 'map-key', 'aria-label': `A handwritten ${samples[i].digit}${i >= 20 ? ', a difficult one' : ''}`, 'aria-pressed': String(i === sample), onclick: () => { start = samples[i].map; truth = samples[i].digit; own = false; move = [0, 0]; picks.forEach((p) => p.setAttribute('aria-pressed', String(p === el))); draw(); } }, c); el.paint = () => paintPixels(c, samples[i].map, 28, 28, { style: 'ink', top: 1 }); return el; });
  const again = () => { picks.forEach((p) => p.paint()); draw(); };
  sc.on(document, 'themechange', again); requestAnimationFrame(again);
  const key = (label, name, dx, dy) => h('button', { type: 'button', class: `move-key ${name}`, 'aria-label': `Move the digit one pixel ${name}`, onclick: () => go(dx, dy) }, label);
  const el = layout([h('div', { class: 'cnn-top' }, h('div', {}, where, box), h('div', { class: 'cnn-side' }, h('div', { class: 'twin tight' }, seer.quick, rival.quick), h('div', { class: 'move-pad', role: 'group', 'aria-label': 'Move the digit' }, key('↑', 'up', 0, -1), key('←', 'left', -1, 0), key('→', 'right', 1, 0), key('↓', 'down', 0, 1)), button('Draw your own', wipe))),
    h('p', { class: 'pixel-name spaced' }, 'Real digits, the last ones difficult'), h('div', { class: 'map-grid small' }, picks),
    h('p', { class: 'pixel-name spaced' }, 'Layer 1: 8 filters, 8 maps of 24 × 24'), h('div', { class: 'map-grid' }, one.map((m) => m.el)), h('p', { class: 'pixel-name spaced' }, 'Pooling halves each map. Layer 2: 16 maps of 8 × 8'), h('div', { class: 'map-grid' }, two.map((m) => m.el)), about],
  h('div', { class: 'twin' }, seer.el, rival.el), say, chart.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, `● with filters, ${file.cnn.size.toLocaleString('en-US')} numbers`), h('span', { class: 'k1' }, `◆ without, ${file.plain.size.toLocaleString('en-US')} numbers`)));
  return { el, destroy: sc.destroy };
}
