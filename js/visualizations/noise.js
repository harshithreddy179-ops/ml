// Pictures out of noise: points in the plane with the exact answer, and a small trained network that paints digits on the device.
import { h, s, swap, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { readWeights } from '../algorithms/transformer.js';
import { SHAPES, bestGuess, stepBack, cloud, keep, painter, paintStep, noiseOf } from '../algorithms/noise.js';
import { scope, slider, segmented, layout, button, readouts, board, linear, num } from './kit.js';

const DOTS = 260, STEPS = 60, whole = (v) => Math.round(v).toLocaleString('en-US');
/** Draws a square picture with values from -1 to 1 on a canvas, one pixel for each number. */
export function putPicture(canvas, values, side) { const c = canvas.getContext('2d'), img = c.createImageData(side, side); values.forEach((v, i) => { const k = Math.max(0, Math.min(255, (v + 1) * 127.5)); img.data.set([k, k, k, 255], 4 * i); }); c.putImageData(img, 0, 0); }

export default async function noiseLab({ tab = 'points' } = {}) {
  const sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }); let net = null, facts = null, busy = 0;

  /* 1. Points in the plane */
  let shape = 'heart', blur = 0.05, now = 1, seed = 2, dots = [], from = [], examples = SHAPES.heart(60), dir = 0;
  const say = h('p', { class: 'status', role: 'status' }), clock = slider({ label: 'Noise', min: 0, max: 1, step: 1 / STEPS, value: 1, format: (v) => `${Math.round(100 * v)}%`, oninput: (v) => { loop.stop(); travel(v); } });
  const map = board(sc, { label: 'Points on their way between pure noise and a shape', height: 420, role: 'img', draw(g, w, hgt) {
    const half = Math.min(w, hgt) / 2 - 8, x = (v) => w / 2 + (v * half) / 2.3, y = (v) => hgt / 2 - (v * half) / 2.3, arrows = [];
    if (now > 0.02 && now < 0.985) { const [a] = keep(now), n = 11; for (let i = 0; i < n; i += 1) for (let j = 0; j < n; j += 1) { const p = [-2 + (4 * i) / (n - 1), -2 + (4 * j) / (n - 1)], q = bestGuess(p, examples, now, blur), d = [a * q[0] - p[0], a * q[1] - p[1]], len = Math.hypot(...d) || 1, k = Math.min(0.17, len * 0.5) / len; arrows.push(`M${(x(p[0]) + (2 * d[1]) / len).toFixed(1)} ${(y(p[1]) + (2 * d[0]) / len).toFixed(1)}L${(x(p[0]) - (2 * d[1]) / len).toFixed(1)} ${(y(p[1]) - (2 * d[0]) / len).toFixed(1)}L${x(p[0] + k * d[0]).toFixed(1)} ${y(p[1] + k * d[1]).toFixed(1)}Z`); } }
    g.append(s('path', { class: 'field-lines', d: arrows.join('') }), ...(now < 0.35 ? examples.map((m) => s('circle', { class: 'example', cx: x(m[0]), cy: y(m[1]), r: 3 })) : []), ...dots.filter((p) => x(p[0]) > 3 && x(p[0]) < w - 3 && y(p[1]) > 3 && y(p[1]) < hgt - 3).map((p) => s('circle', { class: 'grain', cx: x(p[0]).toFixed(1), cy: y(p[1]).toFixed(1), r: 2.6 })));
  } });
  const near = () => dots.filter((p) => examples.some((m) => Math.hypot(p[0] - m[0], p[1] - m[1]) < 0.012)).length / dots.length;
  /** Moves the points from pure noise to the wanted amount of noise, always in the same small steps, so that every position of the slider is reproducible. */
  function travel(t) { const goal = Math.round(t * STEPS); dots = from.map((p) => [...p]); for (let k = STEPS; k > goal; k -= 1) dots = dots.map((p) => stepBack(p, bestGuess(p, examples, k / STEPS, blur), k / STEPS, (k - 1) / STEPS)); now = goal / STEPS; map.redraw(); tell(); }
  function tell() {
    const copies = now === 0 ? near() : 0;
    say.textContent = now >= 1 ? 'Pure noise. Nothing of the shape is left, and nobody could say what these points will become.' : now > 0 ? 'The arrows show the best guess: where does a point at this place probably come from? Every step moves the points a little that way.' : copies > 0.9 ? 'Finished, but look closely: every new point sits exactly on an example. A perfect guesser only copies.' : 'Finished. The new points follow the shape, and most of them are not copies of an example.';
    if (now === 0 && copies > 0.95 && labMilestone('noise:copy')) toast('Only copies', 'With a blur of zero, the perfect guess leads every point to an example it has seen.');
  }
  const loop = sc.loop(map.box, () => {
    if (dir < 0) { const k = Math.round(now * STEPS); dots = dots.map((p) => stepBack(p, bestGuess(p, examples, now, blur), now, (k - 1) / STEPS)); now = (k - 1) / STEPS; } else now = Math.min(1, now + 1 / STEPS);
    if (dir > 0) { const [a, b] = keep(now); dots = start.map((m, i) => [a * m[0] + b * from[i][0], a * m[1] + b * from[i][1]]); }
    clock.set(now); map.redraw(); if (now <= 0 || now >= 1) { now = Math.round(now); if (now) dots = from.map((p) => [...p]); tell(); return false; } return true;
  }); let start = [];
  function reset() { loop.stop(); examples = SHAPES[shape](60); from = cloud(DOTS, seed); now = 1; dots = from.map((p) => [...p]); clock.set(1); map.redraw(); tell(); }
  const run = (d) => { if (reducedMotion()) { clock.set(d < 0 ? 0 : 1); travel(d < 0 ? 0 : 1); return; } dir = d; if (d < 0) { if (now === 0) { seed += 1; reset(); } } else start = Array.from({ length: DOTS }, (_, i) => examples[i % examples.length]); if (d > 0) now = 0; loop.start(); };
  function pointsTab() {
    swap(main, map.box, clock.el); swap(side, h('div', { class: 'btn-row' }, button('From noise to shape', () => run(-1), 'primary'), button('Add noise', () => run(1))), say,
      segmented({ label: 'Shape', show: true, value: shape, options: [['heart', 'Heart'], ['moons', 'Two moons'], ['letter', 'Letter M']], onchange: (v) => { shape = v; reset(); } }).el, slider({ label: 'Blur around each example', min: 0, max: 0.2, step: 0.01, value: blur, format: (v) => (v === 0 ? 'none' : num(v, 2)), oninput: (v) => { blur = v; reset(); } }).el,
      h('p', {}, 'Sixty examples define the shape. For points in a plane the best guess can be calculated exactly, by asking which examples explain a noisy point well.'), h('p', { class: 'fine' }, 'A picture with a million dots is one point in a space with a million directions. There nobody can calculate the guess, so a network has to learn it.')); reset();
  }

  /* 2. Digits */
  let digit = 7, steps = 20, guide = 2, x, before, at = 0, round = 11, plan = null; const big = [0, 1].map(() => h('canvas', { class: 'painted', role: 'img' })), film = h('div', { class: 'film' }), told = h('p', { class: 'status', role: 'status' }), measured = h('div', { class: 'matrix-wrap' });
  const row = (g, n) => facts.rows.find((r) => r.guide === g && r.steps === n);
  function table() {
    const line = (name, r, on) => h('tr', { class: on ? 'right' : '' }, h('th', { scope: 'row' }, name), h('td', { style: { '--share': `${Math.round(50 * r.right)}%` } }, `${Math.round(100 * r.right)}%`), h('td', {}, num(r.variety, 1)), h('td', {}, num(r.distance, 1)));
    swap(measured, h('table', { class: 'chance' }, h('caption', {}, 'Measured on 1,000 digits for each setting'), h('thead', {}, h('tr', {}, h('th', {}, h('span', { class: 'sr' }, 'Setting')), ['Readable', 'Variety', 'Distance'].map((c) => h('th', { scope: 'col' }, c)))), h('tbody', {}, [0, 1, 2, 4, 8].map((g) => line(`guidance ${g}`, row(g, 25), g === guide)), [2, 5, 10, 50].map((n) => line(`${n} steps`, row(2, n))), line('real digits', facts.real))));
  }
  function begin() { busy += 1; const mine = busy, S = facts.side; x = noiseOf(S * S, round); at = 0; swap(film); big.forEach((c) => putPicture(c, x, S)); big[0].setAttribute('aria-label', 'The noisy picture'); big[1].setAttribute('aria-label', `The guess of the finished ${guide ? digit : 'digit'}`); told.textContent = guide === 0 ? 'It starts with pure noise and is not told which digit you want.' : `It starts with pure noise and looks for a ${digit} in it.`; plan = setTimeout(() => next(mine), 60); }
  function next(mine) {
    if (mine !== busy) return; const S = facts.side, r = paintStep(net, x, digit, 1 - at / steps, 1 - (at + 1) / steps, guide, facts.nobody); before = x; x = r.x; at += 1; putPicture(big[0], at === steps ? x : before, S); putPicture(big[1], r.clean, S);
    if (at === 1 || at === steps || Math.floor((7 * at) / steps) !== Math.floor((7 * (at - 1)) / steps)) film.append(h('figure', {}, [before, r.clean].map((v) => { const c = h('canvas', { class: 'painted', width: S, height: S, 'aria-hidden': 'true' }); putPicture(c, v, S); return c; }), h('figcaption', {}, String(at))));
    if (at < steps) plan = setTimeout(() => next(mine), 16);
    else { told.textContent = guide === 0 ? 'Done. Without guidance it paints any digit it likes, sometimes only something like a digit.' : guide >= 6 ? 'Done. Strong guidance makes the digit very clear, and all pictures of it more alike.' : steps <= 3 ? 'Done, in very few steps. Each step has to guess too far, and the picture stays vague.' : `Done: a ${digit} that nobody has ever written.`; labMilestone('noise:digit') && toast('Out of nothing', 'Your device has just painted a digit out of pure noise.'); }
  }
  sc.add(() => { busy += 1; clearTimeout(plan); });
  async function digitTab() {
    loop.stop(); swap(main, h('p', { class: 'boot' }, 'Loading a painter with 243,265 numbers …')); swap(side);
    if (!net) { const [f, b] = await Promise.all([fetch('assets/data/noise.json').then((r) => r.json()), fetch('assets/data/noise.bin').then((r) => r.arrayBuffer())]); facts = f; net = painter(readWeights(b, f.layout), f); big.forEach((c) => { c.width = f.side; c.height = f.side; }); }
    const again = (fn) => (v) => { fn(v); clearTimeout(plan); table(); begin(); };
    swap(main, h('div', { class: 'painting' }, [['The picture now', big[0]], ['What the network thinks is behind it', big[1]]].map(([name, c]) => h('figure', {}, h('figcaption', { class: 'pixel-name' }, name), c))), h('p', { class: 'pixel-name' }, 'The same two pictures at some of the steps'), film);
    swap(side, h('div', { class: 'btn-row' }, button('Paint another one', () => { round += 1; clearTimeout(plan); begin(); }, 'primary')), told, h('div', { class: 'ten' }, segmented({ label: 'Digit', show: true, value: String(digit), options: [...'0123456789'].map((d) => [d, d]), onchange: again((v) => { digit = Number(v); }) }).el),
      slider({ label: 'Steps', min: 2, max: 50, step: 1, value: steps, format: String, oninput: again((v) => { steps = v; }) }).el, slider({ label: 'Guidance', min: 0, max: 8, step: 1, value: guide, format: String, oninput: again((v) => { guide = v; }) }).el, measured, h('p', { class: 'fine' }, `Readable: a second network recognises the wanted digit (it reads ${num(100 * facts.judge, 1)}% of real ones). Variety: how different pictures of the same digit are. Distance: how far the painted digits are from the real ones as a whole, smaller is better.`)); table(); begin();
  }
  const open = async (v) => { busy += 1; clearTimeout(plan); loop.stop(); await (v === 'points' ? pointsTab() : digitTab()); };
  await open(tab);
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'Part', options: [['points', 'Points'], ['digits', 'Digits']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
