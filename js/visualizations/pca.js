// Find the direction that keeps the most spread, then use the same idea to rebuild handwriting from a few numbers.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { pca as fit, project, rebuild } from '../algorithms/components.js';
import { unpack } from '../algorithms/digits.js';
import { scope, slider, segmented, readouts, button, board, handle, layout, linear, axes, css, num, rush } from './kit.js';
import { stamp } from './boundary.js';

const CLOUDS = { tilt: ['Tilted cloud', 2, 0.55, 0.6], round: ['Round cloud', 1.2, 1.15, 0.3], thin: ['Nearly a line', 2.1, 0.12, -0.45] };
function cloud(kind) { const [, a, b, t] = CLOUDS[kind], r = rng(12); return Array.from({ length: 70 }, () => { const u = a * gaussian(r), v = b * gaussian(r); return [u * Math.cos(t) - v * Math.sin(t), u * Math.sin(t) + v * Math.cos(t)]; }); }

function direction(sc) {
  let kind = 'tilt', X = cloud(kind), model = fit(X), turn = 1.9, sx = linear(-6, 6, 0, 1), sy = sx;
  const set = (x, y) => { turn = Math.atan2(y - model.mean[1], x - model.mean[0]); draw(); };
  const grip = handle(sc, { label: 'Direction', move: (x, y) => set(sx.invert(x), sy.invert(y)), nudge: (dx, dy) => { turn += (dy || dx) * 0.03; draw(); } });
  const spread = (t) => { const c = Math.cos(t), q = Math.sin(t); return X.reduce((m, p) => m + ((p[0] - model.mean[0]) * c + (p[1] - model.mean[1]) * q) ** 2, 0) / X.length; };
  const map = board(sc, { label: 'A cloud of points and their shadows on a line', height: 420, over: [grip.node], draw(layer, w, hgt) {
    const u = Math.min((w - 20) / 11, (hgt - 20) / 9); sx = linear(-1, 1, w / 2 - u, w / 2 + u); sy = linear(-1, 1, hgt / 2 + u, hgt / 2 - u);
    const c = Math.cos(turn), q = Math.sin(turn), [mx, my] = model.mean, far = 9, id = 'pca-clip';
    add(layer, [s('clipPath', { id }, s('rect', { x: 0, y: 0, width: w, height: hgt })), s('line', { 'clip-path': `url(#${id})`, class: 'line-c', x1: sx(mx - far * c), y1: sy(my - far * q), x2: sx(mx + far * c), y2: sy(my + far * q), 'stroke-opacity': 0.7 }), X.map((p) => { const t = (p[0] - mx) * c + (p[1] - my) * q; return s('line', { class: 'residual', x1: sx(p[0]), y1: sy(p[1]), x2: sx(mx + t * c), y2: sy(my + t * q), 'stroke-opacity': 0.55 }); }), X.map((p) => s('circle', { class: 'mark g0', cx: sx(p[0]), cy: sy(p[1]), r: 4.2 })), X.map((p) => { const t = (p[0] - mx) * c + (p[1] - my) * q; return s('circle', { class: 'mark g2', cx: sx(mx + t * c), cy: sy(my + t * q), r: 3.6 }); })]);
    const r = 3.4; grip.put(sx(mx + r * c), sy(my + r * q), `Direction ${Math.round((turn * 180) / Math.PI)} degrees. Arrow keys turn it.`);
  } });
  grip.wire(map.box);
  const reads = readouts({ keep: ['Spread kept', 'lead'], lost: ['Spread lost'], best: ['Most that one line can keep'] }), say = h('p', { class: 'status', role: 'status' });
  let hand = false; sc.on(grip.node, 'pointerdown', () => { hand = true; loop.stop(); }); sc.on(grip.node, 'keydown', () => { hand = true; });
  function draw() {
    map.redraw(); const total = model.parts[0].value + model.parts[1].value, k = spread(turn) / total, b = model.share[0];
    reads.set({ keep: `${Math.round(100 * k)}%`, lost: `${Math.round(100 * (1 - k))}%`, best: `${Math.round(100 * b)}%` });
    say.textContent = b - k < 0.004 ? 'This is the first principal component: no other line keeps more of the spread, and no other line has shorter orange gaps.' : 'Turn the line. The green shadows spread out as the orange gaps get shorter. The two always change together, because their squares add up to a fixed total.';
    if (hand && b - k < 0.004 && b > 0.6 && labMilestone('pca:found')) toast('First component', 'You found it by hand.');
  }
  const loop = sc.loop(map.box, () => tick());
  const tick = () => { const v = model.parts[0].vector; let goal = Math.atan2(v[1], v[0]); goal += Math.PI * Math.round((turn - goal) / Math.PI); turn += (goal - turn) * 0.12; if (Math.abs(goal - turn) < 0.002) { turn = goal; draw(); return false; } draw(); return true; };
  const kinds = segmented({ show: true, label: 'Data', value: kind, options: Object.entries(CLOUDS).map(([k, v]) => [k, v[0]]), onchange: (k) => { kind = k; X = cloud(k); model = fit(X); draw(); } });
  draw();
  return layout([map.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● Points'), h('span', { class: 'k2' }, '● Their shadows on the line'), h('span', { class: 'k1' }, '— What is lost'))], reads.el, say, h('div', { class: 'btn-row' }, button('Find the best line', () => { hand = false; if (!rush(tick)) loop.start(); }, 'primary')), kinds.el);
}

async function writing(sc) {
  const data = await fetch(new URL('../../assets/data/digits.json', import.meta.url)).then((r) => r.json());
  const X = data.test.map((t) => [...unpack(t)]), model = fit(X); let k = 8, seed = 0;
  const pairs = h('div', { class: 'digit-pairs' }), parts = h('div', { class: 'digit-pairs' }), total = (n) => model.share.slice(0, n).reduce((a, b) => a + b, 0);
  const chart = board(sc, { label: 'Share of the spread kept by the first components', height: 200, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 46, r: 12, t: 26, b: 36 }, x = linear(0, 64, pad.l, w - pad.r), y = linear(0, 1, hgt - pad.b, pad.t); let d = `M${x(0)} ${y(0)}`; for (let i = 1; i <= 64; i += 1) d += `L${x(i).toFixed(1)} ${y(total(i)).toFixed(1)}`;
    add(layer, [axes({ x, y, w, hgt, pad, xTicks: [0, 16, 32, 48, 64], yTicks: [0, 0.5, 1], fy: (v) => `${100 * v}%`, xLabel: 'Numbers kept per image', yLabel: 'Spread kept' }), s('path', { class: 'line-a', d }), s('circle', { class: 'mark g5', cx: x(k), cy: y(total(k)), r: 7 })]);
  } });
  const reads = readouts({ keep: ['Spread kept', 'lead'], n: ['Numbers per image'], err: ['Average error per pixel'] }), say = h('p', { class: 'status', role: 'status' });
  const cv = (px) => { const c = h('canvas', { 'aria-hidden': 'true' }); stamp(c, px.map((v) => Math.min(1, Math.max(0, v))), css(pairs, '--ink') || '#0c1430'); return c; };
  function draw() {
    const pick = []; chart.redraw(); // six different digits
    for (let i = seed * 11; pick.length < 6; i += 1) if (!pick.some((j) => data.labels[j] === data.labels[i % X.length])) pick.push(i % X.length);
    pairs.replaceChildren(...pick.map((i) => h('figure', {}, cv(X[i]), cv(rebuild(model, project(model, X[i], k))), h('figcaption', {}, `A ${data.labels[i]}: original, then rebuilt`))));
    const e = X.reduce((t, x) => { const r = rebuild(model, project(model, x, k)); return t + r.reduce((q, v, j) => q + Math.abs(v - x[j]), 0) / 64; }, 0) / X.length;
    reads.set({ keep: `${Math.round(100 * total(k))}%`, n: `${k} of 64`, err: num(e, 3) });
    say.textContent = k === 0 ? 'With no numbers at all, every digit becomes the average digit.' : k < 6 ? 'A few numbers already carry the broad shape, but similar digits are confused.' : k < 24 ? 'Most digits can be read, from far fewer than 64 numbers. That is compression, and it came from the data alone.' : k < 64 ? 'Hard to tell from the original. The remaining directions hold little more than the shake of the hand.' : 'All 64 directions kept: nothing is lost. It is only a rotation.';
  }
  const dial = slider({ label: 'Components kept', min: 0, max: 64, step: 1, value: k, format: (v) => String(v), oninput: (v) => { k = v; draw(); } });
  setTimeout(draw); sc.on(document, 'themechange', draw);
  return layout([pairs, chart.box, parts], reads.el, say, dial.el, h('div', { class: 'btn-row' }, button('Other digits', () => { seed += 1; draw(); })));
}

export default function pca({ mode = 'line', both = true } = {}) {
  const host = h('div'); let sc = scope(), on = mode;
  async function show(m) { sc.destroy(); sc = scope(); on = m; const mine = sc; host.setAttribute('aria-busy', 'true'); let el; try { el = m === 'line' ? direction(mine) : await writing(mine); } catch { el = h('p', {}, 'The handwriting could not be loaded. Check your connection and choose this view again.'); } if (mine !== sc) return; host.removeAttribute('aria-busy'); host.replaceChildren(el); }
  const views = segmented({ label: 'View', value: mode, options: [['line', 'Find the direction'], ['digits', 'Rebuild handwriting']], onchange: show });
  show(on);
  return { el: h('div', { class: 'stack' }, both && views.el, host), destroy: () => sc.destroy() };
}
