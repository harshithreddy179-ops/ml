// A landscape seen from above. Drop a walker anywhere and compare ways of going down.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { HILLS, METHODS, begin } from '../algorithms/optimizers.js';
import { scope, readouts, segmented, slider, button, board, handle, arrow, layout, linear, axes, num, rush } from './kit.js';

const LIM = 4;
export default function hills({ hill = 'valley', compare = true } = {}) {
  const sc = scope();
  let kind = hill, land = HILLS[kind], at = [...land.start], rate = 0.1, method = 'plain', runs = {}, state = null, random = rng(1), wait = 0, sx = linear(-LIM, LIM, 0, 1), sy = sx, slices = !compare;
  const PAD = { l: 30, r: 10, t: 24, b: 36 };
  const put = (v) => { stop(); at = v.map((q) => Math.round(Math.max(-LIM, Math.min(LIM, q)) * 50) / 50); runs = {}; state = null; draw(); };
  const grip = handle(sc, { label: 'Position', move: (x, y) => put([sx.invert(x), sy.invert(y)]), nudge: (dx, dy) => put([at[0] + dx * 0.1, at[1] + dy * 0.1]) });
  let rings = null; // contour paths are expensive, so they are kept until the size or landscape changes
  const plan = board(sc, { label: 'Contour map of a landscape with two parameters', height: 420, over: [grip.node], draw(layer, w, hgt) {
    sx = linear(-LIM, LIM, PAD.l, w - PAD.r); sy = linear(-LIM, LIM, hgt - PAD.b, PAD.t);
    if (rings?.key !== `${kind}${w}x${hgt}`) rings = { key: `${kind}${w}x${hgt}`, paths: land.levels.map((l) => contour(land.f, l, sx, sy)) };
    const g = land.g(...at), size = Math.hypot(...g), k = Math.min(1, 1.6 / (size || 1)), id = 'hill-clip';
    add(layer, [s('clipPath', { id }, s('rect', { x: PAD.l, y: PAD.t, width: w - PAD.l - PAD.r, height: hgt - PAD.t - PAD.b })),
      axes({ x: sx, y: sy, w, hgt, pad: PAD, xTicks: [-4, -2, 0, 2, 4], yTicks: [-4, -2, 0, 2, 4], xLabel: 'θ₁', yLabel: 'θ₂' }),
      s('g', { 'clip-path': `url(#${id})` }, rings.paths.map((d, i) => s('path', { class: 'level', d, 'stroke-opacity': 0.25 + (0.6 * i) / rings.paths.length })),
        land.end.map(([x, y]) => s('path', { class: 'target', d: `M${sx(x) - 6} ${sy(y)}h12M${sx(x)} ${sy(y) - 6}v12` })),
        slices && [s('path', { class: 'part', d: `M${sx(at[0])} ${sy(at[1])}H${sx(at[0] + g[0] * k)}` }), s('path', { class: 'part', d: `M${sx(at[0] + g[0] * k)} ${sy(at[1])}V${sy(at[1] + g[1] * k)}` })],
        Object.entries(runs).map(([m, p]) => s('polyline', { class: `walk ${m}`, points: p.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' ') })),
        !state && size > 0.01 && [arrow(sx(at[0]), sy(at[1]), sx(at[0] + g[0] * k), sy(at[1] + g[1] * k), 'b'), arrow(sx(at[0]), sy(at[1]), sx(at[0] - g[0] * k), sy(at[1] - g[1] * k), 'c')])]);
    grip.put(sx(at[0]), sy(at[1]), `Position ${num(at[0])}, ${num(at[1])}. Arrow keys move it.`);
  } });
  grip.wire(plan.box);
  const reads = readouts({ f: ['Height (loss)', 'lead'], gx: ['∂L/∂θ₁'], gy: ['∂L/∂θ₂'], size: ['Steepness'], steps: ['Steps'] });
  const say = h('p', { class: 'status', role: 'status' }), key = h('p', { class: 'key' });
  const run = button('Walk', () => (loop.running ? stop() : go()), 'primary');
  let origin = at;
  function go() { origin = state ? origin : [...at]; state = begin(origin); random = rng(4); runs[method] = [[...origin]]; at = [...origin]; run.textContent = 'Pause'; if (!rush(tick, 300)) loop.start(); draw(); }
  function stop() { loop.stop(); run.textContent = 'Walk'; }
  function tick() {
    state = METHODS[method].step(state, land.g(...state.at), rate, random);
    at = [...state.at]; runs[method].push(at);
    const n = runs[method].length - 1, g = Math.hypot(...land.g(...at)), gone = at.some((v) => !Number.isFinite(v) || Math.abs(v) > 30);
    let more = true;
    if (gone) { more = false; at = [...origin]; say.textContent = `${METHODS[method].name}: it flew off the map after ${n} steps. The steep direction could not take a step this large.`; }
    else if (g < 0.03 && method !== 'noisy' && Math.hypot(...(state.v || [0, 0])) < 0.3) { more = false; say.textContent = `${METHODS[method].name}: arrived after ${n} steps.${Object.keys(runs).length < 2 ? ' Now choose another method and walk again from the same place.' : ''}`; if (Object.keys(runs).length >= 3 && labMilestone('hills:race')) toast('Three ways down', 'You compared three optimizers from one start.'); }
    else if (n >= 300 || (method === 'noisy' && n >= 120)) { more = false; say.textContent = method === 'noisy' ? 'Stochastic: it wanders around the bottom and never quite rests, because each step uses a noisy estimate of the slope. Shrinking the learning rate over time settles it.' : `${METHODS[method].name}: still walking after ${n} steps.`; }
    if (!more) { loop.stop(); run.textContent = 'Walk'; }
    draw(); return more;
  }
  const loop = sc.loop(plan.box, () => { wait += 1; return wait % 4 ? true : tick(); });
  function draw() {
    plan.redraw();
    const g = land.g(...at);
    reads.set({ f: num(land.f(...at)), gx: num(g[0]), gy: num(g[1]), size: num(Math.hypot(...g)), steps: String(state ? runs[method].length - 1 : 0) });
    key.replaceChildren(...Object.keys(runs).map((m) => h('span', { class: `w-${m}` }, `— ${METHODS[m].name}`)));
  }
  const HELP = { bowl: 'Every direction is equally steep, so the way down points straight at the bottom.', valley: 'One direction is fifteen times as steep as the other. The downhill arrow points across the valley, not along it.', saddle: 'A mountain pass: down in one direction, up in the other. The slope there is zero, yet it is not a minimum.' };
  const reset = () => { stop(); runs = {}; state = null; at = [...land.start]; say.textContent = slices ? 'Drag the point. Orange points uphill, which is the gradient. Green points straight down. The thin legs are the two partial derivatives.' : HELP[kind]; draw(); };
  const lands = segmented({ label: 'Landscape', value: kind, options: Object.entries(HILLS).map(([k, v]) => [k, v.name]), onchange: (k) => { kind = k; land = HILLS[k]; reset(); if (slices) say.textContent = HELP[k]; } });
  const methods = segmented({ label: 'Method', value: method, options: Object.entries(METHODS).map(([k, v]) => [k, v.name]), onchange: (k) => { stop(); method = k; if (state) at = [...origin]; draw(); } });
  const rates = slider({ label: 'Learning rate', min: 0.005, max: 0.6, log: true, value: rate, format: (v) => v.toFixed(3), oninput: (v) => { rate = v; } });
  reset();
  return { el: layout([plan.box, key], reads.el, say, compare && h('div', { class: 'btn-row' }, run, button('Reset', reset, 'quiet')), compare && methods.el, compare && rates.el, lands.el), destroy: sc.destroy };
}
/** Marching squares: the curve where f equals `level`, as one path. */
function contour(f, level, sx, sy) {
  const n = 90, at = (i) => -LIM + (2 * LIM * i) / n, grid = Array.from({ length: n + 1 }, (_, j) => Array.from({ length: n + 1 }, (__, i) => f(at(i), at(j)) - level));
  let d = '';
  for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) {
    const q = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]], v = q.map(([a, b]) => grid[b][a]), cut = [];
    for (let k = 0; k < 4; k += 1) { const m = (k + 1) % 4; if (v[k] > 0 !== v[m] > 0) { const t = v[k] / (v[k] - v[m]); cut.push([at(q[k][0]) + t * (at(q[m][0]) - at(q[k][0])), at(q[k][1]) + t * (at(q[m][1]) - at(q[k][1]))]); } }
    for (let k = 0; k + 1 < cut.length; k += 2) d += `M${sx(cut[k][0]).toFixed(1)} ${sy(cut[k][1]).toFixed(1)}L${sx(cut[k + 1][0]).toFixed(1)} ${sy(cut[k + 1][1]).toFixed(1)}`;
  }
  return d;
}
