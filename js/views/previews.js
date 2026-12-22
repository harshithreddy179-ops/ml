// Small drawings for the laboratory list, computed from the same data and code the laboratories use.
import { s } from '../dom.js';
import { REGRESSION_SETS, classPoints, mangoes } from '../algorithms/datasets.js';
import { solve } from '../algorithms/linear-regression.js';
import { CURVES, descend } from '../algorithms/gradient-descent.js';
import { HILLS, METHODS, begin } from '../algorithms/optimizers.js';
import { DISTRIBUTIONS, interval } from '../algorithms/statistics.js';
import { rng, gaussian } from '../algorithms/random.js';
import { arrow } from '../visualizations/kit.js';
import { search } from '../algorithms/threshold.js';

const W = 320, H = 190;
const frame = (...kids) => s('svg', { class: 'preview', viewBox: `0 0 ${W} ${H}`, 'aria-hidden': 'true' }, kids);
const cross = (x, y, r = 4) => s('path', { class: 'x-mark', d: `M${x - r} ${y - r}l${2 * r} ${2 * r}m0 ${-2 * r}l${-2 * r} ${2 * r}` });

const grid = () => s('g', { class: 'axes' }, Array.from({ length: 9 }, (_, i) => s('line', { x1: i * 40, x2: i * 40, y1: 0, y2: H })), Array.from({ length: 5 }, (_, i) => s('line', { y1: 15 + i * 40, y2: 15 + i * 40, x1: 0, x2: W })));
const cells = (rows, cols, on, x = 52, y = 23, size = 36) => Array.from({ length: rows * cols }, (_, i) => { const r = Math.floor(i / cols), c = i % cols; return s('rect', { class: on(r, c) ? 'px-a' : 'px-line', x: x + c * size, y: y + r * size, width: size - 2, height: size - 2 }); });

const DRAW = {
  regression() {
    const points = REGRESSION_SETS.trend.make(), l = solve(points);
    const x = (v) => 16 + v * 28.8, y = (v) => H - 14 - v * 1.6;
    return frame(points.map(([a, b]) => s('line', { class: 'residual', x1: x(a), x2: x(a), y1: y(b), y2: y(l.w * a + l.b) })), s('line', { class: 'fit-line', x1: x(0), y1: y(l.b), x2: x(10), y2: y(l.b + 10 * l.w) }), points.map(([a, b]) => s('circle', { class: 'p-dot', cx: x(a), cy: y(b), r: 5 })));
  },
  boundary() {
    const points = classPoints('clouds', 11, 70, 3.36);
    return frame(s('path', { class: 'side-raw', d: `M0 0H196L112 ${H}H0Z` }), s('path', { class: 'side-ripe', d: `M196 0H${W}V${H}H112Z` }),
      points.map((p) => { const x = W / 2 + (p.x * H) / 2, y = H / 2 - (p.y * H) / 2; return p.label ? cross(x, y, 3.6) : s('circle', { class: 'o-mark', cx: x, cy: y, r: 4 }); }), s('path', { class: 'ink-line', d: `M196 0L112 ${H}` }));
  },
  digits() {
    const rows = ['01111100', '01000110', '00000110', '00001100', '00011000', '00110000', '01100000', '01111111'];
    return frame(s('rect', { class: 'solid', width: W, height: H }), rows.flatMap((r, y) => [...r].map((v, x) => s('rect', { x: 74 + x * 21.5, y: 10 + y * 21.5, width: 19.5, height: 19.5, class: v === '1' ? 'px-on' : 'px-off' }))));
  },
  descent() {
    const c = CURVES.valleys, x = (v) => W / 2 + v * 38, y = (v) => H - 12 - v * 26;
    let d = ''; for (let i = 0; i <= 80; i += 1) { const v = -4 + i / 10; d += `${i ? 'L' : 'M'}${x(v)} ${y(c.f(v)).toFixed(1)}`; }
    let v = 3.5; const seen = [v]; for (let i = 0; i < 6; i += 1) { v = descend(c, v, 0.12); seen.push(v); }
    return frame(s('path', { class: 'ground', d: `${d}V${H}H${x(-4)}Z` }), s('path', { class: 'curve', d }), seen.map((q, i) => s('circle', { class: i === seen.length - 1 ? 'p-dot' : 'was', cx: x(q), cy: y(c.f(q)), r: i === seen.length - 1 ? 8 : 4 })));
  },
  threshold() {
    const ex = mangoes(4, 16), result = search(ex), x = (v) => 14 + v * 29.2, most = Math.max(...result.tried.map((t) => t.wrong)), y = (v) => H - 14 - (v / most) * 78;
    const cut = x(result.best.cut);
    return frame(s('rect', { class: 'side-raw', x: 0, y: 0, width: cut, height: 74 }), s('rect', { class: 'side-ripe', x: cut, y: 0, width: W - cut, height: 74 }),
      ex.map((e, i) => (e.label ? cross(x(e.x), 22 + (i % 3) * 16, 4.5) : s('circle', { class: 'o-mark', cx: x(e.x), cy: 22 + (i % 3) * 16, r: 5 }))),
      s('polyline', { class: 'curve', points: result.tried.map((t) => `${x(t.cut)},${y(t.wrong)}`).join(' ') }), s('path', { class: 'ink-line', d: `M${cut} 0V${H}` }));
  },
  sorter: () => frame([['12.4', 'raw'], ['spam?', 'ripe'], ['● ● ●', 'raw'], ['if x > 5', 'ripe']].map(([t, c], i) => [s('rect', { class: `side-${c}`, x: 24 + (i % 2) * 140, y: 24 + (i >> 1) * 74, width: 132, height: 66 }), s('text', { class: 'big-text', x: 90 + (i % 2) * 140, y: 64 + (i >> 1) * 74, 'text-anchor': 'middle' }, t)])),
  tracer: () => frame(['a = [1, 2]', 'b = a', 'b.append(3)'].map((t, i) => [i === 2 && s('rect', { class: 'side-ripe', x: 14, y: 28 + i * 32, width: 128, height: 28 }), s('text', { class: 'mono-text', x: 22, y: 47 + i * 32 }, t)]), ['a', 'b'].map((t, i) => [s('text', { class: 'mono-text', x: 176, y: 58 + i * 62 }, t), arrow(192, 53 + i * 62, 222, 80 + i * 8, 'a')]), [1, 2, 3].map((v, i) => [s('rect', { class: 'px-line', x: 228 + i * 27, y: 70, width: 27, height: 30 }), s('text', { class: 'mono-text', x: 241 + i * 27, y: 90, 'text-anchor': 'middle' }, v)])),
  slicer: () => frame(cells(4, 6, (r, c) => r >= 1 && r < 3 && c >= 2 && c < 5)),
  shapes: () => frame(cells(3, 4, () => true, 14, 40, 28), s('text', { class: 'big-text', x: 150, y: 90, 'text-anchor': 'middle' }, '+'), cells(3, 4, (r) => r === 0, 176, 40, 28)),
  cleaner: () => frame([['pune', '23'], ['Delhi ', 'n/a'], ['PUNE', '290'], ['delhi', '31']].map((row, r) => row.map((t, c) => [s('rect', { class: (r === 1 && c) || (r === 2 && c) ? 'side-ripe' : 'px-line', x: 40 + c * 120, y: 22 + r * 37, width: 120, height: 37 }), s('text', { class: 'mono-text', x: 52 + c * 120, y: 46 + r * 37 }, t)]))),
  explorer() { // the reversal in the penguin data, drawn as three small clouds from a fixed seed
    const r = rng(6), g = [[80, 70], [160, 128], [236, 62]];
    return frame(g.map(([cx, cy], k) => Array.from({ length: 16 }, () => { const t = gaussian(r) * 20, x = cx + t + gaussian(r) * 5, y = cy - t * 0.6 + gaussian(r) * 8; return k === 1 ? cross(x, y, 3.5) : k ? s('rect', { class: 'mark g2', x: x - 3.5, y: y - 3.5, width: 7, height: 7 }) : s('circle', { class: 'o-mark', cx: x, cy: y, r: 3.6 }); })));
  },
  vectors: () => frame(grid(), s('line', { class: 'shadow', x1: 70, y1: 150, x2: 205, y2: 105 }), s('line', { class: 'drop', x1: 175, y1: 38, x2: 205, y2: 105 }), arrow(70, 150, 175, 38, 'a'), arrow(70, 150, 272, 83, 'b')),
  matrix() { const at = (x, y) => [160 + 34 * (x + 0.7 * y), 95 - 34 * (0.25 * x + 0.9 * y)], k = [-4, -3, -2, -1, 0, 1, 2, 3, 4], line = (a, b) => s('line', { class: 'moved', x1: a[0], y1: a[1], x2: b[0], y2: b[1] }); return frame(k.map((v) => [line(at(v, -4), at(v, 4)), line(at(-4, v), at(4, v))]), arrow(...at(0, 0), ...at(1.6, 0), 'a'), arrow(...at(0, 0), ...at(0, 1.6), 'b')); },
  slope() { const f = (v) => 170 - v * v * 0.0022, x = (v) => 30 + v; let d = ''; for (let v = 0; v <= 260; v += 5) d += `${v ? 'L' : 'M'}${x(v)} ${f(v)}`; const p = 80, q = 170, m = (f(q) - f(p)) / (q - p); return frame(s('path', { class: 'curve', d }), s('line', { class: 'tangent', x1: x(0), y1: f(p) - m * p, x2: x(250), y2: f(p) + m * (250 - p) }), [p, q].map((v) => s('circle', { class: 'p-dot', cx: x(v), cy: f(v), r: 6 }))); },
  hills() { let st = begin([-3.6, 1.6]), path = []; const x = (v) => 160 + v * 38, y = (v) => 95 - v * 44; for (let i = 0; i < 26; i += 1) { path.push(`${x(st.at[0]).toFixed(1)},${y(st.at[1]).toFixed(1)}`); st = METHODS.plain.step(st, HILLS.valley.g(...st.at), 0.19); } return frame([0.3, 1.2, 3, 6, 11, 18].map((l) => s('ellipse', { class: 'level', cx: 160, cy: 95, rx: Math.sqrt(2 * l / 0.6) * 38, ry: Math.sqrt(2 * l / 9) * 44 })), s('polyline', { class: 'walk plain', points: path.join(' ') })); },
  bayes: () => frame(Array.from({ length: 200 }, (_, i) => s('rect', { class: i < 2 ? 'px-a' : i < 22 ? 'px-b' : 'px-none', x: 20 + (i % 20) * 14, y: 24 + Math.floor(i / 20) * 14, width: 12, height: 12 }))),
  distributions() { const y = (v) => 168 - v * 340, p = DISTRIBUTIONS.normal.p; let d = ''; for (let i = 0; i <= 80; i += 1) { const v = -4 + i / 10; d += `${i ? 'L' : 'M'}${(160 + v * 36).toFixed(1)} ${y(p(v, 0, 1)).toFixed(1)}`; } const r = rng(3), c = Array(20).fill(0); for (let i = 0; i < 500; i += 1) { const k = Math.floor((gaussian(r) + 4) / 0.4); if (k >= 0 && k < 20) c[k] += 1; } return frame(c.map((n, i) => s('rect', { class: 'bar g0', x: 16 + i * 14.4 + 1, width: 12.4, y: y(n / 500 / 0.4), height: 168 - y(n / 500 / 0.4) })), s('path', { class: 'curve', d })); },
  intervals() { const r = rng(5); return frame(s('path', { class: 'ink-line', d: `M160 0V${H}` }), Array.from({ length: 17 }, (_, i) => { const x = Array.from({ length: 10 }, () => gaussian(r)), q = interval(x), hit = q.low < 0 && q.high > 0; return s('line', { class: hit ? 'ci' : 'ci miss', x1: 160 + q.low * 90, x2: 160 + q.high * 90, y1: 14 + i * 10, y2: 14 + i * 10 }); })); },
};
export const preview = (id) => DRAW[id]();
