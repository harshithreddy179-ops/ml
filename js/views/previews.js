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
import { shapePoints, groupPoints } from '../algorithms/datasets.js';
import { knn } from '../algorithms/classifiers.js';
import { growTree, boost, boosted } from '../algorithms/tree.js';
import { bestOf, dbscan, merge } from '../algorithms/clusters.js';
import { ridge, curveAt } from '../algorithms/polynomial.js';
import { glyph } from '../visualizations/plane.js';
import { LANDS } from '../algorithms/search.js';
import { platt } from '../algorithms/calibration.js';
import { holtWinters } from '../algorithms/series.js';
import { NETWORKS } from './previews-networks.js';
import { LANGUAGE } from './previews-language.js';
import { PRODUCTION } from './previews-production.js';

const MORE = { ...NETWORKS, ...LANGUAGE, ...PRODUCTION };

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
  classifiers() { const p = shapePoints('moons', 5, 60), f = knn(p, { k: 5 }), out = []; for (let j = 0; j < 12; j += 1) for (let i = 0; i < 20; i += 1) out.push(s('rect', { class: f((i + 0.5) / 2, 10 - (j + 0.5) / 1.2) > 0.5 ? 'side-ripe' : 'side-raw', x: i * 16, y: j * 16, width: 16, height: 16 })); return frame(out, p.map((q) => glyph(q.label, q.x * 32, H - q.y * 19, 3.4))); },
  tree() { const p = shapePoints('corners', 2, 70), t = growTree(p.map((q) => [q.x, q.y]), p.map((q) => q.label), { depth: 3 }), out = []; const walk = (n, b) => { if (!n.left) { out.push(s('rect', { class: `${n.says ? 'side-ripe' : 'side-raw'}`, x: b[0] * 32, y: H - b[3] * 19, width: (b[1] - b[0]) * 32, height: (b[3] - b[2]) * 19 })); return; } const i = n.feature * 2, l = [...b], r = [...b]; l[i + 1] = n.cut; r[i] = n.cut; walk(n.left, l); walk(n.right, r); out.push(s('path', { class: 'ink-line', d: n.feature ? `M${b[0] * 32} ${H - n.cut * 19}H${b[1] * 32}` : `M${n.cut * 32} ${H - b[2] * 19}V${H - b[3] * 19}` })); }; walk(t, [0, 10, 0, 10]); return frame(out, p.map((q) => glyph(q.label, q.x * 32, H - q.y * 19, 3.4))); },
  boosting() { const r = rng(4), p = Array.from({ length: 34 }, () => { const x = 10 * r(); return [x, 95 + 55 * Math.sin(0.8 * x) + 10 * gaussian(r)]; }), m = boost(p.map((q) => [q[0]]), p.map((q) => q[1]), { rounds: 12, rate: 0.4 }); let d = ''; for (let i = 0; i <= 160; i += 1) d += `${i ? 'L' : 'M'}${i * 2} ${boosted(m, [i / 16]).toFixed(1)}`; return frame(p.map((q) => s('circle', { class: 'p-dot', cx: q[0] * 32, cy: q[1], r: 4 })), s('path', { class: 'line-a', d })); },
  words: () => frame([['free', 62, 'b'], ['lunch', -70, 'a'], ['today', -18, 'a'], ['now', 40, 'b']].map(([w, v, c], i) => [s('text', { class: 'mono-text', x: 22, y: 45 + i * 38 }, w), s('rect', { class: `px-${c}`, x: 190 + Math.min(0, v), y: 31 + i * 38, width: Math.abs(v), height: 18 })]), s('path', { class: 'ink-line', d: 'M190 18V172' })),
  kmeans() { const p = groupPoints('three', 3, 90), m = bestOf(p, 3); return frame(p.map((q, i) => glyph(m.owner[i], q.x * 32, H - q.y * 19, 3.4)), m.centres.map((c) => s('circle', { class: 'p-dot', cx: c.x * 32, cy: H - c.y * 19, r: 8 }))); },
  density() { const p = groupPoints('moons', 6, 130, 8), m = dbscan(p, 0.7, 4); return frame(p.map((q, i) => glyph(m.owner[i], q.x * 32, H - q.y * 19, 3.6))); },
  dendro() { const p = groupPoints('three', 9, 14), joins = merge(p), n = p.length, order = (id) => (id < n ? [id] : [...order(joins[id - n].a), ...order(joins[id - n].b)]), x = new Map(order(joins.at(-1).id).map((id, i) => [id, 24 + i * 21])), y = new Map(p.map((_, i) => [i, 0])), k = 150 / joins.at(-1).d; return frame(joins.map((j) => { const a = x.get(j.a), b = x.get(j.b), d = `M${a} ${174 - y.get(j.a)}V${174 - j.d * k}H${b}V${174 - y.get(j.b)}`; x.set(j.id, (a + b) / 2); y.set(j.id, j.d * k); return s('path', { class: 'ink-line', d }); })); },
  pca() { const r = rng(12), c = Math.cos(0.45), q = Math.sin(0.45); return frame(s('path', { class: 'tangent', d: `M${160 - 170 * c} ${95 + 170 * q}L${160 + 170 * c} ${95 - 170 * q}` }), Array.from({ length: 34 }, () => { const u = 58 * gaussian(r), v = 20 * gaussian(r), at = [160 + u * c - v * q, 95 - u * q - v * c]; return [s('line', { class: 'residual', x1: at[0], y1: at[1], x2: 160 + u * c, y2: 95 - u * q }), s('circle', { class: 'mark g0', cx: at[0], cy: at[1], r: 4 })]; })); },
  embed() { const r = rng(8); return frame([[60, 50], [150, 38], [250, 56], [90, 130], [190, 112], [270, 140]].map(([x, y], k) => Array.from({ length: 9 }, () => s('text', { class: `glyph g${k % 4}`, x: x + 17 * gaussian(r), y: y + 12 * gaussian(r) }, String(k))))); },
  overfit() { const r = rng(12), p = Array.from({ length: 12 }, (_, i) => { const x = 0.4 + i * 0.83; return [x, 50 + 26 * Math.sin(0.72 * x) + 8 * gaussian(r)]; }), line = (deg) => { const w = ridge(p, deg, 0); let d = ''; for (let i = 0; i <= 160; i += 1) d += `${i ? 'L' : 'M'}${i * 2} ${(H - 10 - Math.max(-60, Math.min(200, curveAt(w, i / 16))) * 1.7).toFixed(1)}`; return d; }; return frame(s('path', { class: 'line-b', d: line(10) }), s('path', { class: 'line-a', d: line(3) }), p.map((q) => s('circle', { class: 'p-dot', cx: q[0] * 32, cy: H - 10 - q[1] * 1.7, r: 4.5 }))); },
  folds: () => frame(Array.from({ length: 25 }, (_, i) => s('rect', { class: i % 6 === 0 ? 'px-b' : 'px-none', x: 22 + (i % 5) * 56, y: 22 + Math.floor(i / 5) * 30, width: 52, height: 24 }))),
  cutoff() { const bell = (m) => { let d = `M0 150`; for (let x = 0; x <= 320; x += 5) d += `L${x} ${(150 - 105 * Math.exp(-(((x - m) / 48) ** 2) / 2)).toFixed(1)}`; return `${d}L320 150Z`; }; return frame(s('path', { class: 'side-raw', d: bell(110) }), s('path', { class: 'side-ripe', d: bell(210) }), s('path', { class: 'curve', d: bell(110).replace('Z', '') }), s('path', { class: 'curve', d: bell(210).replace('Z', '') }), s('path', { class: 'ink-line', d: 'M172 14V176' })); },
  shrink: () => frame([26, 48, 70].map((r) => s('ellipse', { class: 'level', cx: 226, cy: 62, rx: r * 1.15, ry: r * 0.8, transform: 'rotate(-20 226 62)' })), s('path', { class: 'side-raw', d: 'M110 65L160 115L110 165L60 115Z' }), s('path', { class: 'ink-line', d: 'M30 115H300M110 14V180' }), s('circle', { class: 'px-b', cx: 160, cy: 115, r: 7 })),
  tuning() { // the same nine tries on a grid and at random; only the dial from left to right matters
    const r = rng(14), hill = (x0) => { let d = ''; for (let i = 0; i <= 60; i += 1) d += `${i ? 'L' : 'M'}${(x0 + i * 2.1).toFixed(1)} ${(150 - 128 * LANDS.one.f(i / 60, 0.5)).toFixed(1)}`; return d; };
    const side = (x0, at) => [s('path', { class: 'curve', d: hill(x0) }), s('rect', { class: 'px-line', x: x0, y: 80, width: 126, height: 96 }), at.map(([x, y]) => [s('path', { class: 'part', d: `M${x0 + x * 126} ${80 + y * 96}V${150 - 128 * LANDS.one.f(x, 0.5)}` }), s('circle', { class: 'p-dot', cx: x0 + x * 126, cy: 80 + y * 96, r: 4 })])];
    return frame(side(22, Array.from({ length: 9 }, (_, i) => [((i % 3) + 0.5) / 3, (Math.floor(i / 3) + 0.5) / 3])), side(172, Array.from({ length: 9 }, () => [r(), 0.08 + 0.84 * r()])));
  },
  promises() { const x = (v) => 75 + v * 170, y = (v) => 180 - v * 170, f = platt([]), bent = (v) => 1 / (1 + Math.exp(-Math.log(v / (1 - v)) / 2.6)); let d = ''; for (let v = 0.03; v < 0.98; v += 0.02) d += `${d ? 'L' : 'M'}${x(f(v)).toFixed(1)} ${y(bent(v)).toFixed(1)}`; return frame(s('path', { class: 'part', d: `M${x(0)} ${y(0)}L${x(1)} ${y(1)}` }), [0.05, 0.2, 0.35, 0.65, 0.8, 0.95].map((v) => s('line', { class: 'residual', x1: x(v), x2: x(v), y1: y(v), y2: y(bent(v)) })), s('path', { class: 'curve', d }), [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95].map((v) => s('circle', { class: 'p-dot', cx: x(v), cy: y(bent(v)), r: 5 }))); },
  shuffle: () => frame([['size', 168], ['metro', 74], ['age', 41], ['door', 2]].map(([t, w], i) => [s('text', { class: 'mono-text', x: 20, y: 46 + i * 38 }, t), s('rect', { class: i === 0 ? 'px-b' : 'px-a', x: 84, y: 31 + i * 38, width: w, height: 20 })]), s('path', { class: 'ink-line', d: 'M84 18V174' })),
  credit: () => frame([[60, 0, 'none'], [60, 92, 'a'], [152, 58, 'a'], [168, 42, 'b'], [168, 84, 'a']].map(([x, w, c], i) => [i ? s('rect', { class: `px-${c}`, x, y: 18 + i * 32, width: w, height: 24 }) : s('rect', { class: 'px-none', x: 20, y: 18, width: 40, height: 24 }), i < 4 && s('path', { class: 'part', d: `M${[60, 152, 210, 168][i]} ${42 + i * 32}v8` })]), s('path', { class: 'ink-line', d: 'M252 146V182' })),
  seasons() { const line = (f, cls) => { let d = ''; for (let i = 0; i <= 140; i += 1) d += `${i ? 'L' : 'M'}${(20 + i * 2).toFixed(1)} ${f(i).toFixed(1)}`; return s('path', { class: cls, d }); }, wave = (i) => 10 * Math.sin(i * 0.42); return frame(line((i) => 72 - i * 0.32 - wave(i), 'line-a'), line((i) => 122 - i * 0.2, 'line-c'), line((i) => 158 - wave(i), 'line-b')); },
  backtest() { const r = rng(3), v = Array.from({ length: 60 }, (_, i) => 60 + i * 0.75 + 16 * Math.sin((i * Math.PI) / 6) + 4 * gaussian(r)), x = (i) => 12 + i * 5, y = (q) => 178 - q * 1.25, line = (list, from, cls) => s('path', { class: cls, d: list.map((q, i) => `${i ? 'L' : 'M'}${x(i + from)} ${y(q).toFixed(1)}`).join('') }); return frame([24, 36, 48].map((at) => [s('rect', { class: 'side-ripe', x: x(at), y: 12, width: 55, height: 166 }), line(holtWinters(v.slice(0, at), 12, [0.3, 0.05, 0.2], 12).ahead, at, 'line-b')]), line(v, 0, 'line-a')); },
  tastes() { const r = rng(7); return frame(Array.from({ length: 5 * 9 }, (_, i) => { const row = Math.floor(i / 9), col = i % 9, like = Math.sin(row * 2.2) * Math.cos(col * 1.9), v = Math.max(1, Math.min(5, Math.round(3.2 + 2 * like))); return [s('rect', { class: r() < 0.55 ? 'side-raw' : 'px-line', x: 20 + col * 31.5, y: 18 + row * 31.5, width: 29, height: 29 }), s('text', { class: 'mono-text', x: 34.5 + col * 31.5, y: 37.5 + row * 31.5, 'text-anchor': 'middle' }, String(v))]; })); },
  encode: () => frame([72, 128, 88, 142, 100, 118, 66, 110].map((v, i) => { const x = 34 + i * 36, y = 178 - v; return [Array.from({ length: [9, 7, 5, 4, 3, 2, 2, 1][i] }, (_, k) => { const r = rng(i * 31 + k + 2); r(); return s('circle', { class: 'mark g0 soft', cx: x + (r() - 0.5) * 18, cy: y + (r() - 0.5) * 44, r: 3 }); }), s('path', { class: 'line-b', d: `M${x - 12} ${y}h24`, 'stroke-width': 4 })]; })),
  craft: () => frame(s('ellipse', { class: 'side-raw', cx: 160, cy: 95, rx: 78, ry: 58 }), Array.from({ length: 46 }, (_, i) => { const r = rng(i + 3), inner = i % 2, a = 2 * Math.PI * r(), d = inner ? 0.75 * Math.sqrt(r()) : 1.25 + 0.3 * r(); return glyph(inner ? 0 : 1, 160 + 78 * d * Math.cos(a), 95 + 56 * d * Math.sin(a), 3.6); }), s('ellipse', { class: 'curve', cx: 160, cy: 95, rx: 78, ry: 58 })),
  junk() { const r = rng(5); return frame(s('path', { class: 'part', d: 'M20 95H300' }), Array.from({ length: 26 }, (_, i) => { const v = i < 3 ? [72, -52, 40][i] : 34 * (r() - 0.5); return s('rect', { class: i < 3 ? 'px-a' : 'px-b', x: 22 + i * 10.7, width: 7.5, y: v > 0 ? 95 - v : 95, height: Math.max(1.5, Math.abs(v)) }); })); },
  winner() { const r = rng(12), heap = {}; return frame(s('path', { class: 'ink-line', d: 'M150 16V174' }), Array.from({ length: 90 }, (_, i) => { const k = Math.round((gaussian(r) * 34) / 9), at = (heap[k] = (heap[k] || 0) + 1); return s('circle', { class: i === 89 ? 'px-b' : 'px-a', cx: i === 89 ? 262 : 150 + k * 9, cy: i === 89 ? 168 : 177 - at * 8.5, r: i === 89 ? 7 : 3.7 }); })); },
  mistakes: () => frame([['all', 126], ['not', 128], ['but', 196], ['short', 92], ['sure', 4]].map(([t, w], i) => [s('text', { class: 'mono-text', x: 20, y: 37 + i * 33 }, t), s('rect', { class: i === 2 ? 'px-b' : 'px-a', x: 84, y: 23 + i * 33, width: w, height: 18 })]), s('path', { class: 'part', d: 'M210 14V180' })),
  echo() { const r = rng(8); let v = 0; const list = Array.from({ length: 62 }, () => (v = 0.86 * v + 9 * gaussian(r))); let d = '', g = v, band = ['M206 ' + (95 - v)], back = [], w = 0; list.forEach((q, i) => { d += `${i ? 'L' : 'M'}${20 + i * 3.05} ${(95 - q).toFixed(1)}`; }); let mid = `M206 ${95 - v}`; for (let k = 1; k <= 16; k += 1) { g *= 0.86; w = 0.74 * w + 81; const e = 1.6 * Math.sqrt(w), x = 206 + k * 5.9; mid += `L${x} ${(95 - g).toFixed(1)}`; band.push(`L${x} ${(95 - g - e).toFixed(1)}`); back.unshift(`L${x} ${(95 - g + e).toFixed(1)}`); } return frame(s('path', { class: 'side-ripe', d: band.join('') + back.join('') + 'Z' }), s('path', { class: 'line-a', d }), s('path', { class: 'line-b', d: mid })); },
  lags() { const r = rng(4); return frame(Array.from({ length: 21 }, (_, i) => { const tall = 62 + (i % 7 > 4 ? 46 : 0) + 22 * r() + i; return s('rect', { class: i === 20 ? 'px-b' : i === 19 || i === 13 ? 'px-a' : 'px-none', x: 16 + i * 13.8, width: 11, y: 160 - tall, height: tall }); }), s('path', { class: 'part', d: 'M284 168H203V162M284 168H285V162' })); },
  alike: () => frame([[5, 0, 4, 2, 0, 1], [5, 4, 5, 1, 2, 0], [2, 1, 0, 5, 5, 4], [4, 5, 4, 0, 2, 2]].map((row, i) => row.map((v, j) => [s('rect', { class: i && j === 1 && i !== 2 ? 'side-raw' : i ? 'px-line' : 'side-ripe', x: 22 + j * 46, y: 18 + i * 40, width: 43, height: 37 }), s('text', { class: 'mono-text', x: 43.5 + j * 46, y: 41 + i * 40, 'text-anchor': 'middle' }, v || (i ? '' : '?'))]))),
  order: () => frame([1, 0.63, 0.5, 0.43, 0.39].map((v, i) => [s('text', { class: 'mono-text', x: 22, y: 37 + i * 33 }, i + 1), s('rect', { class: 'side-raw', x: 46, y: 23 + i * 33, width: 250 * v, height: 18 }), s('rect', { class: 'px-a', x: 46, y: 23 + i * 33, width: 250 * v * [1, 0.43, 0.14, 0.14, 0][i], height: 18 })])),
};
export const preview = (id) => (MORE[id] ? frame(MORE[id]()) : DRAW[id]());
