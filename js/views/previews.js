// Small drawings for the laboratory list, computed from the same data and code the laboratories use.
import { s } from '../dom.js';
import { REGRESSION_SETS, classPoints, mangoes } from '../algorithms/datasets.js';
import { solve } from '../algorithms/linear-regression.js';
import { CURVES, descend } from '../algorithms/gradient-descent.js';
import { search } from '../algorithms/threshold.js';

const W = 320, H = 190;
const frame = (...kids) => s('svg', { class: 'preview', viewBox: `0 0 ${W} ${H}`, 'aria-hidden': 'true' }, kids);
const cross = (x, y, r = 4) => s('path', { class: 'x-mark', d: `M${x - r} ${y - r}l${2 * r} ${2 * r}m0 ${-2 * r}l${-2 * r} ${2 * r}` });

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
};
export const preview = (id) => DRAW[id]();
