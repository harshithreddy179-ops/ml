// Two arrows to drag. The dot product, the angle and the shadow follow.
import { h, s, add } from '../dom.js';
import { labMilestone } from '../progress.js';
import { toast } from '../dom.js';
import { dot, norm, angle, project } from '../algorithms/linear-algebra.js';
import { scope, readouts, segmented, board, handle, arrow, layout, linear, num } from './kit.js';

const round = (v) => Math.round(Math.max(-5, Math.min(5, v)) * 2) / 2;
export default function vectors({ show = 'dot' } = {}) {
  const sc = scope();
  let a = [3, 1], b = [1, 3], mode = show, sx = linear(-5, 5, 0, 1), sy = sx;
  const set = (which, v) => { const next = v.map(round); if (which === 'a') a = next; else b = next; draw(); };
  const grips = ['a', 'b'].map((id) => handle(sc, { label: `Vector ${id}`, cls: `v-${id}`, move: (x, y) => set(id, [sx.invert(x), sy.invert(y)]), nudge: (dx, dy) => { const v = id === 'a' ? a : b; set(id, [v[0] + dx * 0.5, v[1] + dy * 0.5]); } }));
  const plane = board(sc, { label: 'A grid with two arrows from the centre', height: 420, over: grips.map((g) => g.node), draw(layer, w, hgt) {
    const unit = Math.min(w, hgt) / 11, cx = w / 2, cy = hgt / 2;
    sx = linear(-5, 5, cx - 5 * unit, cx + 5 * unit); sy = linear(-5, 5, cy + 5 * unit, cy - 5 * unit);
    const lines = Array.from({ length: 11 }, (_, i) => i - 5);
    const sum = [a[0] + b[0], a[1] + b[1]], p = norm(b) ? project(a, b) : [0, 0];
    add(layer, [s('g', { class: 'axes' }, lines.map((v) => [s('line', { class: v ? null : 'zero', x1: sx(v), x2: sx(v), y1: sy(-5), y2: sy(5) }), s('line', { class: v ? null : 'zero', y1: sy(v), y2: sy(v), x1: sx(-5), x2: sx(5) })])),
      mode === 'dot' && norm(b) > 0 && [s('line', { class: 'drop', x1: sx(a[0]), y1: sy(a[1]), x2: sx(p[0]), y2: sy(p[1]) }), s('line', { class: 'shadow', x1: cx, y1: cy, x2: sx(p[0]), y2: sy(p[1]) })],
      mode === 'sum' && [s('path', { class: 'drop', d: `M${sx(a[0])} ${sy(a[1])}L${sx(sum[0])} ${sy(sum[1])}L${sx(b[0])} ${sy(b[1])}` }), arrow(cx, cy, sx(sum[0]), sy(sum[1]), 'c')],
      arrow(cx, cy, sx(a[0]), sy(a[1]), 'a'), arrow(cx, cy, sx(b[0]), sy(b[1]), 'b')]);
    [a, b].forEach((v, i) => { grips[i].put(sx(v[0]), sy(v[1]), `Vector ${'ab'[i]}: ${v[0]}, ${v[1]}. Arrow keys move it.`); const m = norm(v) || 1; add(layer, s('text', { class: `v-name ${'ab'[i]}`, x: sx(v[0]) + (v[0] / m) * 20, y: sy(v[1]) - (v[1] / m) * 20 + 5, 'text-anchor': 'middle' }, 'ab'[i])); });
  } });
  grips.forEach((g) => g.wire(plane.box));
  const reads = readouts({ dot: ['Dot product a · b', 'lead'], a: ['a'], b: ['b'], la: ['Length of a'], lb: ['Length of b'], ang: ['Angle'], cos: ['Cosine similarity'] });
  const work = h('p', { class: 'work num' }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    plane.redraw();
    const d = dot(a, b), la = norm(a), lb = norm(b), ok = la && lb, deg = ok ? angle(a, b) : NaN;
    reads.set({ dot: num(d), a: `[${a.map((v) => num(v, 1)).join(', ')}]`, b: `[${b.map((v) => num(v, 1)).join(', ')}]`, la: num(la), lb: num(lb), ang: ok ? `${num(deg, 0)}°` : '–', cos: ok ? num(d / la / lb) : '–' });
    work.textContent = mode === 'dot' ? `${num(a[0], 1)} × ${num(b[0], 1)} + ${num(a[1], 1)} × ${num(b[1], 1)} = ${num(d)}` : `[${num(a[0], 1)} + ${num(b[0], 1)}, ${num(a[1], 1)} + ${num(b[1], 1)}] = [${num(a[0] + b[0], 1)}, ${num(a[1] + b[1], 1)}]`;
    if (!ok) say.textContent = 'A vector of length zero has no direction, so the angle is undefined.';
    else if (mode === 'sum') say.textContent = 'To add, walk along a, then along b. The green arrow goes straight to where you end up.';
    else if (d === 0) { say.textContent = 'Zero: the arrows are at right angles. Neither says anything about the other’s direction.'; if (labMilestone('vectors:right')) toast('At right angles', 'A dot product of exactly zero.'); } else say.textContent = d > 0 ? 'Positive: they lean the same way. The thick green shadow of a lies along b.' : 'Negative: they lean apart. The shadow of a falls on the far side of b.';
  }
  const pick = segmented({ label: 'Show', value: mode, options: [['dot', 'Dot product'], ['sum', 'Sum']], onchange: (v) => { mode = v; draw(); } });
  draw();
  return { el: layout([plane.box, work], reads.el, say, pick.el), destroy: sc.destroy };
}
