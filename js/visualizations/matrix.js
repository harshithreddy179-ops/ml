// A 2 by 2 matrix is a movement of the whole plane. Drag where the two unit arrows land.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { term } from '../terms.js';
import { apply, det, eigen, singular } from '../algorithms/linear-algebra.js';
import { scope, readouts, segmented, checkbox, board, handle, arrow, layout, linear, num } from './kit.js';

const c = Math.cos(Math.PI / 6), d = Math.sin(Math.PI / 6);
export const MATRICES = { identity: ['Do nothing', [[1, 0], [0, 1]]], stretch: ['Stretch', [[2, 0], [0, 0.5]]], turn: ['Rotate 30°', [[c, -d], [d, c]]], shear: ['Shear', [[1, 1], [0, 1]]], mirror: ['Mirror', [[-1, 0], [0, 1]]], squash: ['Flatten', [[1, 0.5], [0.5, 0.25]]], mix: ['Symmetric', [[2, 1], [1, 2]]] };
export default function matrix({ start = 'shear', eigen: showEigen = false } = {}) {
  const sc = scope();
  let m = MATRICES[start][1].map((r) => [...r]), lines = showEigen, sx = linear(-4, 4, 0, 1), sy = sx;
  const round = (v) => Math.round(Math.max(-3, Math.min(3, v)) * 4) / 4;
  const set = (col, v) => { m[0][col] = round(v[0]); m[1][col] = round(v[1]); pick.set(''); draw(); };
  const grips = [0, 1].map((k) => handle(sc, { label: `Where the ${k ? 'second' : 'first'} unit arrow lands`, cls: k ? 'v-b' : 'v-a', move: (x, y) => set(k, [sx.invert(x), sy.invert(y)]), nudge: (dx, dy) => set(k, [m[0][k] + dx * 0.25, m[1][k] + dy * 0.25]) }));
  const plane = board(sc, { label: 'A grid and a circle after the matrix has moved them', height: 420, over: grips.map((g) => g.node), draw(layer, w, hgt) {
    const unit = Math.min(w, hgt) / 8.4, cx = w / 2, cy = hgt / 2;
    sx = linear(-4, 4, cx - 4 * unit, cx + 4 * unit); sy = linear(-4, 4, cy + 4 * unit, cy - 4 * unit);
    const at = (v) => { const q = apply(m, v); return `${sx(q[0]).toFixed(1)} ${sy(q[1]).toFixed(1)}`; };
    const n = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6];
    const ring = Array.from({ length: 73 }, (_, i) => at([Math.cos((i * Math.PI) / 36), Math.sin((i * Math.PI) / 36)]));
    const e = lines ? eigen(m) : [];
    add(layer, [s('clipPath', { id: 'matrix-clip' }, s('rect', { width: w, height: hgt })), s('g', { class: 'axes' }, n.filter((v) => Math.abs(v) <= 4).map((v) => [s('line', { x1: sx(v), x2: sx(v), y1: 0, y2: hgt }), s('line', { y1: sy(v), y2: sy(v), x1: 0, x2: w })])),
      s('g', { class: 'moved', 'clip-path': 'url(#matrix-clip)' }, n.map((v) => [s('path', { d: `M${at([v, -6])}L${at([v, 6])}` }), s('path', { d: `M${at([-6, v])}L${at([6, v])}` })])),
      s('path', { class: `unit-square ${det(m) < 0 ? 'flipped' : ''}`, d: `M${at([0, 0])}L${at([1, 0])}L${at([1, 1])}L${at([0, 1])}Z` }), s('path', { class: 'ring', d: `M${ring.join('L')}Z` }),
      e.map((q) => s('line', { class: 'eigen', 'clip-path': 'url(#matrix-clip)', x1: sx(-9 * q.vector[0]), y1: sy(-9 * q.vector[1]), x2: sx(9 * q.vector[0]), y2: sy(9 * q.vector[1]) })),
      arrow(cx, cy, sx(m[0][0]), sy(m[1][0]), 'a'), arrow(cx, cy, sx(m[0][1]), sy(m[1][1]), 'b')]);
    [0, 1].forEach((k) => grips[k].put(sx(m[0][k]), sy(m[1][k]), `Column ${k + 1}: ${m[0][k].toFixed(2)}, ${m[1][k].toFixed(2)}. Arrow keys move it.`));
  } });
  grips.forEach((g) => g.wire(plane.box));
  const shown = h('div', { class: 'matrix-now num', role: 'img' }), say = h('p', { class: 'status', role: 'status' });
  const reads = readouts({ det: [term('determinant', 'Determinant'), 'lead'], eig: [term('eigenvector', 'Eigenvalues')], sing: [term('singular-value', 'Singular values')] });
  function draw() {
    plane.redraw();
    const q = det(m), e = eigen(m), sv = singular(m);
    shown.replaceChildren(...m.flat().map((v, i) => h('span', { class: i % 2 ? 'b' : 'a' }, num(v)))); shown.setAttribute('aria-label', `Matrix with rows ${m.map((r) => r.map((v) => num(v)).join(', ')).join(' and ')}`);
    reads.set({ det: num(q), eig: e.length ? e.map((x) => num(x.value)).join(', ') : 'none real', sing: sv.map((v) => num(v)).join(', ') });
    if (Math.abs(q) < 1e-9 && labMilestone('matrix:flat')) toast('Flattened the plane', 'A determinant of zero cannot be undone.');
    say.textContent = Math.abs(q) < 1e-9 ? 'The whole plane is squashed onto a line. Different points land in the same place, so nothing can undo this. It has no inverse.'
      : lines ? (e.length ? 'Arrows along the dashed lines only get longer or shorter. Those lines are the eigenvector directions.' : 'Every arrow is turned, so there is no direction that stays put.')
        : `Areas are multiplied by ${num(Math.abs(q))}${q < 0 ? ', and the plane is turned over' : ''}. The columns say where the two unit arrows land. Everything else follows.`;
  }
  const pick = segmented({ label: 'Matrix', value: start, options: Object.entries(MATRICES).map(([k, [t]]) => [k, t]), onchange: (k) => { m = MATRICES[k][1].map((r) => [...r]); draw(); } });
  const box = checkbox('Show directions that do not turn', lines, (v) => { lines = v; draw(); });
  draw();
  return { el: layout(plane.box, shown, reads.el, say, box.el, pick.el), destroy: sc.destroy };
}
