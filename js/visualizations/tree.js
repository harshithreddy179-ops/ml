// Grow a decision tree by hand. Every question is scored by how much it reduces the mixture.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { SHAPES, shapePoints } from '../algorithms/datasets.js';
import { gain, bestSplit, growTree, impurity, treeSays, treeSize } from '../algorithms/tree.js';
import { scope, slider, segmented, readouts, button, handle, layout, num } from './kit.js';
import { plane, glyph } from './plane.js';

const NAME = ['x₁', 'x₂'];
export default function tree({ data = 'corners', measure = 'entropy' } = {}) {
  const sc = scope(); let kind = data, ruler = measure, seed = 2, X, y, FX, Fy, root, chosen, axis = 0, cut = 5, points;
  const make = () => { points = shapePoints(kind, seed, 80); X = points.map((p) => [p.x, p.y]); y = points.map((p) => p.label); const f = shapePoints(kind, seed + 500, 400); FX = f.map((p) => [p.x, p.y]); Fy = f.map((p) => p.label); root = leaf(X.map((_, i) => i), [0, 10, 0, 10]); select(root); };
  const leaf = (rows, box) => { const c = [0, 0]; rows.forEach((i) => { c[y[i]] += 1; }); return { members: rows, box, counts: c, rows: rows.length, says: c[1] > c[0] ? 1 : 0, id: `${box}` }; };
  const leaves = (n = root) => (n.left ? [...leaves(n.left), ...leaves(n.right)] : [n]);
  function select(n) { chosen = n; const b = n && bestSplit(X, y, n.members, { kind: ruler }); axis = 0; cut = n ? (n.box[0] + n.box[1]) / 2 : 5; if (n && !b) say.textContent = 'This region is already pure. There is nothing left to ask.'; draw(); }
  const box = (n, side, f, c) => { const b = [...n.box]; b[f * 2 + (side ? 1 : 0)] = c; return b; };
  function split(n, f, c) { const left = n.members.filter((i) => X[i][f] < c), right = n.members.filter((i) => X[i][f] >= c); if (!left.length || !right.length) return false; Object.assign(n, { feature: f, cut: c, left: leaf(left, box(n, true, f, c)), right: leaf(right, box(n, false, f, c)) }); return true; }
  const wrong = (n) => n.counts[1 - n.says];
  const nextLeaf = () => [...leaves()].sort((a, b) => wrong(b) - wrong(a)).find((n) => bestSplit(X, y, n.members, { kind: ruler })) || leaves()[0];
  function slide(v) { const lo = chosen.box[axis * 2], hi = chosen.box[axis * 2 + 1]; cut = Math.min(hi - 0.05, Math.max(lo + 0.05, v)); draw(); }
  const grip = handle(sc, { label: 'Question', move: (px, py) => slide(axis ? field.sy.invert(py) : field.sx.invert(px)), nudge: (dx, dy) => slide(cut + 0.05 * (axis ? dy : dx)) });
  const field = plane(sc, { label: 'Points divided by the questions of the tree', names: NAME, over: [grip.node], draw(sx, sy) {
    const rect = (b) => ({ x: sx(b[0]), y: sy(b[3]), width: sx(b[1]) - sx(b[0]), height: sy(b[2]) - sy(b[3]) }), b = chosen?.box, mid = axis ? b && (b[0] + b[1]) / 2 : b && (b[2] + b[3]) / 2;
    if (b) grip.put(...(axis ? [sx(mid), sy(cut)] : [sx(cut), sy(mid)]), `Question: is ${NAME[axis]} less than ${num(cut, 1)}? Arrow keys move it.`);
    return [leaves().map((n) => s('rect', { ...rect(n.box), class: n.says ? 'side-ripe' : 'side-raw', style: `fill-opacity:${(0.06 + 0.42 * Math.abs(n.counts[0] - n.counts[1]) / Math.max(1, n.rows)).toFixed(2)}` })),
      points.map((p) => glyph(p.label, sx(p.x), sy(p.y), 4)), cuts(root).map((n) => s('line', { class: 'cutline done', ...(n.feature ? { x1: sx(n.box[0]), x2: sx(n.box[1]), y1: sy(n.cut), y2: sy(n.cut) } : { x1: sx(n.cut), x2: sx(n.cut), y1: sy(n.box[2]), y2: sy(n.box[3]) }) })),
      leaves().map((n) => { const r = s('rect', { ...rect(n.box), class: `region${n === chosen ? ' chosen' : ''}`, 'pointer-events': 'all' }); r.addEventListener('click', () => select(n)); return r; }),
      b && s('line', { class: 'cutline live', ...(axis ? { x1: sx(b[0]), x2: sx(b[1]), y1: sy(cut), y2: sy(cut) } : { x1: sx(cut), x2: sx(cut), y1: sy(b[2]), y2: sy(b[3]) }) })];
  } });
  grip.wire(field.box);
  const cuts = (n) => (n.left ? [n, ...cuts(n.left), ...cuts(n.right)] : []);
  const drawing = h('div', { class: 'tree-scroll', tabindex: 0, role: 'group', 'aria-label': 'The tree of questions. Choose a leaf to split it.' });
  function diagram() {
    const list = leaves(), W = 104, H = 74, deep = (n) => (n.left ? 1 + Math.max(deep(n.left), deep(n.right)) : 0), total = Math.max(list.length * W, 100), svg = s('svg', { width: total, height: (deep(root) + 1) * H, viewBox: `0 0 ${total} ${(deep(root) + 1) * H}` });
    let at = 0; const links = [], nodes = [];
    const place = (n, d) => {
      let x; if (n.left) { const a = place(n.left, d + 1), b = place(n.right, d + 1); x = (a + b) / 2; [[a, 'yes'], [b, 'no']].forEach(([q, t], i) => links.push(s('path', { class: 'tree-link', d: `M${x} ${d * H + 44}L${q} ${(d + 1) * H + 4}` }), s('text', { class: 'tree-word', x: (x + q) / 2 + (i ? 7 : -7), y: d * H + 58, 'text-anchor': i ? 'start' : 'end' }, t))); } else { x = at * W + W / 2; at += 1; }
      const g = s('g', { class: `tree-node ${n.left ? '' : `leaf${n.says}`}${n === chosen ? ' chosen' : ''}`, ...(n.left ? {} : { role: 'button', tabindex: 0, 'aria-pressed': String(n === chosen), 'aria-label': `Leaf with ${n.counts[0]} circles and ${n.counts[1]} crosses`, style: 'cursor:pointer' }) }, s('rect', { x: x - 46, y: d * H + 2, width: 92, height: 44, rx: 3 }),
        s('text', { x, y: d * H + 20, 'text-anchor': 'middle' }, n.left ? `${NAME[n.feature]} < ${num(n.cut, 1)}?` : n.says ? '✕ cross' : '● circle'), s('text', { x, y: d * H + 37, 'text-anchor': 'middle' }, `${n.counts[0]} ● ${n.counts[1]} ✕`));
      if (!n.left) { const pick = () => { select(n); drawing.querySelector('.tree-node.chosen')?.focus({ preventScroll: true }); }; g.addEventListener('click', pick); g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } }); }
      nodes.push(g); return x;
    };
    place(root, 0); add(svg, [...links, ...nodes]); drawing.replaceChildren(svg);
  }
  const reads = readouts({ gain: ['Gain of this question', 'lead'], before: ['Mixture before'], after: ['Mixture after'], train: ['Right on these points'], fresh: ['Right on 400 new points'] }), say = h('p', { class: 'status', role: 'status' });
  const right = (A, b) => `${Math.round((100 * A.filter((x, i) => treeSays(root, x) === b[i]).length) / A.length)}%`;
  function draw() {
    if (!chosen) return;
    const g = gain(X, y, chosen.members, axis, cut, 2, ruler), best = bestSplit(X, y, chosen.members, { kind: ruler }), n = treeSize(root);
    field.redraw(); diagram();
    reads.set({ gain: num(g.gain, 3), before: num(impurity(y, chosen.members, 2, ruler), 3), after: num(g.after, 3), train: right(X, y), fresh: right(FX, Fy) });
    if (best) say.textContent = g.gain >= best.gain - 0.002 ? `No single question does better here. “Is ${NAME[axis]} < ${num(cut, 1)}?” wins ${num(g.gain, 3)}.` : best.gain < 0.03 ? `Even the best question here wins only ${num(best.gain, 3)}. Sometimes a useless-looking question is needed to make the next one useful.` : `The best question in this region would win ${num(best.gain, 3)}. Drag the dashed line, or turn it, to find it.`;
    else say.textContent = 'This region is pure. Choose another one.';
    if (n >= 14 && parseInt(right(X, y), 10) >= 99) { say.textContent = `${n} regions, and perfect on these points. On new points it is right ${right(FX, Fy)} of the time. It has memorised.`; }
  }
  const ask = () => { if (split(chosen, axis, cut)) select(nextLeaf()); };
  const auto = () => { const b = chosen && bestSplit(X, y, chosen.members, { kind: ruler }); const n = b ? chosen : nextLeaf(), q = b || (n && bestSplit(X, y, n.members, { kind: ruler })); if (q) { split(n, q.feature, q.cut); select(nextLeaf()); if (treeSize(root) >= 4 && parseInt(right(FX, Fy), 10) >= 85 && labMilestone('tree:grown')) toast('A working tree', 'Your tree is right on at least 85% of new points.'); } };
  function grow(depth) { const t = growTree(X, y, { depth, kind: ruler }); root = leaf(X.map((_, i) => i), [0, 10, 0, 10]); const copy = (from, to) => { if (!from.left) return; split(to, from.feature, from.cut); copy(from.left, to.left); copy(from.right, to.right); }; copy(t, root); select(nextLeaf()); }
  const turn = segmented({ show: true, label: 'Ask about', value: '0', options: [['0', 'x₁ (left or right)'], ['1', 'x₂ (up or down)']], onchange: (v) => { axis = Number(v); cut = (chosen.box[axis * 2] + chosen.box[axis * 2 + 1]) / 2; draw(); } });
  const rulers = segmented({ show: true, label: 'Measure of mixture', value: ruler, options: [['entropy', 'Entropy'], ['gini', 'Gini']], onchange: (v) => { ruler = v; draw(); } });
  const depths = slider({ label: 'Or grow a whole tree to depth', min: 0, max: 10, step: 1, value: 0, format: (v) => String(v), oninput: (v) => grow(v) });
  const shapes = segmented({ show: true, label: 'Data', value: kind, options: Object.entries(SHAPES).map(([k, v]) => [k, v.name]), onchange: (k) => { kind = k; depths.set(0); make(); } });
  make();
  return { el: layout([field.box, drawing], reads.el, say, turn.el, h('div', { class: 'btn-row' }, button('Ask this', () => { ask(); turn.set('0'); }, 'primary'), button('Best question', () => { auto(); turn.set('0'); }), button('Start again', () => { depths.set(0); turn.set('0'); make(); }, 'quiet')), depths.el, rulers.el, shapes.el), destroy: sc.destroy };
}
