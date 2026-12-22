// Join the two closest groups, again and again. The record of the joins is a tree you can cut anywhere.
import { h, s, add } from '../dom.js';
import { groupPoints } from '../algorithms/datasets.js';
import { merge, cutAt } from '../algorithms/clusters.js';
import { scope, segmented, readouts, board, handle, layout, linear, axes, num, ticks } from './kit.js';
import { plane, glyph } from './plane.js';

export default function dendro({ data = 'three', linkage = 'average' } = {}) {
  const sc = scope(), N = 26; let kind = data, how = linkage, points, joins, height = 3, owner, sy = linear(0, 1, 0, 1), left = 0;
  const set = (v) => { height = Math.max(0.02, Math.min(joins.at(-1).d * 1.08, v)); calc(); };
  const grip = handle(sc, { label: 'Cut', move: (_, y) => set(sy.invert(y)), nudge: (_, dy) => set(height + dy * 0.1) });
  const field = plane(sc, { label: 'Points, in the shape of their group', height: 330, role: 'img', draw: (sx, y) => [joins.filter((j) => j.d <= height).map((j) => { const [a, b] = [j.a, j.b].map(middle); return s('line', { class: 'joint cut', x1: sx(a.x), y1: y(a.y), x2: sx(b.x), y2: y(b.y) }); }), points.map((p, i) => glyph(owner[i] % 6, sx(p.x), y(p.y), 5))] });
  const members = (id) => (id < N ? [id] : [...members(joins[id - N].a), ...members(joins[id - N].b)]), middle = (id) => { const m = members(id).map((i) => points[i]); return { x: m.reduce((t, p) => t + p.x, 0) / m.length, y: m.reduce((t, p) => t + p.y, 0) / m.length }; };
  const tree = board(sc, { label: 'The record of joins. Taller joins connect groups that are further apart.', height: 330, over: [grip.node], draw(layer, w, hgt) {
    const pad = { l: 36, r: 12, t: 26, b: 26 }, top = joins.at(-1).d * 1.12, order = members(joins.at(-1).id), x = new Map(order.map((id, i) => [id, pad.l + 8 + ((w - pad.l - pad.r - 16) * i) / (N - 1)])), y = new Map(order.map((id) => [id, 0])); sy = linear(0, top, hgt - pad.b, pad.t); left = pad.l;
    add(layer, [axes({ x: linear(0, 1, pad.l, w - pad.r), y: sy, w, hgt, pad, xTicks: [], yTicks: ticks(0, top, 5), yLabel: 'Distance at which they joined' }), joins.map((j) => { const a = x.get(j.a), b = x.get(j.b), d = `M${a} ${sy(y.get(j.a))}V${sy(j.d)}H${b}V${sy(y.get(j.b))}`; x.set(j.id, (a + b) / 2); y.set(j.id, j.d); return s('path', { class: `joint${j.d > height ? ' cut' : ''}`, d }); }), order.map((id) => glyph(owner[id] % 6, x.get(id), hgt - pad.b + 11, 4)), s('line', { class: 'cutline live', x1: pad.l, x2: w - pad.r, y1: sy(height), y2: sy(height) })]);
    grip.put(w - pad.r - 10, sy(height), `Cut at distance ${num(height, 1)}. Up and down arrow keys move it.`);
  } });
  grip.wire(tree.box);
  const reads = readouts({ k: ['Groups after the cut', 'lead'], h: ['Cut at distance'], gap: ['Longest uncut gap'] }), say = h('p', { class: 'status', role: 'status' });
  function calc() { owner = cutAt(N, joins, height); field.redraw(); tree.redraw(); const ds = joins.map((j) => j.d), gaps = ds.slice(1).map((d, i) => [d - ds[i], ds[i], d]), big = gaps.reduce((a, b) => (b[0] > a[0] ? b : a)); reads.set({ k: String(new Set(owner).size), h: num(height, 1), gap: `${num(big[1], 1)} to ${num(big[2], 1)}` }); say.textContent = height > big[1] && height < big[2] ? 'You are cutting inside the longest gap, where the groups stay the same over the widest range of distances. That is a common, sensible choice.' : 'Drag the dashed line up and down. Every height is a possible answer, from one group to one per point.'; }
  const HOW = { single: 'Closest pair', complete: 'Furthest pair', average: 'Average', ward: 'Ward' };
  const load = () => { points = groupPoints(kind, 9, N); joins = merge(points, how); height = joins.at(-1).d * 0.5; calc(); };
  const hows = segmented({ show: true, label: 'Distance between two groups', value: how, options: Object.entries(HOW), onchange: (v) => { how = v; load(); } }), shapes = segmented({ show: true, label: 'Data', value: kind, options: [['three', 'Three groups'], ['long', 'Stretched'], ['moons', 'Crescents'], ['none', 'No groups at all']], onchange: (v) => { kind = v; load(); } });
  load();
  return { el: layout(h('div', { class: 'pair' }, field.box, tree.box), reads.el, say, hows.el, shapes.el), destroy: sc.destroy };
}
