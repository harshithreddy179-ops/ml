// DBSCAN: groups are places where points are crowded. Everything else is called noise.
import { h, s } from '../dom.js';
import { GROUPS, groupPoints } from '../algorithms/datasets.js';
import { dbscan, gap } from '../algorithms/clusters.js';
import { scope, slider, segmented, readouts, button, handle, layout, num, rush } from './kit.js';
import { plane, glyph } from './plane.js';

export default function density({ data = 'moons', eps: first = 0.7 } = {}) {
  const sc = scope(); let kind = data, eps = first, need = 5, points, result, shown = Infinity, at = [5, 5];
  const clamp = (v) => Math.min(9.8, Math.max(0.2, v)), put = (x, y) => { at = [clamp(x), clamp(y)]; draw(); };
  const grip = handle(sc, { label: 'Probe', move: (x, y) => put(field.sx.invert(x), field.sy.invert(y)), nudge: (dx, dy) => put(at[0] + dx * 0.15, at[1] + dy * 0.15) });
  const field = plane(sc, { label: 'Points grouped by how crowded they are', over: [grip.node], draw(sx, sy) {
    const seen = new Set(result.order.slice(0, shown)), inside = points.filter((p) => gap(p, { x: at[0], y: at[1] }) <= eps).length, rx = sx(eps) - sx(0), ry = sy(0) - sy(eps);
    grip.put(sx(at[0]), sy(at[1]), `Probe with ${inside} points in reach. Arrow keys move it.`);
    return [s('ellipse', { class: `reach${inside >= need ? '' : ' few'}`, cx: sx(at[0]), cy: sy(at[1]), rx, ry }), points.map((p, i) => { const got = shown === Infinity ? result.owner[i] >= 0 : seen.has(i); return glyph(got ? result.owner[i] % 6 : -1, sx(p.x), sy(p.y), 4, got && result.core[i] ? 'core' : ''); })];
  } });
  grip.wire(field.box);
  const reads = readouts({ k: ['Groups found', 'lead'], noise: ['Called noise'], core: ['Core points'], here: ['In reach of the probe'] }), say = h('p', { class: 'status', role: 'status' });
  const loop = sc.loop(field.box, () => tick());
  const tick = () => { shown += 2; if (shown >= result.order.length) { shown = Infinity; draw(); return false; } draw(); return true; };
  function draw() {
    field.redraw(); const noise = result.owner.filter((k) => k < 0).length;
    reads.set({ k: String(result.groups), noise: String(noise), core: String(result.core.filter(Boolean).length), here: String(points.filter((p) => gap(p, { x: at[0], y: at[1] }) <= eps).length) });
    say.textContent = noise > points.length * 0.6 ? 'The reach is so short that hardly any place counts as crowded.' : result.groups === 1 && GROUPS[kind].k > 1 ? 'The reach is long enough to jump the gap, so everything has run together into one group.' : result.groups > 8 ? 'Many small islands. A slightly longer reach would join them.' : 'Outlined points are cores: enough neighbours in reach. Plain ones sit on an edge. Small plus signs belong to nobody.';
  }
  const calc = () => { result = dbscan(points, eps, need); shown = Infinity; draw(); }, load = () => { points = groupPoints(kind, 7, 240, 14); at = [points[0].x, points[0].y]; calc(); };
  const reach = slider({ label: 'Reach ε', min: 0.15, max: 2.5, step: 0.05, value: eps, format: (v) => num(v), oninput: (v) => { eps = v; loop.stop(); calc(); } }), few = slider({ label: 'Points needed to be a core', min: 2, max: 15, step: 1, value: need, format: (v) => String(v), oninput: (v) => { need = v; loop.stop(); calc(); } });
  const shapes = segmented({ show: true, label: 'Data', value: kind, options: Object.entries(GROUPS).map(([q, v]) => [q, v.name]), onchange: (q) => { kind = q; loop.stop(); load(); } });
  load();
  return { el: layout(field.box, reads.el, say, h('div', { class: 'btn-row' }, button('Watch it spread', () => { shown = 0; if (!rush(tick)) loop.start(); }, 'primary')), reach.el, few.el, shapes.el), destroy: sc.destroy };
}
