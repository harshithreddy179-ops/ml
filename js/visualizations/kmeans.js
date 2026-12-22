// Move the centres yourself, or let the two rules of K-means move them. Then try soft groups.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { GROUPS, groupPoints } from '../algorithms/datasets.js';
import { assign, recentre, inertia, plusPlus, bestOf, silhouette, startMixture, em, membership, logLikelihood, gap } from '../algorithms/clusters.js';
import { scope, slider, segmented, readouts, button, handle, layout, board, linear, axes, num, rush } from './kit.js';
import { plane, glyph } from './plane.js';

const TOP = 6;
export default function kmeans({ data = 'three', method = 'hard', elbow = true } = {}) {
  const sc = scope(); let kind = data, soft = method === 'soft', seed = 3, k = GROUPS[data].k === 1 ? 3 : GROUPS[data].k, random = rng(2), points, centres, owner, groups, steps = 0, half = false, trails = [], best = [], ground = null, wait = 0;
  const clamp = (v) => Math.min(9.8, Math.max(0.2, v));
  const move = (i, x, y) => { stop(); centres[i] = { x: clamp(x), y: clamp(y) }; owner = assign(points, centres); groups = startMixture(centres); steps = 0; half = true; trails = []; tint(); draw(); };
  const grips = Array.from({ length: TOP }, (_, i) => { const g = handle(sc, { label: `Centre ${i + 1}`, cls: 'centre', move: (x, y) => move(i, field.sx.invert(x), field.sy.invert(y)), nudge: (dx, dy) => move(i, centres[i].x + dx * 0.15, centres[i].y + dy * 0.15) }); g.node.append(s('text', { y: 4, 'text-anchor': 'middle' }, String(i + 1))); g.node.querySelector('.core').setAttribute('r', 11); return g; });
  const tint = () => { ground = soft ? (x, y) => { const m = membership(groups, { x, y }), i = m.indexOf(Math.max(...m)); return [i, Math.max(0, (m[i] - 1 / k) / (1 - 1 / k)) * 0.75]; } : (x, y) => { let b = 0; for (let i = 1; i < k; i += 1) if (gap({ x, y }, centres[i]) < gap({ x, y }, centres[b])) b = i; return [b, 0.6]; }; };
  const field = plane(sc, { label: 'Unlabelled points and the centres that claim them', over: grips.map((g) => g.node), ground: () => ground, cell: 5, draw(sx, sy) {
    grips.forEach((g, i) => { g.node.style.display = i < k ? '' : 'none'; if (i < k) g.put(sx(centres[i].x), sy(centres[i].y), `Centre ${i + 1} at ${num(centres[i].x, 1)}, ${num(centres[i].y, 1)}. Arrow keys move it.`); });
    return [points.map((p, i) => glyph(owner[i], sx(p.x), sy(p.y), 3.8)), trails.map((t) => s('polyline', { class: 'path-ghost', points: t.map((c) => `${sx(c.x).toFixed(1)},${sy(c.y).toFixed(1)}`).join(' ') })),
      soft && groups.map((g, i) => [1, 2].map((r) => { const t = 0.5 * Math.atan2(2 * g.xy, g.xx - g.yy), m = (g.xx + g.yy) / 2, d = Math.hypot((g.xx - g.yy) / 2, g.xy), ux = sx(1) - sx(0), uy = sy(0) - sy(1); let p = ''; for (let q = 0; q <= 48; q += 1) { const a = (q / 24) * Math.PI, u = r * Math.sqrt(m + d) * Math.cos(a), v = r * Math.sqrt(Math.max(1e-6, m - d)) * Math.sin(a); p += `${q ? 'L' : 'M'}${(sx(g.x) + ux * (u * Math.cos(t) - v * Math.sin(t))).toFixed(1)} ${(sy(g.y) - uy * (u * Math.sin(t) + v * Math.cos(t))).toFixed(1)}`; } return s('path', { class: `ellipse g${i}`, d: p, 'stroke-opacity': r === 1 ? 1 : 0.4 }); }))];
  } });
  grips.forEach((g) => g.wire(field.box));
  const bend = elbow ? board(sc, { label: 'Spread within groups for each number of groups', height: 190, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 46, r: 12, t: 26, b: 36 }, sx = linear(1, 8, pad.l + 6, w - pad.r - 6), top = best[0], sy = linear(0, top, hgt - pad.b, pad.t);
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [1, 2, 3, 4, 5, 6, 7, 8], yTicks: [0, top / 2, top], fy: (v) => num(v, 0), xLabel: 'Number of groups K', yLabel: 'Lowest spread found for each K' }), s('path', { class: 'line-a', d: best.map((v, i) => `${i ? 'L' : 'M'}${sx(i + 1)} ${sy(v)}`).join('') }), best.map((v, i) => s('circle', { class: i + 1 === k ? 'mark g5' : 'curve-dot', cx: sx(i + 1), cy: sy(v), r: i + 1 === k ? 7 : 4 }))]);
  } }) : null;
  const reads = readouts({ spread: [soft ? 'Log-likelihood' : 'Spread within groups', 'lead'], steps: ['Rounds'], sil: ['Silhouette'] }), lead = reads.el.querySelector('.lead dt'), say = h('p', { class: 'status', role: 'status' });
  function oneStep() {
    if (soft) { const next = em(points, groups), change = Math.max(...next.map((g, i) => gap(g, groups[i]) + Math.abs(g.xx - groups[i].xx))); groups = next; centres = groups.map((g) => ({ x: g.x, y: g.y })); owner = points.map((p) => { const m = membership(groups, p); return m.indexOf(Math.max(...m)); }); steps += 1; trail(); tint(); if (change < 0.004) { say.textContent = `Settled after ${steps} rounds. Rings mark one and two standard deviations. Pale areas are places where two groups share a claim.`; return false; } say.textContent = 'Every point belongs partly to each group. The groups move, stretch and tilt to explain their share.'; return true; }
    if (!half) { const next = assign(points, centres), same = next.every((v, i) => v === owner[i]); owner = next; half = true; tint(); if (same && steps) { half = false; done(); return false; } say.textContent = 'Rule 1: every point joins its nearest centre.'; return true; }
    const next = recentre(points, owner, centres); centres = next; half = false; steps += 1; trail(); tint(); say.textContent = 'Rule 2: every centre moves to the average of its points.'; return true;
  }
  const trail = () => centres.slice(0, k).forEach((c, i) => { (trails[i] ||= []).push(c); });
  function done() { const now = inertia(points, owner, centres), low = best[k - 1], bad = now > low * 1.03; say.textContent = bad ? `Settled, but in a poor place: spread ${num(now, 0)}, when ${num(low, 0)} is possible. K-means only ever goes downhill, so the start matters.` : `Settled after ${steps} rounds. No point wants to change sides${kind === 'none' ? ', and yet there were never any groups here. K-means always gives you K of them' : ''}.`; if (bad && labMilestone('kmeans:stuck')) toast('A bad start', 'You found a local minimum of K-means.'); }
  function tick() { const more = oneStep(); draw(); if (!more) stop(); return more; }
  const loop = sc.loop(field.box, () => { wait += 1; return wait % (soft ? 5 : 26) ? true : tick(); });
  const run = button('Run', () => { if (loop.running) return stop(); run.textContent = 'Pause'; if (!rush(tick, 400)) loop.start(); return undefined; }, 'primary');
  function stop() { loop.stop(); run.textContent = 'Run'; }
  function draw() { field.redraw(); bend?.redraw(); lead.textContent = soft ? 'Log-likelihood' : 'Spread within groups'; reads.set({ spread: soft ? num(logLikelihood(points, groups), 0) : num(inertia(points, owner, centres), 0), steps: String(steps), sil: num(silhouette(points, owner)) }); }
  function begin(list) { stop(); centres = list; groups = startMixture(centres); owner = assign(points, centres); steps = 0; half = true; trails = centres.map((c) => [c]); tint(); draw(); }
  const anywhere = () => Array.from({ length: k }, () => ({ x: 1 + 8 * random(), y: 1 + 8 * random() }));
  function load() { points = groupPoints(kind, seed, 180); best = Array.from({ length: 8 }, (_, i) => bestOf(points, i + 1, 6, 5).inertia); begin(anywhere()); say.textContent = 'Drag the numbered centres anywhere, then press Run. The points have no labels: the shapes only show which centre claims them.'; }
  const ks = slider({ label: 'Number of groups K', min: 1, max: TOP, step: 1, value: k, format: (v) => String(v), oninput: (v) => { k = v; begin(anywhere()); } });
  const hows = segmented({ show: true, label: 'Method', value: soft ? 'soft' : 'hard', options: [['hard', 'K-means'], ['soft', 'Gaussian mixture']], onchange: (v) => { soft = v === 'soft'; begin(centres.map((c) => ({ x: c.x, y: c.y }))); } });
  const shapes = segmented({ show: true, label: 'Data', value: kind, options: Object.entries(GROUPS).map(([q, v]) => [q, v.name]), onchange: (q) => { kind = q; load(); } });
  load();
  return { el: layout([field.box, bend?.box], reads.el, say, h('div', { class: 'btn-row' }, run, button('One step', () => { stop(); oneStep(); draw(); }), button('Random start', () => begin(anywhere()), 'quiet'), button('Spread-out start', () => begin(plusPlus(points, k, random)), 'quiet')), ks.el, hows.el, shapes.el), destroy: sc.destroy };
}
