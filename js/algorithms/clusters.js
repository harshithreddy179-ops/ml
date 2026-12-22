// Finding groups without labels: K-means, Gaussian mixtures, DBSCAN and merging from the bottom up.
import { rng } from './random.js';

export const gap = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const nearest = (p, centres) => { let k = 0; centres.forEach((c, i) => { if (gap(p, c) < gap(p, centres[k])) k = i; }); return k; };
export const assign = (points, centres) => points.map((p) => nearest(p, centres));
/** Moves every centre to the average of its points. A centre with no points stays where it is. */
export const recentre = (points, owner, centres) => centres.map((c, k) => { const mine = points.filter((_, i) => owner[i] === k); return mine.length ? { x: mine.reduce((t, p) => t + p.x, 0) / mine.length, y: mine.reduce((t, p) => t + p.y, 0) / mine.length } : { ...c }; });
export const inertia = (points, owner, centres) => points.reduce((t, p, i) => t + gap(p, centres[owner[i]]) ** 2, 0);

/** K-means++: each new centre is a data point, chosen with chance proportional to its squared distance from the centres so far. */
export function plusPlus(points, k, random) {
  const centres = [{ ...points[Math.floor(random() * points.length)] }];
  while (centres.length < k) {
    const d = points.map((p) => Math.min(...centres.map((c) => gap(p, c) ** 2)));
    let r = random() * d.reduce((a, b) => a + b, 0), i = 0;
    while (i < d.length - 1 && (r -= d[i]) > 0) i += 1;
    centres.push({ x: points[i].x, y: points[i].y });
  }
  return centres;
}
export function kmeans(points, centres, limit = 100) {
  let owner = assign(points, centres), steps = 0;
  for (; steps < limit; steps += 1) {
    const moved = recentre(points, owner, centres), next = assign(points, moved);
    const still = moved.every((c, k) => gap(c, centres[k]) < 1e-9);
    centres = moved; owner = next;
    if (still) break;
  }
  return { centres, owner, inertia: inertia(points, owner, centres), steps };
}
/** The best of several starts, which is what libraries do. */
export function bestOf(points, k, tries = 8, seed = 1) {
  const random = rng(seed); let best = null;
  for (let t = 0; t < tries; t += 1) { const run = kmeans(points, plusPlus(points, k, random)); if (!best || run.inertia < best.inertia) best = run; }
  return best;
}
/** Average silhouette: near 1 when points sit well inside their own group, near 0 on the border. */
export function silhouette(points, owner) {
  const groups = [...new Set(owner)].filter((k) => k >= 0);
  if (groups.length < 2) return NaN;
  let sum = 0, n = 0;
  points.forEach((p, i) => {
    if (owner[i] < 0) return;
    const mean = (k) => { let t = 0, m = 0; points.forEach((q, j) => { if (owner[j] === k && j !== i) { t += gap(p, q); m += 1; } }); return m ? t / m : null; };
    const a = mean(owner[i]), b = Math.min(...groups.filter((k) => k !== owner[i]).map(mean));
    sum += a === null ? 0 : (b - a) / Math.max(a, b); n += 1;
  });
  return sum / n;
}

/* Gaussian mixture: soft membership. Each group has a centre, a covariance and a share of the points. */
export const startMixture = (centres, spread = 1) => centres.map((c) => ({ x: c.x, y: c.y, xx: spread, xy: 0, yy: spread, share: 1 / centres.length }));
export function density(g, x, y) {
  const det = g.xx * g.yy - g.xy ** 2, dx = x - g.x, dy = y - g.y;
  return Math.exp(-0.5 * ((g.yy * dx * dx - 2 * g.xy * dx * dy + g.xx * dy * dy) / det)) / (2 * Math.PI * Math.sqrt(det));
}
export const membership = (groups, p) => { const v = groups.map((g) => g.share * density(g, p.x, p.y)), t = v.reduce((a, b) => a + b, 0); return t > 1e-300 ? v.map((q) => q / t) : groups.map((_, k) => (k === nearest(p, groups) ? 1 : 0)); };
export function em(points, groups, floor = 0.02) {
  const r = points.map((p) => membership(groups, p));
  return groups.map((g, k) => {
    const n = r.reduce((t, q) => t + q[k], 0);
    if (n < 1e-6) return { ...g, share: 1e-6 };
    const mean = (f) => points.reduce((t, p, i) => t + r[i][k] * f(p), 0) / n, x = mean((p) => p.x), y = mean((p) => p.y);
    return { x, y, xx: mean((p) => (p.x - x) ** 2) + floor, xy: mean((p) => (p.x - x) * (p.y - y)), yy: mean((p) => (p.y - y) ** 2) + floor, share: n / points.length };
  });
}
export const logLikelihood = (points, groups) => points.reduce((t, p) => t + Math.log(Math.max(1e-300, groups.reduce((q, g) => q + g.share * density(g, p.x, p.y), 0))), 0);

/** DBSCAN. Returns a group per point (-1 is noise), which points are cores, and the order of discovery for replaying. */
export function dbscan(points, eps, need) {
  const near = points.map((p) => points.flatMap((q, j) => (gap(p, q) <= eps ? [j] : []))), core = near.map((l) => l.length >= need);
  const owner = Array(points.length).fill(-1), order = [];
  let k = 0;
  points.forEach((_, i) => {
    if (!core[i] || owner[i] !== -1) return;
    const queue = [i]; owner[i] = k; order.push(i);
    for (let q = 0; q < queue.length; q += 1) { if (!core[queue[q]]) continue; for (const j of near[queue[q]]) if (owner[j] === -1) { owner[j] = k; order.push(j); queue.push(j); } }
    k += 1;
  });
  return { owner, core, order, groups: k };
}

/** Joins the two closest groups again and again. Returns the list of joins, with the distance of each. */
export function merge(points, linkage = 'average') {
  const n = points.length, D = points.map((p) => points.map((q) => gap(p, q))), alive = new Map(points.map((_, i) => [i, { id: i, size: 1 }])), joins = [];
  const dist = new Map(); const key = (a, b) => (a < b ? `${a},${b}` : `${b},${a}`);
  for (let i = 0; i < n; i += 1) for (let j = i + 1; j < n; j += 1) dist.set(key(i, j), D[i][j]);
  for (let id = n; alive.size > 1; id += 1) {
    let best = null, ids = [...alive.keys()];
    for (let a = 0; a < ids.length; a += 1) for (let b = a + 1; b < ids.length; b += 1) { const d = dist.get(key(ids[a], ids[b])); if (!best || d < best.d) best = { a: ids[a], b: ids[b], d }; }
    const { a, b, d } = best, na = alive.get(a).size, nb = alive.get(b).size;
    alive.delete(a); alive.delete(b);
    for (const c of alive.keys()) {
      const x = dist.get(key(a, c)), y = dist.get(key(b, c)), nc = alive.get(c).size;
      dist.set(key(id, c), linkage === 'single' ? Math.min(x, y) : linkage === 'complete' ? Math.max(x, y) : linkage === 'ward' ? Math.sqrt(((na + nc) * x * x + (nb + nc) * y * y - nc * d * d) / (na + nb + nc)) : (na * x + nb * y) / (na + nb));
    }
    alive.set(id, { id, size: na + nb }); joins.push({ id, a, b, d, size: na + nb });
  }
  return joins;
}
/** Groups left when every join longer than `height` is undone. */
export function cutAt(n, joins, height) {
  const parent = new Map(); const root = (i) => { while (parent.has(i)) i = parent.get(i); return i; };
  joins.forEach((j) => { if (j.d <= height) { parent.set(j.a, j.id); parent.set(j.b, j.id); } });
  const names = new Map();
  return Array.from({ length: n }, (_, i) => { const r = root(i); if (!names.has(r)) names.set(r, names.size); return names.get(r); });
}
