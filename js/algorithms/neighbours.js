// Finding near points without looking at all of them: a graph of links, in one layer or in several (HNSW, Malkov and Yashunin, 2016).
import { rng, gaussian } from './random.js';

export const gap = (a, b) => { let t = 0; for (let i = 0; i < a.length; i += 1) t += (a[i] - b[i]) ** 2; return t; };

/** Clumps of points between 0 and 1, as real embeddings also lie in clumps. */
export function clumps(count, seed = 3, dims = 2) {
  const r = rng(seed), middles = Array.from({ length: 9 }, () => Array.from({ length: dims }, () => 0.12 + 0.76 * r())), inside = (v) => Math.min(0.985, Math.max(0.015, v));
  return Array.from({ length: count }, (_, i) => (i % 5 === 4 ? Array.from({ length: dims }, () => 0.02 + 0.96 * r()) : middles[Math.floor(r() * 9)].map((m) => inside(m + 0.075 * gaussian(r)))));
}

/** Searches one layer. Starts at `from`, keeps the `width` best points and follows their links until none of them leads closer. */
function layerSearch(points, links, q, from, width, looked) {
  const far = (i) => { const d = gap(points[i], q); looked?.push(i); return d; }, seen = new Set(from), best = from.map((i) => [far(i), i]).sort((a, b) => a[0] - b[0]), open = [...best], steps = [];
  while (open.length) {
    const now = open.shift(); if (best.length >= width && now[0] > best.at(-1)[0]) break;
    steps.push(now[1]);
    for (const i of links[now[1]] || []) {
      if (seen.has(i)) continue; seen.add(i); const d = far(i);
      if (best.length < width || d < best.at(-1)[0]) { const put = (list) => { let k = list.length; while (k && list[k - 1][0] > d) k -= 1; list.splice(k, 0, [d, i]); }; put(best); put(open); if (best.length > width) best.pop(); }
    }
  }
  return { best, steps };
}

/** Builds the graph by inserting one point after another. `most`: links per point, `layers`: false for one single layer. */
export function build(points, { most = 5, layers = true, seed = 7, width = 24 } = {}) {
  const r = rng(seed), scale = 1 / Math.log(Math.max(2, most)), graph = [[]], level = []; let entry = 0;
  /** Takes near points, but skips one that lies closer to a chosen point than to the new one. So the links lead in different directions. */
  const choose = (at, list, limit) => { const out = []; for (const [d, i] of list) { if (out.length >= limit) break; if (out.every((k) => gap(points[k], points[i]) > d)) out.push(i); } for (const [, i] of list) { if (out.length >= Math.min(limit, 2)) break; if (!out.includes(i)) out.push(i); } return out; };
  points.forEach((p, i) => {
    const top = layers ? Math.floor(-Math.log(1 - r()) * scale) : 0, highest = graph.length - 1; level[i] = top; while (graph.length <= top) graph.push([]);
    for (let l = 0; l <= top; l += 1) graph[l][i] = [];
    if (!i) return;
    let from = [entry]; for (let l = highest; l > top; l -= 1) from = [layerSearch(points, graph[l], p, from, 1).best[0][1]];
    for (let l = Math.min(top, highest); l >= 0; l -= 1) {
      const { best } = layerSearch(points, graph[l], p, from, width), limit = l ? most : 2 * most; from = best.map(([, k]) => k);
      for (const k of choose(i, best, most)) { graph[l][i].push(k); graph[l][k].push(i); if (graph[l][k].length > limit) graph[l][k] = choose(k, graph[l][k].map((m) => [gap(points[m], points[k]), m]).sort((a, b) => a[0] - b[0]), limit); }
    }
    if (top > highest) entry = i;
  });
  return { graph, level, entry, points };
}

/** From the entry point down to the bottom layer. `looked` lists every point whose distance was calculated. */
export function find({ graph, entry, points }, q, width = 1) {
  const looked = [], walk = []; let from = [entry];
  for (let l = graph.length - 1; l > 0; l -= 1) { const { best, steps } = layerSearch(points, graph[l], q, from, 1, looked); walk.push(...steps.map((i) => [i, l])); from = [best[0][1]]; }
  const { best, steps } = layerSearch(points, graph[0], q, from, width, looked); walk.push(...steps.map((i) => [i, 0]));
  return { found: best.map(([, i]) => i), looked: [...new Set(looked)], walk };
}
export const nearest = (points, q) => points.reduce((b, p, i) => { const d = gap(p, q); return d < b[0] ? [d, i] : b; }, [Infinity, -1])[1];

/** How often the walk finds the truly nearest point, and how many distances it needs on average. */
export function test(index, count = 300, width = 1, seed = 11) {
  const r = rng(seed), dims = index.points[0].length; let hit = 0, looks = 0;
  for (let i = 0; i < count; i += 1) { const q = Array.from({ length: dims }, () => 0.02 + 0.96 * r()), out = find(index, q, width); hit += out.found[0] === nearest(index.points, q); looks += out.looked.length; }
  return { share: hit / count, looks: looks / count };
}
