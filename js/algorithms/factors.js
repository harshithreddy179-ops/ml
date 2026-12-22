// Matrix factorization: a rating is an average, two habits, and a dot product of two short vectors.
import { rng, gaussian } from './random.js';

export function start(people, films, size, seed = 1) {
  const r = rng(seed), rows = (n) => Array.from({ length: n }, () => Array.from({ length: size }, () => 0.15 * gaussian(r)));
  return { mu: 0, a: Array(people).fill(0), b: Array(films).fill(0), P: rows(people), Q: rows(films) };
}
export const guess = (m, u, i) => m.mu + m.a[u] + m.b[i] + m.P[u].reduce((t, v, k) => t + v * m.Q[i][k], 0);
export const rmse = (m, list) => Math.sqrt(list.reduce((t, [u, i, r]) => t + (r - guess(m, u, i)) ** 2, 0) / Math.max(1, list.length));
/** One pass of stochastic gradient descent over ratings [person, film, stars]. */
export function pass(m, list, { rate = 0.03, decay = 0.05, random = Math.random } = {}) {
  m.mu ||= list.reduce((t, r) => t + r[2], 0) / list.length;
  const order = list.map((_, i) => i); for (let i = order.length - 1; i > 0; i -= 1) { const k = Math.floor(random() * (i + 1)); [order[i], order[k]] = [order[k], order[i]]; }
  for (const o of order) {
    const [u, i, r] = list[o], e = r - guess(m, u, i), p = m.P[u], q = m.Q[i];
    m.a[u] += rate * (e - decay * m.a[u]); m.b[i] += rate * (e - decay * m.b[i]);
    for (let k = 0; k < p.length; k += 1) { const pk = p[k]; p[k] += rate * (e * q[k] - decay * pk); q[k] += rate * (e * pk - decay * q[k]); }
  }
}
export const cosine = (a, b) => { let d = 0, x = 0, y = 0; for (let k = 0; k < a.length; k += 1) { d += a[k] * b[k]; x += a[k] ** 2; y += b[k] ** 2; } return d / (Math.sqrt(x * y) || 1); };
/** Quality of a ranked list, against the best possible order of the same grades. */
export function ndcg(grades, k = grades.length) { const dcg = (g) => g.slice(0, k).reduce((t, v, i) => t + (2 ** v - 1) / Math.log2(i + 2), 0); const best = dcg([...grades].sort((a, b) => b - a)); return best ? dcg(grades) / best : 0; }
