// Looking for good settings when every try is expensive: grid, random, and Bayesian optimization.
/** Lower-triangular square root of a positive definite matrix. */
export function cholesky(A) {
  const n = A.length, L = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i += 1) for (let j = 0; j <= i; j += 1) { let t = A[i][j]; for (let k = 0; k < j; k += 1) t -= L[i][k] * L[j][k]; L[i][j] = i === j ? Math.sqrt(Math.max(1e-12, t)) : t / L[j][j]; }
  return L;
}
const forward = (L, b) => { const x = []; for (let i = 0; i < b.length; i += 1) { let t = b[i]; for (let k = 0; k < i; k += 1) t -= L[i][k] * x[k]; x.push(t / L[i][i]); } return x; };
const backward = (L, b) => { const n = b.length, x = Array(n); for (let i = n - 1; i >= 0; i -= 1) { let t = b[i]; for (let k = i + 1; k < n; k += 1) t -= L[k][i] * x[k]; x[i] = t / L[i][i]; } return x; };
const similar = (a, b, reach) => Math.exp(-0.5 * a.reduce((t, v, j) => t + ((v - b[j]) / reach) ** 2, 0));

/** Gaussian process regression. Returns q => { mean, sd }: a guess and how unsure it is. */
export function gaussianProcess(X, y, { reach = 0.2, noise = 1e-3 } = {}) {
  const mu = y.reduce((a, b) => a + b, 0) / y.length, scale = Math.sqrt(y.reduce((t, v) => t + (v - mu) ** 2, 0) / y.length) || 1;
  const L = cholesky(X.map((a, i) => X.map((b, j) => similar(a, b, reach) + (i === j ? noise : 0)))), w = backward(L, forward(L, y.map((v) => (v - mu) / scale)));
  return (q) => { const k = X.map((a) => similar(a, q, reach)), v = forward(L, k); return { mean: mu + scale * k.reduce((t, a, i) => t + a * w[i], 0), sd: scale * Math.sqrt(Math.max(0, 1 - v.reduce((t, a) => t + a * a, 0))) }; };
}
const bell = (z) => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
export const below = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), p = bell(z) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z >= 0 ? 1 - p : p; };
/** Expected improvement over the best value so far, for a score that should be high. */
export const improvement = ({ mean, sd }, best) => { if (sd < 1e-9) return Math.max(0, mean - best); const z = (mean - best) / sd; return (mean - best) * below(z) + sd * bell(z); };

/** The score of an imaginary model over two settings, both scaled to 0–1. The second one hardly matters in "one dial". */
export const LANDS = {
  ridge: { name: 'Both dials matter', f: (x, y) => 0.62 + 0.27 * Math.exp(-(((x - 0.68) / 0.16) ** 2 + ((y - 0.32) / 0.2) ** 2)) + 0.13 * Math.exp(-(((x - 0.22) / 0.2) ** 2 + ((y - 0.75) / 0.2) ** 2)) - 0.06 * (x - 0.5) ** 2 },
  one: { name: 'Only one dial matters', f: (x, y) => 0.6 + 0.3 * Math.exp(-(((x - 0.37) / 0.075) ** 2)) + 0.05 * x + 0.008 * Math.sin(5 * y) },
};
const GRID = Array.from({ length: 31 * 31 }, (_, i) => [(i % 31) / 30, Math.floor(i / 31) / 30]);
/** The next place to try. `tries` is a list of { x: [a, b], score }. */
export function propose(method, tries, budget, random) {
  if (method === 'grid') { const side = Math.ceil(Math.sqrt(budget)), i = tries.length; return [((i % side) + 0.5) / side, (Math.floor(i / side) + 0.5) / side]; }
  if (method === 'random' || tries.length < 4) return [random(), random()];
  const says = gaussianProcess(tries.map((t) => t.x), tries.map((t) => t.score)), best = Math.max(...tries.map((t) => t.score));
  let pick = GRID[0], top = -1; for (const q of GRID) { const e = improvement(says(q), best) + 1e-9 * random(); if (e > top) { top = e; pick = q; } }
  return pick;
}
