// Linear models on tables with any number of columns. A table is an array of rows.
import { solve } from './classifiers.js';
import { sigmoid } from './logistic-regression.js';
import { soft } from './polynomial.js';

const dot = (w, row) => row.reduce((t, v, j) => t + v * w[j + 1], w[0]);
/** Predictions of a linear model. w[0] is the constant. */
export const linearly = (w, X) => X.map((row) => dot(w, row));

/** Solves the weighted normal equations. The constant is not penalised. */
function normal(X, y, weight, decay) {
  const d = X[0].length + 1, A = Array.from({ length: d }, () => Array(d).fill(0)), b = Array(d).fill(0);
  X.forEach((row, i) => { const r = [1, ...row], k = weight ? weight[i] : 1; for (let p = 0; p < d; p += 1) { b[p] += k * r[p] * y[i]; for (let q = p; q < d; q += 1) A[p][q] += k * r[p] * r[q]; } });
  for (let p = 0; p < d; p += 1) { for (let q = 0; q < p; q += 1) A[p][q] = A[q][p]; if (p) A[p][p] += decay + 1e-9; }
  return solve(A, b);
}
/** Least squares, with an optional ridge penalty. */
export const leastSquares = (X, y, decay = 0) => normal(X, y, null, decay);

/** Logistic regression by Newton steps. Each step is a weighted least-squares problem. */
export function logistic(X, y, decay = 0.1, steps = 12) {
  let w = Array(X[0].length + 1).fill(0);
  for (let s = 0; s < steps; s += 1) {
    const p = linearly(w, X).map(sigmoid), k = p.map((q) => Math.max(1e-5, q * (1 - q)));
    const next = normal(X, linearly(w, X).map((z, i) => z + (y[i] - p[i]) / k[i]), k, decay);
    const moved = Math.max(...next.map((v, j) => Math.abs(v - w[j]))); w = next; if (moved < 1e-6) break;
  }
  return w;
}

/** Lasso with the penalty of scikit-learn: squared error / 2n + strength * sum |w|. */
export function lassoTable(X, y, strength, sweeps = 400) {
  const n = X.length, d = X[0].length, mean = y.reduce((a, b) => a + b, 0) / n, centre = Array.from({ length: d }, (_, j) => X.reduce((t, r) => t + r[j], 0) / n);
  const Z = X.map((r) => r.map((v, j) => v - centre[j])), size = centre.map((_, j) => Z.reduce((t, r) => t + r[j] ** 2, 0)), w = Array(d).fill(0), rest = y.map((v) => v - mean);
  for (let s = 0; s < sweeps; s += 1) {
    let moved = 0;
    for (let j = 0; j < d; j += 1) {
      let rho = 0; for (let i = 0; i < n; i += 1) rho += Z[i][j] * (rest[i] + w[j] * Z[i][j]);
      const next = size[j] ? soft(rho, strength * n) / size[j] : 0, change = next - w[j];
      if (change) { for (let i = 0; i < n; i += 1) rest[i] -= change * Z[i][j]; w[j] = next; moved = Math.max(moved, Math.abs(change)); }
    }
    if (moved < 1e-7) break;
  }
  return [mean - w.reduce((t, v, j) => t + v * centre[j], 0), ...w];
}

export function correlation(a, b) {
  const n = a.length, ma = a.reduce((t, v) => t + v, 0) / n, mb = b.reduce((t, v) => t + v, 0) / n; let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < n; i += 1) { ab += (a[i] - ma) * (b[i] - mb); aa += (a[i] - ma) ** 2; bb += (b[i] - mb) ** 2; }
  return aa && bb ? ab / Math.sqrt(aa * bb) : 0;
}
export const squaredError = (guess, y) => guess.reduce((t, g, i) => t + (g - y[i]) ** 2, 0) / y.length;
