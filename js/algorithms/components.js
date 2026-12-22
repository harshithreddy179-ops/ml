// Principal component analysis and t-SNE.
import { rng, gaussian } from './random.js';

export const meanRow = (X) => X[0].map((_, j) => X.reduce((t, r) => t + r[j], 0) / X.length);
export function covariance(X, mu = meanRow(X)) {
  const d = mu.length, C = Array.from({ length: d }, () => new Float64Array(d));
  for (const r of X) for (let i = 0; i < d; i += 1) { const a = r[i] - mu[i]; if (a) for (let j = i; j < d; j += 1) C[i][j] += a * (r[j] - mu[j]); }
  for (let i = 0; i < d; i += 1) for (let j = i; j < d; j += 1) C[j][i] = C[i][j] /= X.length;
  return C;
}
/** Eigenvalues and eigenvectors of a symmetric matrix by Jacobi rotations, largest first. */
export function eigen(C, sweeps = 30) {
  const n = C.length, A = C.map((r) => Float64Array.from(r)), V = A.map((_, i) => { const r = new Float64Array(n); r[i] = 1; return r; });
  for (let s = 0; s < sweeps; s += 1) {
    let off = 0;
    for (let p = 0; p < n; p += 1) for (let q = p + 1; q < n; q += 1) {
      off += A[p][q] ** 2;
      if (Math.abs(A[p][q]) < 1e-14) continue;
      const t0 = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(t0 || 1) / (Math.abs(t0) + Math.sqrt(t0 * t0 + 1)), c = 1 / Math.sqrt(t * t + 1), sn = t * c;
      for (let k = 0; k < n; k += 1) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - sn * b; A[k][q] = sn * a + c * b; }
      for (let k = 0; k < n; k += 1) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - sn * b; A[q][k] = sn * a + c * b; }
      for (let k = 0; k < n; k += 1) { const a = V[p][k], b = V[q][k]; V[p][k] = c * a - sn * b; V[q][k] = sn * a + c * b; }
    }
    if (off < 1e-18) break;
  }
  return A.map((r, i) => ({ value: r[i], vector: [...V[i]] })).sort((a, b) => b.value - a.value);
}
export function pca(X) { const mean = meanRow(X), parts = eigen(covariance(X, mean)), total = parts.reduce((t, p) => t + Math.max(0, p.value), 0); return { mean, parts, share: parts.map((p) => Math.max(0, p.value) / total) }; }
export const project = (model, x, k) => model.parts.slice(0, k).map((p) => p.vector.reduce((t, v, j) => t + v * (x[j] - model.mean[j]), 0));
export const rebuild = (model, codes) => model.mean.map((m, j) => m + codes.reduce((t, c, i) => t + c * model.parts[i].vector[j], 0));

/** Exact t-SNE, small enough for a few hundred points. Call step() repeatedly. */
export function tsne(X, { perplexity = 20, seed = 1 } = {}) {
  const n = X.length, random = rng(seed), D = new Float64Array(n * n), P = new Float64Array(n * n);
  for (let i = 0; i < n; i += 1) for (let j = i + 1; j < n; j += 1) { let d = 0; for (let k = 0; k < X[i].length; k += 1) d += (X[i][k] - X[j][k]) ** 2; D[i * n + j] = D[j * n + i] = d; }
  const goal = Math.log(perplexity);
  for (let i = 0; i < n; i += 1) { // choose each point's own width so that it has `perplexity` effective neighbours
    let lo = 0, hi = Infinity, beta = 1, row;
    for (let t = 0; t < 60; t += 1) {
      let sum = 0, h = 0; row = new Float64Array(n); let least = Infinity;
      for (let j = 0; j < n; j += 1) if (j !== i) least = Math.min(least, D[i * n + j]);
      for (let j = 0; j < n; j += 1) if (j !== i) { row[j] = Math.exp(-beta * (D[i * n + j] - least)); sum += row[j]; }
      for (let j = 0; j < n; j += 1) if (row[j]) { row[j] /= sum; if (row[j] > 1e-12) h -= row[j] * Math.log(row[j]); }
      if (Math.abs(h - goal) < 1e-4) break;
      if (h > goal) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; } else { hi = beta; beta = (beta + lo) / 2; }
    }
    for (let j = 0; j < n; j += 1) P[i * n + j] = row[j];
  }
  for (let i = 0; i < n; i += 1) for (let j = i + 1; j < n; j += 1) P[i * n + j] = P[j * n + i] = Math.max(1e-12, (P[i * n + j] + P[j * n + i]) / (2 * n));
  const Y = Float64Array.from({ length: 2 * n }, () => 1e-2 * gaussian(random)), V = new Float64Array(2 * n), G = new Float64Array(2 * n).fill(1), Q = new Float64Array(n * n), rate = Math.max(n / 12 / 4, 50) ;
  const state = { Y, n, t: 0, loss: 0, step() {
    const push = state.t < 100 ? 4 : 1, keep = state.t < 100 ? 0.5 : 0.8;
    let sum = 0, loss = 0;
    for (let i = 0; i < n; i += 1) for (let j = i + 1; j < n; j += 1) { const q = 1 / (1 + (Y[2 * i] - Y[2 * j]) ** 2 + (Y[2 * i + 1] - Y[2 * j + 1]) ** 2); Q[i * n + j] = Q[j * n + i] = q; sum += 2 * q; }
    for (let i = 0; i < n; i += 1) {
      let gx = 0, gy = 0;
      for (let j = 0; j < n; j += 1) if (j !== i) { const q = Q[i * n + j], share = Math.max(1e-12, q / sum), p = P[i * n + j], f = (push * p - share) * q; gx += f * (Y[2 * i] - Y[2 * j]); gy += f * (Y[2 * i + 1] - Y[2 * j + 1]); loss += p * Math.log(p / share); }
      [gx, gy].forEach((g, k) => { const m = 2 * i + k; g *= 4; G[m] = Math.max(0.01, Math.sign(g) === Math.sign(V[m]) ? G[m] * 0.8 : G[m] + 0.2); V[m] = keep * V[m] - rate * G[m] * g; });
    }
    let mx = 0, my = 0; for (let i = 0; i < n; i += 1) { Y[2 * i] += V[2 * i]; Y[2 * i + 1] += V[2 * i + 1]; mx += Y[2 * i] / n; my += Y[2 * i + 1] / n; }
    for (let i = 0; i < n; i += 1) { Y[2 * i] -= mx; Y[2 * i + 1] -= my; }
    state.t += 1; state.loss = loss; return loss;
  } };
  return state;
}
