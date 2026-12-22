// Curves made of powers, and two ways to keep them calm.
import { solve } from './classifiers.js';

/** Powers of x after mapping [0, 10] onto [-1, 1], which keeps high powers from exploding. */
export const powers = (x, degree) => { const u = x / 5 - 1, out = [1]; for (let k = 1; k <= degree; k += 1) out.push(out[k - 1] * u); return out; };
export const curveAt = (w, x) => powers(x, w.length - 1).reduce((t, p, i) => t + p * w[i], 0);
export const mse = (w, points) => points.reduce((t, [x, y]) => t + (curveAt(w, x) - y) ** 2, 0) / points.length;

/** Ridge: (XᵀX + λI) w = Xᵀy. The constant is not penalised. */
export function ridge(points, degree, lambda = 0) {
  const X = points.map(([x]) => powers(x, degree)), d = degree + 1;
  const A = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (__, j) => X.reduce((t, r) => t + r[i] * r[j], 0) + (i === j ? (i ? lambda + 1e-9 : 1e-12) : 0)));
  return solve(A, A.map((_, i) => X.reduce((t, r, n) => t + r[i] * points[n][1], 0)));
}
/** Lasso, one weight at a time. Each is pulled towards zero, and stops exactly there if it is small. */
export function lasso(points, degree, lambda, sweeps = 2000) {
  const X = points.map(([x]) => powers(x, degree)), w = Array(degree + 1).fill(0), rest = points.map((p) => p[1]);
  for (let s = 0; s < sweeps; s += 1) {
    let moved = 0;
    for (let j = 0; j <= degree; j += 1) {
      let rho = 0, z = 0;
      X.forEach((r, i) => { rho += r[j] * (rest[i] + w[j] * r[j]); z += r[j] ** 2; });
      const next = j ? soft(rho, lambda / 2) / z : rho / z, change = next - w[j];
      if (change) { X.forEach((r, i) => { rest[i] -= change * r[j]; }); w[j] = next; moved = Math.max(moved, Math.abs(change)); }
    }
    if (moved < 1e-7) break;
  }
  return w;
}
export const soft = (v, t) => Math.sign(v) * Math.max(0, Math.abs(v) - t);
