// Six classifiers behind one door: fit(points) returns a function (x, y) => probability of class 1.
// Points are { x, y, label } with label 0 or 1.
import { sigmoid } from './logistic-regression.js';
import { growTree, treeShare, growForest, forestShare, boostClasses, boosted } from './tree.js';

const rows = (points) => [points.map((p) => [p.x, p.y]), points.map((p) => p.label)];

/** The k nearest points vote. There is no training: the data is the model. */
export function knn(points, { k = 5 } = {}) {
  return (x, y) => {
    const near = []; // kept sorted and never longer than k
    for (const p of points) {
      const d = (p.x - x) ** 2 + (p.y - y) ** 2;
      if (near.length === k && d >= near[k - 1][0]) continue;
      let i = near.length; while (i && near[i - 1][0] > d) i -= 1;
      near.splice(i, 0, [d, p.label]); if (near.length > k) near.pop();
    }
    return near.reduce((t, q) => t + q[1], 0) / near.length;
  };
}

/** One bell curve per class and feature, multiplied as if the features had nothing to do with each other. */
export function bells(points) {
  return [0, 1].map((k) => {
    const mine = points.filter((p) => p.label === k), n = mine.length;
    const stat = (key) => { const m = mine.reduce((t, p) => t + p[key], 0) / n; return [m, Math.max(1e-3, mine.reduce((t, p) => t + (p[key] - m) ** 2, 0) / n)]; };
    return n ? { prior: n / points.length, x: stat('x'), y: stat('y') } : null;
  });
}
export function naiveBayes(points) {
  const [a, b] = bells(points);
  if (!a || !b) return () => (b ? 1 : 0);
  const log = (c, x, y) => Math.log(c.prior) - 0.5 * (Math.log(c.x[1]) + (x - c.x[0]) ** 2 / c.x[1] + Math.log(c.y[1]) + (y - c.y[0]) ** 2 / c.y[1]);
  return (x, y) => sigmoid(log(b, x, y) - log(a, x, y));
}

/** Newton's method on the log loss, with a small ridge penalty so that separable data stays finite. */
export function logistic(points, { decay = 0.01 } = {}) {
  let w = [0, 0, 0];
  for (let step = 0; step < 25; step += 1) {
    const g = [decay * w[0], decay * w[1], 0], H = [[decay, 0, 0], [0, decay, 0], [0, 0, 1e-9]];
    for (const p of points) {
      const f = [p.x, p.y, 1], q = sigmoid(w[0] * p.x + w[1] * p.y + w[2]);
      for (let i = 0; i < 3; i += 1) { g[i] += (q - p.label) * f[i]; for (let j = 0; j < 3; j += 1) H[i][j] += q * (1 - q) * f[i] * f[j]; }
    }
    const move = solve(H, g);
    w = w.map((v, i) => v - move[i]);
    if (Math.hypot(...move) < 1e-7) break;
  }
  return Object.assign((x, y) => sigmoid(w[0] * x + w[1] * y + w[2]), { w });
}
/** Gaussian elimination with row swaps. */
export function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c += 1) {
    let top = c; for (let r = c + 1; r < n; r += 1) if (Math.abs(M[r][c]) > Math.abs(M[top][c])) top = r;
    [M[c], M[top]] = [M[top], M[c]];
    for (let r = c + 1; r < n; r += 1) { const k = M[r][c] / M[c][c]; for (let j = c; j <= n; j += 1) M[r][j] -= k * M[c][j]; }
  }
  const x = Array(n).fill(0);
  for (let r = n - 1; r >= 0; r -= 1) x[r] = (M[r][n] - M[r].slice(r + 1, n).reduce((t, v, j) => t + v * x[r + 1 + j], 0)) / M[r][r];
  return x;
}

export const KERNELS = {
  linear: () => (a, b) => a.x * b.x + a.y * b.y,
  rbf: ({ gamma = 0.5 }) => (a, b) => Math.exp(-gamma * ((a.x - b.x) ** 2 + (a.y - b.y) ** 2)),
};
/** A support vector machine, trained on the dual one point at a time (coordinate ascent).
    The offset is folded into the kernel as a constant feature, so it is very lightly penalised too. */
export function svm(points, { C = 1, kernel = 'rbf', gamma = 0.5, sweeps = 300 } = {}) {
  const k = KERNELS[kernel]({ gamma }), offset = kernel === 'linear' ? 25 : 1, n = points.length;
  const s = points.map((p) => (p.label ? 1 : -1)), K = points.map((p) => points.map((q) => k(p, q) + offset));
  const alpha = Array(n).fill(0), f = Array(n).fill(0);
  for (let sweep = 0; sweep < sweeps; sweep += 1) {
    let moved = 0;
    for (let i = 0; i < n; i += 1) {
      const next = Math.min(C, Math.max(0, alpha[i] - (s[i] * f[i] - 1) / K[i][i])), change = next - alpha[i];
      if (Math.abs(change) < 1e-9) continue;
      alpha[i] = next; moved = Math.max(moved, Math.abs(change));
      for (let j = 0; j < n; j += 1) f[j] += change * s[i] * K[i][j];
    }
    if (moved < 1e-5 * C) break;
  }
  const held = points.map((p, i) => ({ p, a: alpha[i] * s[i] })).filter((q) => Math.abs(q.a) > 1e-7);
  const score = (x, y) => held.reduce((t, q) => t + q.a * (k(q.p, { x, y }) + offset), 0);
  // The score is a distance, not a probability. It is squeezed here only so that it can be coloured.
  return Object.assign((x, y) => sigmoid(2 * score(x, y)), { score, support: held.map((q) => q.p) });
}

export const CLASSIFIERS = {
  logistic: { name: 'Logistic regression', lesson: 'logistic-regression', fit: (p, o) => logistic(p, o), dials: [] },
  knn: { name: 'Nearest neighbours', lesson: 'k-nearest-neighbours', fit: (p, o) => knn(p, { k: Math.min(p.length, o.k) }), dials: [['k', 'Neighbours k', 1, 31, 2, 5]] },
  bayes: { name: 'Naive Bayes', lesson: 'naive-bayes', fit: (p) => naiveBayes(p), dials: [] },
  tree: { name: 'Decision tree', lesson: 'decision-trees', fit: (p, o) => { const t = growTree(...rows(p), { depth: o.depth }); return Object.assign((x, y) => treeShare(t, [x, y]), { tree: t }); }, dials: [['depth', 'Depth', 1, 12, 1, 4]] },
  forest: { name: 'Random forest', lesson: 'random-forests', fit: (p, o) => { const t = growForest(...rows(p), { trees: o.trees, tryFeatures: 1 }); return (x, y) => forestShare(t, [x, y]); }, dials: [['trees', 'Trees', 1, 80, 1, 30]] },
  boosting: { name: 'Gradient boosting', lesson: 'gradient-boosting', fit: (p, o) => { const t = boostClasses(...rows(p), { rounds: o.rounds, rate: 0.3 }); return (x, y) => sigmoid(boosted(t, [x, y])); }, dials: [['rounds', 'Rounds', 1, 100, 1, 30]] },
  svm: { name: 'Support vector machine', lesson: 'support-vector-machines', fit: (p, o) => svm(p, { C: 10 ** o.logC, gamma: 10 ** o.logGamma }), dials: [['logC', 'Strictness C', -1.5, 3, 0.1, 0.5], ['logGamma', 'Reach γ (higher is shorter)', -1.5, 1.2, 0.1, -0.3]] },
};
export const defaults = (id) => Object.fromEntries(CLASSIFIERS[id].dials.map((d) => [d[0], d[5]]));
export const accuracy = (model, points) => points.filter((p) => (model(p.x, p.y) > 0.5 ? 1 : 0) === p.label).length / points.length;
