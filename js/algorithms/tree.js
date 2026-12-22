// Decision trees grown one question at a time, and the two ways of combining many of them.
// X is a list of rows, y a list of class numbers (classification) or plain numbers (regression).
import { rng } from './random.js';

const counts = (y, rows, classes) => { const c = Array(classes).fill(0); for (const i of rows) c[y[i]] += 1; return c; };
export const IMPURITY = {
  gini: (c, n) => 1 - c.reduce((t, k) => t + (k / n) ** 2, 0),
  entropy: (c, n) => -c.reduce((t, k) => (k ? t + (k / n) * Math.log2(k / n) : t), 0),
};
export const impurity = (y, rows, classes, kind = 'gini') => (rows.length ? IMPURITY[kind](counts(y, rows, classes), rows.length) : 0);

/** How much one question reduces impurity. Rows with x[feature] < cut go left. */
export function gain(X, y, rows, feature, cut, classes, kind = 'gini') {
  const left = rows.filter((i) => X[i][feature] < cut), right = rows.filter((i) => X[i][feature] >= cut), n = rows.length;
  const before = impurity(y, rows, classes, kind);
  const after = (left.length / n) * impurity(y, left, classes, kind) + (right.length / n) * impurity(y, right, classes, kind);
  return { gain: before - after, before, after, left, right };
}

/** The best question for these rows, found by sorting each feature once and moving the cut along it. */
export function bestSplit(X, y, rows, { classes = 2, kind = 'gini', features = null, minLeaf = 1 } = {}) {
  const n = rows.length, total = counts(y, rows, classes), measure = IMPURITY[kind], before = measure(total, n);
  let best = null;
  for (const f of features || X[0].map((_, i) => i)) {
    const sorted = [...rows].sort((a, b) => X[a][f] - X[b][f]), left = Array(classes).fill(0), right = [...total];
    for (let i = 0; i < n - 1; i += 1) {
      left[y[sorted[i]]] += 1; right[y[sorted[i]]] -= 1;
      const a = X[sorted[i]][f], b = X[sorted[i + 1]][f];
      if (a === b || i + 1 < minLeaf || n - i - 1 < minLeaf) continue;
      const won = before - ((i + 1) / n) * measure(left, i + 1) - ((n - i - 1) / n) * measure(right, n - i - 1);
      if (won > (best?.gain ?? 1e-9)) best = { feature: f, cut: (a + b) / 2, gain: won };
    }
  }
  return best;
}

export function growTree(X, y, { classes = 2, depth = 3, kind = 'gini', minLeaf = 1, rows = X.map((_, i) => i), pick = null } = {}) {
  const c = counts(y, rows, classes), node = { rows: rows.length, counts: c, says: c.indexOf(Math.max(...c)), impurity: rows.length ? IMPURITY[kind](c, rows.length) : 0 };
  if (depth <= 0 || node.impurity === 0) return node;
  const split = bestSplit(X, y, rows, { classes, kind, minLeaf, features: pick?.() });
  if (!split) return node;
  const go = (side) => growTree(X, y, { classes, depth: depth - 1, kind, minLeaf, pick, rows: rows.filter((i) => (X[i][split.feature] < split.cut) === side) });
  return Object.assign(node, split, { left: go(true), right: go(false) });
}
export const leafOf = (node, x) => { while (node.left) node = x[node.feature] < node.cut ? node.left : node.right; return node; };
export const treeSays = (node, x) => leafOf(node, x).says;
export const treeShare = (node, x, k = 1) => { const leaf = leafOf(node, x); return leaf.counts[k] / leaf.rows; };
export const treeSize = (node) => (node.left ? treeSize(node.left) + treeSize(node.right) : 1);

/** Bagging plus a random choice of features at every question. */
export function growForest(X, y, { trees = 40, depth = 8, classes = 2, tryFeatures = Math.max(1, Math.round(Math.sqrt(X[0].length))), seed = 1 } = {}) {
  const random = rng(seed), d = X[0].length;
  return Array.from({ length: trees }, () => {
    const rows = X.map(() => Math.floor(random() * X.length));
    const pick = () => { const all = Array.from({ length: d }, (_, i) => i); while (all.length > tryFeatures) all.splice(Math.floor(random() * all.length), 1); return all; };
    return growTree(X, y, { classes, depth, rows, pick });
  });
}
export const forestShare = (forest, x, k = 1) => forest.reduce((t, tree) => t + treeShare(tree, x, k), 0) / forest.length;

/* Regression trees, fitted to numbers by reducing squared error. Boosting is made of these. */
export function growRegression(X, y, { depth = 1, minLeaf = 1, rows = X.map((_, i) => i) } = {}) {
  const n = rows.length, sum = rows.reduce((t, i) => t + y[i], 0), node = { rows: n, members: rows, value: n ? sum / n : 0 };
  if (depth <= 0 || n < 2 * minLeaf) return node;
  let best = null;
  for (let f = 0; f < X[0].length; f += 1) {
    const sorted = [...rows].sort((a, b) => X[a][f] - X[b][f]);
    let left = 0;
    for (let i = 0; i < n - 1; i += 1) {
      left += y[sorted[i]];
      const a = X[sorted[i]][f], b = X[sorted[i + 1]][f];
      if (a === b || i + 1 < minLeaf || n - i - 1 < minLeaf) continue;
      const won = left ** 2 / (i + 1) + (sum - left) ** 2 / (n - i - 1) - sum ** 2 / n; // drop in squared error
      if (won > (best?.gain ?? 1e-9)) best = { feature: f, cut: (a + b) / 2, gain: won };
    }
  }
  if (!best) return node;
  const go = (side) => growRegression(X, y, { depth: depth - 1, minLeaf, rows: rows.filter((i) => (X[i][best.feature] < best.cut) === side) });
  return Object.assign(node, best, { left: go(true), right: go(false) });
}
const value = (node, x) => leafOf(node, x).value;

/** Gradient boosting for squared error: every tree is fitted to what is still missing. */
export function boost(X, y, { rounds = 50, rate = 0.1, depth = 1, minLeaf = 1 } = {}) {
  const start = y.reduce((a, b) => a + b, 0) / y.length, trees = [], now = y.map(() => start);
  for (let r = 0; r < rounds; r += 1) {
    const tree = growRegression(X, y.map((v, i) => v - now[i]), { depth, minLeaf });
    trees.push(tree);
    X.forEach((x, i) => { now[i] += rate * value(tree, x); });
  }
  return { start, rate, trees };
}
export const boosted = (model, x, upto = model.trees.length) => { let v = model.start; for (let i = 0; i < upto; i += 1) v += model.rate * value(model.trees[i], x); return v; };

/** Gradient boosting for two classes. Trees work on the log-odds; each leaf takes one Newton step. */
export function boostClasses(X, y, { rounds = 40, rate = 0.3, depth = 2, minLeaf = 2 } = {}) {
  const share = Math.min(0.99, Math.max(0.01, y.reduce((a, b) => a + b, 0) / y.length)), start = Math.log(share / (1 - share));
  const trees = [], now = y.map(() => start), squash = (z) => 1 / (1 + Math.exp(-z));
  for (let r = 0; r < rounds; r += 1) {
    const p = now.map(squash), rest = y.map((v, i) => v - p[i]), tree = growRegression(X, rest, { depth, minLeaf });
    const fix = (node) => { if (node.left) { fix(node.left); fix(node.right); return; } const top = node.members.reduce((t, i) => t + rest[i], 0), bottom = node.members.reduce((t, i) => t + p[i] * (1 - p[i]), 0); node.value = Math.max(-4, Math.min(4, top / Math.max(bottom, 1e-6))); };
    fix(tree); trees.push(tree);
    X.forEach((x, i) => { now[i] += rate * value(tree, x); });
  }
  return { start, rate, trees };
}
