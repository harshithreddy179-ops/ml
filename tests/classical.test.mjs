// The site's own classical algorithms against scikit-learn and SciPy (see make_reference.py).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as C from '../js/algorithms/classifiers.js';
import * as T from '../js/algorithms/tree.js';
import * as P from '../js/algorithms/polynomial.js';
import * as K from '../js/algorithms/clusters.js';
import * as Q from '../js/algorithms/components.js';
import * as M from '../js/algorithms/metrics.js';
import { rng, gaussian } from '../js/algorithms/random.js';

const ref = JSON.parse(readFileSync(new URL('./reference.json', import.meta.url)));
const { points, grid } = ref, X = points.map((p) => [p.x, p.y]), y = points.map((p) => p.label), start = points.slice(0, 3).map(({ x, y: v }) => ({ x, y: v }));
const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} is not within ${eps} of ${b}`);
const all = (a, b, eps) => { assert.equal(a.length, b.length); a.forEach((v, i) => near(v, b[i], eps)); };

test('nearest neighbours match scikit-learn', () => all(grid.map((g) => C.knn(points, { k: 5 })(...g)), ref.knn, 1e-6));
test('naive Bayes matches scikit-learn', () => { const model = C.naiveBayes(points); all(grid.map((g) => model(...g)), ref.bayes, 1e-4); });
test('support vector machine: same side everywhere, scores close', () => {
  const model = C.svm(points, { C: 2, gamma: 0.5 }), mine = grid.map((g) => model.score(...g));
  mine.forEach((v, i) => { if (Math.abs(ref.svm[i]) > 0.05) assert.equal(Math.sign(v), Math.sign(ref.svm[i])); });
  near(mine.reduce((t, v, i) => t + Math.abs(v - ref.svm[i]), 0) / mine.length, 0, 0.03);
});
test('decision tree: splits as scikit-learn does', () => { const tree = T.growTree(X, y, { depth: 3 }); all(grid.map((g) => T.treeShare(tree, g)), ref.tree, 1e-6); });
test('impurity: the numbers in the lesson', () => {
  near(T.IMPURITY.gini([3, 1], 4), 0.375); near(T.IMPURITY.entropy([80, 20], 100), 0.7219, 1e-4); near(T.IMPURITY.entropy([5, 0], 5), 0);
});
test('forest: reproducible, fits its data, and stays between 0 and 1', () => {
  const a = T.growForest(X, y, { trees: 30 }), b = T.growForest(X, y, { trees: 30 });
  X.forEach((x) => { const s = T.forestShare(a, x); assert.equal(s, T.forestShare(b, x)); assert.ok(s >= 0 && s <= 1); });
  assert.ok(X.filter((x, i) => (T.forestShare(a, x) > 0.5) === (y[i] === 1)).length / X.length > 0.95);
});
test('boosting: regression matches scikit-learn, and more rounds never fit the training data worse', () => {
  const x = ref.line.map((p) => [p[0]]), t = ref.line.map((p) => p[1]), model = T.boost(x, t, { rounds: 30, rate: 0.2, depth: 2 });
  all(x.map((v) => T.boosted(model, v)), ref.boosted, 1e-6);
  const error = (n) => x.reduce((s, v, i) => s + (T.boosted(model, v, n) - t[i]) ** 2, 0);
  for (let n = 1; n <= 30; n += 1) assert.ok(error(n) <= error(n - 1) + 1e-9);
});
test('ridge and lasso match scikit-learn', () => {
  all(P.ridge(ref.line, 6, 0.5), ref.ridge, 1e-6);
  all(P.lasso(ref.line, 6, 2 * ref.line.length * 0.5), ref.lasso, 1e-3);
});
test('k-means: inertia and silhouette match, and no step makes it worse', () => {
  const out = K.kmeans(points, start); near(out.inertia, ref.inertia, 1e-6); near(K.silhouette(points, out.owner), ref.silhouette, 1e-6);
  let centres = start, last = Infinity;
  for (let i = 0; i < 12; i += 1) { const owner = K.assign(points, centres), now = K.inertia(points, owner, centres); assert.ok(now <= last + 1e-9); last = now; centres = K.recentre(points, owner, centres); }
});
test('density clustering finds the same groups and the same strays', () => {
  const mine = K.dbscan(points, 0.6, 4).owner, pair = new Map();
  mine.forEach((g, i) => { if (!pair.has(g)) pair.set(g, ref.dbscan[i]); assert.equal(pair.get(g), ref.dbscan[i]); });
  assert.equal(new Set(mine).size, new Set(ref.dbscan).size);
});
test('hierarchical clustering: four linkages match SciPy', () => { for (const [kind, joins] of Object.entries(ref.joins)) all(K.merge(points, kind).map((j) => j.d), joins, 1e-6); });
test('Gaussian mixture: likelihood never falls, and reaches scikit-learn’s', () => {
  let groups = K.startMixture(start), last = -Infinity;
  for (let i = 0; i < 800; i += 1) { groups = K.em(points, groups, 0); const now = K.logLikelihood(points, groups); assert.ok(now >= last - 1e-6); last = now; }
  assert.ok(last >= ref.likelihood - 2, `${last} against ${ref.likelihood}`);
});
test('principal components: variances match, and all of them rebuild the data', () => {
  const model = Q.pca(ref.wide); { const total = ref.variance.reduce((a, b) => a + b); all(model.share, ref.variance.map((v) => v / total), 1e-8); }
  const row = ref.wide[3]; all(Q.rebuild(model, Q.project(model, row, 4)), row, 1e-8);
});
test('t-SNE pulls two far apart groups to two places', () => {
  const r = rng(3), data = Array.from({ length: 40 }, (_, i) => Array.from({ length: 5 }, () => gaussian(r) + (i < 20 ? 0 : 12)));
  const map = Q.tsne(data, { perplexity: 8 }); for (let i = 0; i < 300; i += 1) map.step();
  const at = (i) => [map.Y[2 * i], map.Y[2 * i + 1]], d = (a, b) => Math.hypot(at(a)[0] - at(b)[0], at(a)[1] - at(b)[1]);
  for (let i = 0; i < 40; i += 1) { let best = -1; for (let j = 0; j < 40; j += 1) if (j !== i && (best < 0 || d(i, j) < d(i, best))) best = j; assert.equal(best < 20, i < 20); }
});
test('metrics: area under the curve matches, and the worked numbers hold', () => {
  near(M.auc(ref.scores.map((s, i) => ({ s, y: y[i] }))), ref.auc, 1e-9);
  const c = { tp: 45, fp: 15, fn: 5, tn: 935 }; near(M.precision(c), 0.75); near(M.recall(c), 0.9); near(M.f1(c), 0.81818, 1e-4);
});
