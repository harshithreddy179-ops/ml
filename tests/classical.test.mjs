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
import * as H from '../js/algorithms/calibration.js';
import * as S from '../js/algorithms/series.js';
import * as G from '../js/algorithms/search.js';
import * as F from '../js/algorithms/factors.js';
import * as L from '../js/algorithms/columns.js';
import * as R from '../js/algorithms/ranking.js';
import { shapley, shuffled, walk } from '../js/algorithms/shapley.js';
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

test('calibration: both repairs, the curve and the Brier score match scikit-learn', () => {
  const { p, y: came, platt, at, isotonic, brier, said, often } = ref.promises, items = p.map((v, i) => ({ p: v, y: came[i] })), curve = H.platt(items), steps = H.isotonic(items);
  near(curve.a, platt[0], 1e-4); near(curve.b, platt[1], 1e-4); all(at.map(steps), isotonic, 1e-6); near(H.brier(items), brier);
  const full = H.bins(items).filter((b) => b.n); all(full.map((b) => b.p), said, 1e-6); all(full.map((b) => b.y), often, 1e-6);
  assert.ok(H.ece(items.map((q) => ({ ...q, p: steps(q.p) }))) < H.ece(items));
});
test('time series: parts, memory, autoregression and Holt-Winters match statsmodels', () => {
  const { v, trend, season, rest, acf, dials, winters, line } = ref.series, mine = S.decompose(v, 12), same = (a, b) => a.forEach((q, i) => (b[i] === null ? assert.equal(q, null) : near(q, b[i], 1e-8)));
  same(mine.trend, trend); same(mine.season, season); same(mine.rest, rest); all(S.acf(v, 15), acf, 1e-8);
  all(S.fitAR(v, 3), line, 1e-3); all(S.holtWinters(v, 12, dials, 12).ahead, winters, 1e-6);
});
test('a forecaster never sees the future', () => {
  const v = ref.series.v, spoiled = v.map((q, i) => (i < 72 ? q : 1e6));
  for (const id of Object.keys(S.FORECASTERS)) assert.deepEqual(S.backtest(v, 12, id, { folds: 2 }).folds[0].guess, S.backtest(spoiled, 12, id, { folds: 2 }).folds[0].guess);
});
test('Gaussian process and expected improvement match scikit-learn', () => {
  const { x, y: score, at, mean, sd, gain } = ref.tries, says = G.gaussianProcess(x, score), out = at.map(says);
  all(out.map((q) => q.mean), mean, 1e-6); all(out.map((q) => q.sd), sd, 1e-6); all(out.map((q) => G.improvement(q, Math.max(...score))), gain, 1e-6);
});
test('searching: with 16 tries, learning from them beats luck on average', () => {
  const best = (method, seed) => { const r = rng(seed), tries = []; for (let i = 0; i < 16; i += 1) { const q = G.propose(method, tries, 16, r); assert.ok(q.every((c) => c >= 0 && c <= 1)); tries.push({ x: q, score: G.LANDS.ridge.f(...q) }); } return Math.max(...tries.map((t) => t.score)); };
  const mean = (method) => [1, 2, 3, 4, 5, 6].reduce((t, s) => t + best(method, s), 0) / 6;
  assert.ok(mean('bayes') > mean('random') + 0.02);
});
test('fair shares match the SHAP library and always add up', () => {
  const { crowd, x, base, values } = ref.credit, model = (a) => a[0] * a[1] + 2 * a[2] - (a[3] > 0 ? a[0] : 0), mine = shapley(model, x, crowd);
  near(mine.base, base); all(mine.values, values, 1e-6); near(mine.base + mine.values.reduce((a, b) => a + b, 0), model(x)); assert.equal(mine.orders.length, 24);
  for (const order of mine.orders) near(walk(mine.worth, order).reduce((a, b) => a + b, 0), model(x) - base, 1e-6);
});
test('shuffling moves one column and touches nothing else', () => {
  const X0 = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], out = shuffled(X0, 1, rng(3));
  assert.deepEqual(out.map((r) => [r[0], r[2]]), X0.map((r) => [r[0], r[2]])); assert.deepEqual(out.map((r) => r[1]).sort((a, b) => a - b), [2, 5, 8, 11]); assert.deepEqual(X0[0], [1, 2, 3]);
});
test('matrix factorization: learns, and hidden tastes beat habits alone on hidden stars', () => {
  const r = rng(9), taste = Array.from({ length: 30 }, () => [gaussian(r), gaussian(r)]), film = Array.from({ length: 15 }, () => [gaussian(r), gaussian(r)]), known = [], hidden = [];
  taste.forEach((p, u) => film.forEach((q, i) => { if (r() < 0.7) (r() < 0.15 ? hidden : known).push([u, i, 3 + p[0] * q[0] + p[1] * q[1] + 0.2 * gaussian(r)]); }));
  const fit = (size) => { const m = F.start(30, 15, size, 2), luck = rng(4); let first; for (let e = 0; e < 250; e += 1) { F.pass(m, known, { rate: 0.02, decay: 0.03, random: luck }); first ??= F.rmse(m, known); } assert.ok(F.rmse(m, known) < first); return F.rmse(m, hidden); };
  assert.ok(fit(2) < 0.6 * fit(0));
});
test('tables with many columns: ridge, lasso and logistic regression match scikit-learn', () => {
  const { y: amount, yes, ridge, lasso, logistic } = ref.table;
  all(L.leastSquares(ref.wide, amount, 2), ridge, 1e-6); all(L.lassoTable(ref.wide, amount, 0.3, 5000), lasso, 1e-6); all(L.logistic(ref.wide, yes, 0.5, 60), logistic, 1e-4);
  near(L.correlation(ref.wide.map((r) => r[0]), ref.wide.map((r) => 3 - 2 * r[0])), -1); assert.equal(L.correlation([1, 1], [1, 2]), 0);
});
test('ranking measures', () => {
  const { grades, average } = ref.ranked; near(R.averagePrecision(grades), average); assert.equal(R.precisionAt([1, 0, 2, 0], 2), 0.5); assert.equal(R.recallAt([1, 0, 2, 0], 2), 0.5); assert.equal(R.reciprocalRank([0, 0, 1]), 1 / 3); assert.equal(R.reciprocalRank([0]), 0); assert.equal(R.averagePrecision([0, 0]), 0);
});
test('neighbours: averages are removed, blanks are skipped, and opposite tastes are not asked', () => {
  const rows = [[5, null, 1], [5, 4, 1], [1, 2, 5], [null, 3, null]], out = R.fromNeighbours(rows, 0, 1, 3, R.ALIKE.centred);
  assert.deepEqual(out.near.map((q) => q.i), [1]); near(out.guess, 3 + (4 - 10 / 3)); assert.equal(R.fromNeighbours([[4, null], [1, null]], 0, 1, 2, R.ALIKE.cosine).guess, 4);
});
test('ranking: NDCG matches scikit-learn, and similarity is a cosine', () => {
  near(F.ndcg(ref.ranked.grades), ref.ranked.ndcg); assert.equal(F.ndcg([3, 2, 1, 0]), 1); assert.equal(F.ndcg([0, 0]), 0); near(F.cosine([1, 0], [1, 1]), Math.SQRT1_2); assert.equal(F.cosine([0, 0], [1, 1]), 0);
});
