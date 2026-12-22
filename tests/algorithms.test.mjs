import { rng, gaussian } from '../js/algorithms/random.js';
import { broadcast, parseIndex } from '../js/algorithms/arrays.js';
import { dot, norm, angle, eigen, singular, det } from '../js/algorithms/linear-algebra.js';
import { DISTRIBUTIONS, screening, interval } from '../js/algorithms/statistics.js';
import { HILLS, METHODS, begin } from '../js/algorithms/optimizers.js';
import { faults, run } from '../js/visualizations/cleaner.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as lr from '../js/algorithms/linear-regression.js';
import * as logit from '../js/algorithms/logistic-regression.js';
import { CURVES, descend, numericSlope } from '../js/algorithms/gradient-descent.js';
import { mistakes, search } from '../js/algorithms/threshold.js';
import { REGRESSION_SETS, classPoints, mangoes } from '../js/algorithms/datasets.js';
import * as digits from '../js/algorithms/digits.js';

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} is not within ${eps} of ${b}`);

test('linear regression: the worked example in the lesson', () => {
  const points = [[1, 2], [2, 3], [3, 7]];
  const best = lr.solve(points);
  near(best.w, 2.5); near(best.b, -1); near(lr.mse(points, best), 0.5);
  near(lr.gradient([[1, 3], [2, 5]], { w: 0, b: 0 }).dw, -13);
});
test('linear regression: gradient matches a numerical check', () => {
  const points = REGRESSION_SETS.noisy.make(), at = { w: 3, b: 12 };
  const g = lr.gradient(points, at);
  near(g.dw, numericSlope((w) => lr.mse(points, { ...at, w }), at.w), 1e-3);
  near(g.db, numericSlope((b) => lr.mse(points, { ...at, b }), at.b), 1e-3);
});
test('linear regression: gradient descent reaches the exact answer, and the stability limit is exact', () => {
  for (const set of Object.values(REGRESSION_SETS)) {
    const points = set.make(), best = lr.solve(points), { maxRate } = lr.curvature(points);
    const run = (rate, n) => { let l = { w: 0, b: 50 }; for (let i = 0; i < n; i += 1) l = lr.step(points, l, rate); return l; };
    const end = run(maxRate * 0.9, 20000);
    near(end.w, best.w, 1e-3); near(end.b, best.b, 1e-3);
    assert.ok(lr.mse(points, run(maxRate * 1.05, 400)) > 1e6, 'just above the limit it must diverge');
  }
});
test('linear regression: no single answer for degenerate data', () => {
  assert.equal(lr.solve([]), null); assert.equal(lr.solve([[1, 1]]), null); assert.equal(lr.solve([[2, 1], [2, 9]]), null);
  assert.ok(Number.isNaN(lr.r2([[1, 5], [2, 5]], { w: 0, b: 5 })));
});
test('logistic regression: gradient, loss and geometry', () => {
  const points = classPoints('mixed', 3, 120, 3), m = { wx: 1.2, wy: -0.7, b: 0.3 }, g = logit.gradient(points, m);
  near(g.gx, numericSlope((wx) => logit.evaluate(points, { ...m, wx }).loss, m.wx), 1e-4);
  near(g.gb, numericSlope((b) => logit.evaluate(points, { ...m, b }).loss, m.b), 1e-4);
  const line = logit.fromLine({ x: -1, y: 0.2 }, { x: 0.6, y: 0.9 }, 4);
  near(logit.score({ x: -1, y: 0.2 }, line), 0); near(logit.score({ x: 0.6, y: 0.9 }, line), 0); near(logit.steepness(line), 4);
  near(logit.score(logit.project({ x: 2, y: -2 }, line), line), 0);
  assert.ok(Number.isFinite(logit.evaluate(points, { wx: 1e4, wy: 0, b: 0 }).loss), 'no overflow');
});
test('curves: every written slope matches its curve', () => {
  for (const c of Object.values(CURVES)) for (let x = -4; x <= 4; x += 0.37) near(c.d(x), numericSlope(c.f, x), 1e-4);
  let x = -3; for (let i = 0; i < 200; i += 1) x = descend(CURVES.bowl, x, 1.95); near(x, 0, 1e-3);
  x = -3; for (let i = 0; i < 200; i += 1) x = descend(CURVES.bowl, x, 2.05); assert.ok(Math.abs(x) > 1000);
});
test('threshold search: matches the lesson and beats every other cut-off', () => {
  const five = [2, 4, 5, 7, 9].map((x, i) => ({ x, label: [0, 0, 1, 0, 1][i] }));
  assert.deepEqual([3, 4.5, 8].map((c) => mistakes(five, c)), [2, 1, 1]);
  for (let seed = 1; seed < 30; seed += 1) { const ex = mangoes(seed, 16), best = search(ex).best.wrong; for (let c = 0; c <= 10; c += 0.05) assert.ok(mistakes(ex, c) >= best); }
});
test('datasets are reproducible', () => { assert.deepEqual(classPoints('moons', 9, 40, 3), classPoints('moons', 9, 40, 3)); });

const data = JSON.parse(readFileSync(new URL('../assets/data/digits.json', import.meta.url)));
const images = data.test.map(digits.unpack), labels = [...data.labels].map(Number);
test('digits: the browser code reproduces the accuracy measured in Python', () => near(digits.accuracy(data, images, labels), data.test_accuracy, 1e-4));
test('digits: probabilities, votes and learning', () => {
  const out = digits.predict(data, images[0]);
  near(out.probabilities.reduce((a, b) => a + b), 1);
  const v = digits.votes(data, images[0], 3, 8).reduce((a, b) => a + b, 0) + data.bias[3] - data.bias[8];
  near(v, out.scores[3] - out.scores[8], 1e-5);
  const wrong = images.findIndex((x, i) => digits.predict(data, x).digit !== labels[i]);
  let model = data; for (let i = 0; i < 60; i += 1) model = digits.learn(model, images[wrong], labels[wrong], 0.12);
  assert.equal(digits.predict(model, images[wrong]).digit, labels[wrong]);
  assert.equal(digits.accuracy(data, images, labels), digits.accuracy({ weights: data.weights, bias: data.bias }, images, labels), 'the original is untouched');
});
test('digits: an empty pad gives no input, a dot does not crash', () => {
  assert.equal(digits.fromStrokes([], () => []), null);
  const out = digits.fromStrokes([[{ x: 0.5, y: 0.5 }]], () => Array(1024).fill(true));
  assert.ok(out.every((v) => v === 1));
});

test('arrays: indexing and broadcasting follow NumPy', () => {
  assert.deepEqual(broadcast([3, 4], [4]).shape, [3, 4]); assert.deepEqual(broadcast([3, 1], [4]).shape, [3, 4]); assert.equal(broadcast([3, 4], [3]).ok, false);
  assert.deepEqual(parseIndex('1:3, 2:', [4, 5]).shape, [2, 3]); assert.deepEqual(parseIndex(':, -1', [4, 5]).shape, [4]); assert.deepEqual(parseIndex('1, 2', [4, 5]).shape, []);
  assert.throws(() => parseIndex('9', [4, 5])); assert.throws(() => parseIndex('alert(1)', [4, 5]));
});
test('linear algebra: known answers', () => {
  const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} is not ${b}`);
  near(dot([5, 4], [4, 5]), 40); near(norm([3, 4]), 5); near(angle([1, 0], [0, 2]), 90);
  const e = eigen([[2, 1], [1, 2]]); near(e[0].value, 3); near(e[1].value, 1); near(Math.abs(e[0].vector[0]), Math.SQRT1_2);
  assert.equal(eigen([[0, -1], [1, 0]]).length, 0);
  for (const m of [[[1, 1], [0, 1]], [[2, 0.3], [-1, 0.5]], [[1, 0.5], [0.5, 0.25]]]) { const [a, b] = singular(m); near(a * b, Math.abs(det(m))); near(a * a + b * b, m.flat().reduce((t, v) => t + v * v, 0)); }
});
test('distributions: sum to one, samples match the formulas', () => {
  const random = rng(3);
  for (const [name, d] of Object.entries(DISTRIBUTIONS)) {
    const v = d.dials.map((q) => q[4]), step = d.whole ? 1 : 0.005;
    let total = 0, m = 0; for (let x = d.whole ? 0 : -20; x <= 40; x += step) { const p = d.p(x, ...v) * step; total += p; m += p * x; }
    assert.ok(Math.abs(total - 1) < 0.01, name); assert.ok(Math.abs(m - d.mean(...v)) < 0.03, name);
    const draws = Array.from({ length: 20000 }, () => d.draw(random, ...v)), avg = draws.reduce((a, b) => a + b, 0) / draws.length;
    assert.ok(Math.abs(avg - d.mean(...v)) < 0.08, `${name}: ${avg}`);
  }
});
test('screening and intervals', () => {
  const r = screening({ base: 0.01, sensitivity: 0.9, specificity: 0.9 }); assert.equal(r.found, 9); assert.equal(r.alarm, 99); assert.ok(Math.abs(r.given - 1 / 12) < 1e-9);
  const random = rng(8); let hits = 0; for (let i = 0; i < 4000; i += 1) { const q = interval(Array.from({ length: 5 }, () => gaussian(random))); hits += q.low < 0 && q.high > 0; }
  assert.ok(Math.abs(hits / 4000 - 0.95) < 0.012, `${hits / 4000}`);
});
test('optimizers: gradients match measured slopes, tuned methods arrive', () => {
  for (const [name, hill] of Object.entries(HILLS)) for (const [x, y] of [[1, 0.5], [-2, 1.5]]) { const h = 1e-5, g = hill.g(x, y); assert.ok(Math.abs((hill.f(x + h, y) - hill.f(x - h, y)) / (2 * h) - g[0]) < 1e-4, name); assert.ok(Math.abs((hill.f(x, y + h) - hill.f(x, y - h)) / (2 * h) - g[1]) < 1e-4, name); }
  const walk = (m, rate) => { let s = begin(HILLS.valley.start); for (let i = 0; i < 300; i += 1) s = METHODS[m].step(s, HILLS.valley.g(...s.at), rate, rng(1)); return Math.hypot(...s.at); };
  assert.ok(walk('plain', 0.1) < 0.01); assert.ok(walk('momentum', 0.05) < 0.01); assert.ok(walk('adam', 0.1) < 0.05); assert.ok(walk('plain', 0.24) > 1e3);
});
test('cleaner: only a complete repair leaves no faults, and order matters', () => {
  assert.equal(faults(run([])).length > 3, true); assert.deepEqual(faults(run(['text', 'numbers', 'range', 'copies', 'fill'])), []); assert.ok(faults(run(['copies', 'text', 'numbers', 'range', 'fill'])).length > 0);
});
