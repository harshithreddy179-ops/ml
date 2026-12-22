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
