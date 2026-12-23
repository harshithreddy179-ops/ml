// The site's own neural networks against PyTorch and torchvision (see make_torch_reference.py).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as N from '../js/algorithms/network.js';
import * as P from '../js/algorithms/perceptron.js';
import * as B from '../js/algorithms/bends.js';
import * as I from '../js/algorithms/images.js';
import * as T from '../js/algorithms/tensors.js';
import * as M from '../js/algorithms/memory.js';
import { OPS, values, blame } from '../js/algorithms/graph.js';
import { signals } from '../js/algorithms/signals.js';
import { iou, suppress } from '../js/algorithms/boxes.js';
import { earlyStop } from '../js/algorithms/stopping.js';
import { attend, softmax } from '../js/algorithms/attention.js';
import { placeCode, speed } from '../js/algorithms/positions.js';
import { translator } from '../js/algorithms/translator.js';
import { wordbook } from '../js/algorithms/wordbook.js';
import { tokenizer, readWeights, transformer, candidates, pick } from '../js/algorithms/transformer.js';
import { PARTS, ranking } from '../js/visualizations/block.js';
import { fromHex } from '../js/visualizations/pixels.js';
import { MAPS, SUMS } from '../js/visualizations/wordmap.js';
import { rng } from '../js/algorithms/random.js';

const file = (name) => readFileSync(new URL(name, import.meta.url)), json = (name) => JSON.parse(file(name)), data = (name) => `../assets/data/${name}`;
const buffer = (name) => { const b = file(name); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const ref = json('./reference-torch.json');
const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} is not within ${eps} of ${b}`);
const all = (a, b, eps) => { assert.equal(a.length, b.length); Array.from(a).forEach((v, i) => near(v, b[i], eps)); };

test('perceptron: learns AND and OR, and never EXACTLY ONE', () => {
  const inputs = [[0, 0], [0, 1], [1, 0], [1, 1]], learn = (answers) => {
    let n = { w: [0, 0], b: 0 };
    for (let round = 1; round <= 200; round += 1) {
      const wrong = inputs.filter((x, i) => P.fires(n, x) !== answers[i]).length;
      if (!wrong) return { n, round };
      inputs.forEach((x, i) => { n = P.correct(n, x, answers[i]); });
    }
    return null;
  };
  for (const answers of [[0, 0, 0, 1], [0, 1, 1, 1]]) { const { n } = learn(answers); inputs.forEach((x, i) => assert.equal(P.fires(n, x), answers[i])); }
  assert.equal(learn([0, 1, 1, 0]), null);
});
for (const c of ref.networks.cases) test(`network with ${c.act}: chance, slopes and five steps of Adam match PyTorch`, () => {
  const net = N.network(c.sizes, { act: c.act }), { x, y } = ref.networks, examples = x.map((row, i) => [row, y[i]]), n = x.length;
  c.start.forEach(([w, b], l) => { net.W[l].set(w); net.B[l].set(b); });
  all(x.map((row) => N.forward(net, row)), c.chance, 1e-6);
  near(N.score(net, examples).loss, c.loss, 1e-6);
  net.gW.forEach((g) => g.fill(0)); net.gB.forEach((g) => g.fill(0));
  examples.forEach(([row, answer]) => N.backward(net, row, answer));
  c.start.forEach((_, l) => { all(net.gW[l].map((v) => v / n), c.slopes[2 * l], 1e-6); all(net.gB[l].map((v) => v / n), c.slopes[2 * l + 1], 1e-6); });
  for (let i = 0; i < 5; i += 1) N.step(net, examples, { rate: 0.03 });
  c.start.forEach((_, l) => { all(net.W[l], c.after[2 * l], 1e-4); all(net.B[l], c.after[2 * l + 1], 1e-4); });
});
test('blame: every slope agrees with nudging', () => {
  const nodes = [{ id: 'w' }, { id: 'x' }, { id: 'b' }, { id: 'y' }, { id: 'p', op: 'times', from: ['w', 'x'] }, { id: 's', op: 'plus', from: ['p', 'b'] }, { id: 'h', op: 'tanh', from: ['s'] },
    { id: 'again', op: 'times', from: ['w', 'h'] }, { id: 'r', op: 'relu', from: ['again'] }, { id: 'e', op: 'minus', from: ['r', 'y'] }, { id: 'loss', op: 'square', from: ['e'] }];
  const inputs = { w: 1.3, x: 0.7, b: -0.2, y: 2 }, loss = (v) => values(nodes, v).loss, { grads, paths } = blame(nodes, values(nodes, inputs));
  for (const k of Object.keys(inputs)) near(grads[k], (loss({ ...inputs, [k]: inputs[k] + 1e-6 }) - loss({ ...inputs, [k]: inputs[k] - 1e-6 })) / 2e-6, 1e-6);
  assert.equal(paths.w.length, 2); near(paths.w[0].share + paths.w[1].share, grads.w, 1e-12);
  assert.deepEqual(Object.keys(OPS), ['times', 'plus', 'minus', 'square', 'tanh', 'relu']);
});
test('a line with bends goes through its points, and learns a hill', () => {
  const points = [[0, 1], [3, 4], [6, 2], [10, 7]], net = B.fromBends(points); points.forEach(([x, y]) => near(B.bent(net, x), y, 1e-9));
  const hill = (x) => 6 * Math.exp(-((x - 5) ** 2) / 4), grid = Array.from({ length: 60 }, (_, i) => (i * 10) / 59), miss = (n) => grid.reduce((t, x) => t + (B.bent(n, x) - hill(x)) ** 2, 0) / grid.length;
  const flat = [0, 2, 4, 6, 8, 10].map((x) => [x, 0]), learn = B.bendLearner(flat, hill, grid); let best; for (let i = 0; i < 1500; i += 1) best = learn();
  assert.ok(miss(best) < 0.15 * miss(B.fromBends(flat)), `${miss(best)}`);
  const stiff = B.bendLearner(flat, hill, grid, { straight: true }); let line; for (let i = 0; i < 800; i += 1) line = stiff();
  assert.ok(line.neurons.every((k) => Math.abs(k.bend) < 1e-9), 'without activation it stays a straight line');
});
test('signals: the right start keeps them alive through twelve layers', () => {
  const last = (o) => signals({ depth: 12, width: 64, ...o }).forwards.at(-1);
  assert.ok(last({ act: 'tanh', scale: 0.4 }) < 1e-3); assert.ok(last({ act: 'tanh', scale: 1 }) > 0.1);
  assert.ok(last({ act: 'relu', scale: 1 }) < 0.05); const he = last({ act: 'relu', scale: Math.SQRT2 }); assert.ok(he > 0.2 && he < 5, `${he}`);
  assert.ok(last({ act: 'relu', scale: 3 }) > 1000);
  assert.ok(signals({ act: 'tanh', scale: 0.4, skip: true }).backwards[0] > 0.5, 'a skip connection carries the blame back');
});
test('convolution and pooling match PyTorch', () => {
  const { picture, kernel, cases, max, mean } = ref.convolution, out = (r) => r.data ?? r.map ?? r;
  for (const c of cases) all(out(I.convolve(picture, 6, 7, kernel, { stride: c.stride, pad: c.pad, bias: 0.25 })), c.answer, 1e-5);
  all(out(I.pool(picture.slice(0, 36), 6, 6, 2, 'max')), max, 1e-6); all(out(I.pool(picture.slice(0, 36), 6, 6, 2, 'mean')), mean, 1e-6);
  assert.equal(I.outSize(224, 7, 2, 3), 112);
});
test('attention matches PyTorch, with and without a mask', () => {
  const a = ref.attention;
  a.q.forEach((q, i) => {
    all(attend(q, a.k, a.v).mixed, a.scaled[i], 1e-6); all(attend(q, a.k, a.v, { scaled: false }).mixed, a.plain[i], 1e-6);
    const masked = attend(q, a.k, a.v, { open: (j) => a.mask[i][j] === 1 }); all(masked.mixed, a.masked[i], 1e-6); a.mask[i].forEach((open, j) => { if (!open) assert.equal(masked.shares[j], 0); });
  });
  all(softmax(a.q[0], 2.5), a.warm, 1e-9);
});
test('places: distinct codes, and a turn that depends only on the distance', () => {
  const codes = Array.from({ length: 60 }, (_, p) => placeCode(p, 64)); assert.equal(new Set(codes.map(String)).size, 60);
  const alike = (a, b) => codes[a].reduce((t, v, i) => t + v * codes[b][i], 0); near(alike(3, 8), alike(40, 45), 1e-9); near(codes[0][1], 1); near(speed(0, 64), 1);
});
test('memory: a GRU step matches PyTorch, gates do what they say', () => {
  const g = ref.gru; all(M.gru(g.x, Float32Array.from(g.h), g), g.answer, 1e-6);
  const { plain, store } = M.fading({ weight: 0.8, keep: 0.98, steps: 21 }); near(plain[20], 0.8 ** 20, 1e-12); near(store[20], 0.98 ** 20, 1e-12);
  const open = { keep: 1, write: 1, read: 1 }, shut = { keep: 1, write: 0, read: 0 }; assert.deepEqual(M.byHand([7, 1, 4], [open, shut, { ...shut, read: 1 }]).map((s) => s.out), [7, null, 7]);
});
test('boxes: overlap and clean-up match torchvision', () => {
  const { boxes, scores, iou: want, kept } = ref.boxes, list = boxes.map(([x, y, w, h], i) => ({ x, y, w, h, score: scores[i], kind: 'dog' }));
  all(list.flatMap((a) => list.map((b) => iou(a, b))), want, 1e-6);
  for (const [cut, answer] of Object.entries(kept)) assert.deepEqual(suppress(list, Number(cut)).kept, answer);
});
test('tensors: axes change places as in PyTorch', () => {
  const t = T.counting([2, 3, 4]); assert.deepEqual(T.reshape(t, [4, 6]).data, t.data); assert.throws(() => T.reshape(t, [5, 5]), /invalid for input of size 24/);
  for (const [order, want] of Object.entries(ref.tensors.permute)) { const o = [...order].map(Number), r = T.permute(t, o); assert.deepEqual(r.shape, o.map((a) => t.shape[a])); all(r.data, want); }
  for (const [dim, want] of Object.entries(ref.tensors.mean)) all(T.mean(t, Number(dim)).data, want);
  assert.deepEqual(T.unsqueeze(t, 1).shape, [2, 1, 3, 4]); assert.ok(T.same(T.permute(T.permute(t, [2, 0, 1]), [1, 2, 0]), t));
});
test('early stopping goes back to the best epoch', () => {
  assert.deepEqual(earlyStop([5, 4, 3, 3.5, 3.2, 2.9, 3, 3.1, 3.2], 3), { stop: 8, best: 5, early: true }); assert.deepEqual(earlyStop([5, 4, 3, 3.5, 3.2, 2.9], 2), { stop: 4, best: 2, early: true }); assert.equal(earlyStop([3, 2, 1], 1).early, false);
});
test('the digit networks: right on the clear samples, and a shift hurts the plain one more', () => {
  const f = json(data('cnn.json')), cnn = f.cnn.parts.map(I.unpackBytes), plain = f.plain.parts.map(I.unpackBytes), size = (parts) => parts.reduce((t, p) => t + p.length, 0);
  assert.deepEqual([size(cnn), size(plain)], [5994, 6370]);
  const samples = f.samples.map((q) => ({ digit: q.digit, map: fromHex(q.pixels) })), top = (list) => list.indexOf(Math.max(...list));
  const right = (read, parts, dx) => samples.slice(0, 20).filter((q) => top(read(parts, I.shift(q.map, 28, dx, 0)).scores) === q.digit).length;
  assert.equal(right(I.readWithFilters, cnn, 0), 20); assert.ok(right(I.readPlainly, plain, 0) >= 18); assert.ok(right(I.readWithFilters, cnn, 4) > right(I.readPlainly, plain, 4) + 4);
});
test('the date translator writes the right date', () => {
  const translate = translator(json(data('dates.json')), I.unpackBytes);
  for (const [text, want] of [['22 december 2026', '2026-12-22'], ['tuesday, 3rd march 1999', '1999-03-03'], ['may 5, 2031', '2031-05-05'], ['7/8/1987', '1987-08-07']]) assert.equal(translate(text).answer, want, text);
  translate('may 5, 2031').looks.forEach((l) => near(l.reduce((a, b) => a + b, 0), 1, 1e-5));
});
test('word vectors: neighbours and analogies', () => {
  const book = wordbook(json(data('vectors.json')), buffer(data('vectors.bin'))), at = (w) => book.find(w);
  const shown = [...SUMS.flat(), ...Object.values(MAPS).flatMap((m) => (m.groups || [m.pairs]).join(' ').split(' '))];
  assert.deepEqual(shown.filter((w) => at(w) < 0), [], 'every word that the laboratory shows is in the book');
  assert.equal(book.words.length, 3200); assert.equal(at('zzzz'), -1); assert.equal(at('PARIS'), at('Paris')); near(book.alike(at('river'), at('river')), 1, 1e-5);
  assert.equal(book.near(book.row(at('river')), { skip: [at('river')], count: 1 })[0][0], 'lake'); assert.ok(book.analogy(at('man'), at('king'), at('woman'), 3).some(([w]) => w === 'queen'));
});
const stories = json(data('stories.json')), facts = json(data('block.json'));
test('the story writer is as surprised as in PyTorch, complete and with parts switched off', () => {
  const model = transformer(readWeights(buffer(data('stories-next.bin')), stories.layout), stories, true);
  for (const { off, loss } of ref.stories) facts.texts.forEach((page, i) => { const seen = model.survey(page, new Set(off)); near(seen.reduce((t, s) => t + s.loss, 0) / seen.length, loss[i], 2e-3); });
  const [first] = model.survey(facts.texts[0]); assert.equal(first.best.length, 3); assert.ok(first.best[0][1] >= first.best[1][1]);
});
test('pieces of words: nothing gets lost, and choosing keeps its promises', () => {
  const t = tokenizer(stories), text = 'once upon a time there was a little rabbit'; assert.equal(t.decode(t.encode(text)), text); assert.ok(t.encode(text).length < 20);
  const scores = [3, 2, 1, 0], top = candidates(scores, { topK: 2 }); assert.deepEqual(top.map(([i]) => i), [0, 1]); near(top[0][1] + top[1][1], 1, 1e-12);
  assert.equal(candidates(scores, { topP: 0.6 }).length, 1); assert.equal(candidates(scores, { topP: 0.7 }).length, 2); assert.ok(candidates(scores, { heat: 0.1 })[0][1] > 0.99); assert.ok(!candidates(scores, { ban: [0] }).some(([i, p]) => i === 0 && p > 0));
  const random = rng(5), hits = Array.from({ length: 4000 }, () => pick([[7, 0.75], [9, 0.25]], random)); near(hits.filter((h) => h === 7).length / 4000, 0.75, 0.03);
});
test('all 512 ways to switch parts off were measured, and the ranking sorts them', () => {
  assert.equal(facts.loss.length, 512); assert.equal(PARTS.length, 9); const best = ranking(facts.loss, 3); assert.equal(best.length, 84); assert.ok(best.every((r, i) => !i || r[0] >= best[i - 1][0])); assert.deepEqual(best[0][1], ['places', 'look0', 'think0']);
  assert.equal(ranking(facts.loss, 9)[0][0], facts.loss[0]); assert.equal(ranking(facts.loss, 0)[0][0], facts.loss[511]);
});
