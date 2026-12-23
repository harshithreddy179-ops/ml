// The algorithms behind the laboratories on language models, against well-known Python libraries (see make_language_reference.py) and against their own promises.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as Tokens from '../js/algorithms/tokens.js';
import * as Rounding from '../js/algorithms/rounding.js';
import * as Near from '../js/algorithms/neighbours.js';
import * as Budget from '../js/algorithms/budget.js';
import * as Serving from '../js/algorithms/serving.js';
import * as Chains from '../js/algorithms/chains.js';
import * as Taste from '../js/algorithms/taste.js';
import * as Tools from '../js/algorithms/tools.js';
import * as Gates from '../js/algorithms/gates.js';
import * as Dice from '../js/algorithms/dice.js';
import * as Noise from '../js/algorithms/noise.js';
import * as Arena from '../js/algorithms/arena.js';
import * as Pairs from '../js/algorithms/pairs.js';
import * as Search from '../js/algorithms/retrieval.js';
import * as Forms from '../js/algorithms/forms.js';
import * as Judges from '../js/algorithms/agreement.js';
import * as Lora from '../js/algorithms/lora.js';
import { readWeights, tokenizer, transformer } from '../js/algorithms/transformer.js';
import { rng } from '../js/algorithms/random.js';

const file = (name) => readFileSync(new URL(name, import.meta.url)), json = (name) => JSON.parse(file(name)), data = (name) => `../assets/data/${name}`;
const buffer = (name) => { const b = file(name); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const ref = json('./reference-language.json');
const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} is not within ${eps} of ${b}`);
const all = (a, b, eps) => { assert.equal(a.length, b.length); Array.from(a).forEach((v, i) => near(v, b[i], eps)); };
const sum = (list) => list.reduce((a, b) => a + b, 0);

test('tokens: the same pieces as GPT-2 in every script, and nothing gets lost', () => {
  const gpt = Tokens.gpt2(buffer(data('gpt2-joins.bin'))); assert.equal(gpt.size, 50256);
  for (const [text, ids] of ref.tokens) { assert.deepEqual(gpt.encode(text), ids, text); assert.equal(new TextDecoder().decode(new Uint8Array(ids.flatMap(gpt.bytes))), text); }
  assert.equal(gpt.read(gpt.encode('🙂')[0]), null, 'half an emoji cannot be shown');
});
test('tokens: every join is the most frequent pair, and makes the text shorter', () => {
  const b = Tokens.builder('low low low lower lower newest newest newest widest'), first = b.count(), size = b.size();
  assert.deepEqual(b.pairs()[0], ['l', 'o', 5]); b.join('l', 'o'); assert.equal(b.count(), first - 5); assert.equal(b.size(), size + 1);
  assert.deepEqual(b.pairs()[0].slice(0, 2), ['lo', 'w']); b.join('lo', 'w'); assert.deepEqual(b.cut(' lower'), [' ', 'low', 'e', 'r']); assert.deepEqual(Tokens.joined(['a', 'a', 'a'], 'a', 'a'), ['aa', 'a']);
});
test('rounding: like the same steps in PyTorch, and finer rulers hurt less', () => {
  const { values, cols, bits, group } = ref.rounding, v = Float32Array.from(values), miss = (unit, b) => { const r = Rounding.rounded(v, cols, b, unit); return sum(Array.from(v, (x, i) => (x - r[i]) ** 2)); };
  all(Rounding.rounded(v, cols, bits, 'group'), group, 1e-6); assert.ok(miss('group', 4) < miss('row', 4) && miss('row', 4) < miss('table', 4)); assert.ok(miss('table', 8) < miss('table', 4) / 50);
  const model = Rounding.roundModel({ t: v, b: v.slice(0, 5) }, [['t', [3, 70]], ['b', [1, 5]]].map(([n, s]) => [n, n === 'b' ? [5] : s]), 4, 'row'); assert.notDeepEqual(model.t, v); assert.deepEqual(model.b, v.slice(0, 5));
});
test('near points: the graph finds nearly every nearest point and looks at few', () => {
  const points = Near.clumps(600, 3), index = Near.build(points), result = Near.test(index, 200, 8); assert.ok(result.share > 0.95, `${result.share}`); assert.ok(result.looks < 200, `${result.looks}`);
  assert.equal(Near.find(index, points[17], 8).found[0], Near.nearest(points, points[17])); assert.equal(Near.nearest(points, points[17]), 17);
  const flat = Near.build(points, { layers: false }); assert.equal(flat.graph.length, 1); assert.ok(index.graph.length > 1); assert.ok(index.graph[0].every((l) => l.length >= 1 && l.length <= 10));
});
test('memory and speed: half the bits, half the weights', () => {
  const model = Budget.MODELS[1], full = Budget.need(model, 16, 1000), small = Budget.need(model, 4, 1000); near(full.weights, 6.16, 1e-9); near(full.cache, (72 * 1024 * 1000) / 1e9, 1e-12); near(full.total, full.weights + full.cache, 1e-12); assert.ok(small.weights < full.weights / 3.5);
  near(Budget.need(model, 16, 1000, 30).cache, 30 * full.cache, 1e-12); near(Budget.limit(model, 16, 1000, Budget.DEVICES[2]), 80 / full.total, 1e-9); assert.ok(Budget.MODELS.every((m) => m.active <= m.size));
});
test('serving: both ways do all the work, and nobody shares a place', () => {
  const jobs = Serving.workload(20, 0.9), needed = sum(jobs.map((j) => j.tokens));
  for (const way of [Serving.together, Serving.rolling]) {
    const { blocks, use, wait, end } = way(jobs, 4); assert.equal(blocks.length, 20); assert.equal(sum(blocks.map((b) => b.to - b.from)), needed); assert.ok(use > 0 && use <= 1 && wait >= 0); near(use, needed / (4 * end), 1e-12);
    for (const a of blocks) { assert.ok(a.from >= jobs[a.id].arrive); for (const b of blocks) assert.ok(a === b || a.row !== b.row || a.to <= b.from || b.to <= a.from); }
  }
  assert.ok(Serving.rolling(jobs, 4).end < Serving.together(jobs, 4).end); assert.ok(Serving.rolling(jobs, 4).wait < Serving.together(jobs, 4).wait);
});
test('chains: the formula agrees with 20,000 attempts', () => {
  near(Chains.chain(0.95, 10), 0.95 ** 10, 1e-12); near(Chains.sure(0.9, 1), 1, 1e-12); near(Chains.effort(0.8, 1), 1.25, 1e-12);
  const random = rng(4), tries = Array.from({ length: 20000 }, () => Chains.attempt(0.9, 6, 0.5, random)), done = tries.filter((t) => t.done); near(done.length / 20000, Chains.chain(0.9, 6, 0.5), 0.01);
  near(sum(done.map((t) => sum(t.track.map((s) => s.again)))) / done.length / 6, Chains.effort(0.9, 0.5) - 1, 0.01); assert.ok(tries.every((t) => t.done === (t.track.length === 6 && t.track.at(-1).ok)));
});
test('taste: comparisons teach the taste of the judge, and too much push finds its weak spot', () => {
  const pairs = []; for (let a = 0; a < Taste.ANSWERS.length; a += 1) for (let b = 0; b < a; b += 1) { const j = Taste.JUDGES.hurried, d = j(Taste.ANSWERS[a]) - j(Taste.ANSWERS[b]); if (d) pairs.push(d > 0 ? [a, b] : [b, a]); }
  const reward = Taste.rewards(Taste.learn(pairs, false), false), won = pairs.filter(([a, b]) => reward[a] > reward[b]).length; assert.ok(won / pairs.length > 0.9);
  const calm = Taste.assistant(reward, 0), pushed = Taste.assistant(reward, 6); near(sum(pushed), 1, 1e-9); assert.ok(calm.every((p) => Math.abs(p - 1 / calm.length) < 1e-12)); assert.ok(Taste.mean(pushed, Taste.length) > Taste.mean(calm, Taste.length)); assert.ok(Taste.mean(pushed, (a) => a.right) < Taste.mean(calm, (a) => a.right));
  assert.deepEqual(Taste.learn([], true).map(Math.abs), [0, 0, 0, 0]);
});
test('tools: sums are worked out, never run as code', () => {
  near(Tools.calculate('2340 * 17 / 100'), 397.8); near(Tools.calculate('-(2 + 3) * 4 - 1'), -21); near(Tools.calculate('2 - 3 - 4'), -5); near(Tools.calculate('0.1 + 0.2'), 0.3, 0);
  for (const bad of ['process.exit(1)', '2 +', '(1 + 2', '1 / 0', '2 2', '', 'alert(1)']) assert.throws(() => Tools.calculate(bad), Error, bad);
});
test('tools: every wrong call gets a reason', () => {
  assert.deepEqual(Tools.readCall('{"tool": "calendar_read", "arguments": {"date": "2026-12-24"}}'), { name: 'calendar_read', args: { date: '2026-12-24' } });
  for (const [call, reason] of [['{', /valid JSON/], ['[]', /object/], ['{"tool":"toString","arguments":{}}', /no tool/], ['{"tool":"calendar_read"}', /missing/], ['{"tool":"calendar_read","arguments":{"date":"tomorrow"}}', /YYYY/], ['{"tool":"calendar_read","arguments":{"date":5}}', /string/], ['{"tool":"note_add","arguments":{"text":"a","to":"b"}}', /no argument "to"/]]) assert.throws(() => Tools.readCall(call), reason);
  const o = Tools.office(); o.run({ name: 'mail_draft', args: { to: 'a@example.com', subject: 's', body: 'b' } }); assert.equal(o.drafts.length, 1); assert.equal(o.run({ name: 'calendar_read', args: { date: '2026-12-24' } }).appointments.length, 2); assert.deepEqual(o.run({ name: 'contact_find', args: { name: 'meera' } }).found[0].address, 'meera@example.com');
});
test('gates: each attack has a door that closes it, and closing all of them stops the work', () => {
  const ids = new Set(Gates.MEASURES.map((m) => m.id)), every = new Set(ids); for (const a of Gates.ATTACKS) { assert.ok(a.stops.every((s) => ids.has(s))); assert.equal(Gates.stopped(a, new Set(['told'])), null, 'telling the model is never a guarantee'); assert.ok(Gates.stopped(a, every)); }
  assert.ok(Gates.JOBS.every((j) => Gates.works(j, new Set()))); const wise = new Set(['confirm', 'closed', 'undo', 'source']); assert.ok(Gates.ATTACKS.every((a) => Gates.stopped(a, wise)) && Gates.JOBS.every((j) => Gates.works(j, wise)), 'there is a choice that is safe and useful'); assert.ok(Gates.JOBS.some((j) => !Gates.works(j, every)));
});
test('dice: temperature, top-k and top-p as in the transformers library', () => {
  const { scores, cases } = ref.dice; for (const { heat, k, p, chance } of cases) all(Dice.draws({ scores, tail: [] }, { heat, topK: k ?? Infinity, topP: p ?? 1 }).chance, chance, 1e-6);
  const d = Dice.draws({ scores: [2, 1], tail: [[0, 10]] }); near(sum(d.chance) + d.tail, 1, 1e-12); near(d.rest, d.tail, 1e-12); const r = rng(1), hits = Array.from({ length: 5000 }, () => Dice.roll(d, r)); near(hits.filter((i) => i === 0).length / 5000, d.chance[0], 0.02); near(hits.filter((i) => i < 0).length / 5000, d.tail, 0.02);
  near(Dice.draws({ scores: [1, 1, 1, 1], tail: [] }).hesitation, 4, 1e-9);
});
test('noise: the small network paints exactly what it paints in PyTorch', () => {
  const f = json(data('noise.json')), net = Noise.painter(readWeights(buffer(data('noise.bin')), f.layout), f); all(net(Float32Array.from(f.check.noise), 0.6, 7), f.check.v, 6e-3);
  const [a, b] = Noise.keep(0.3); near(a * a + b * b, 1, 1e-12); near(Noise.keep(1)[0], 0, 1e-9);
});
test('noise: with the best guess, a cloud of noise becomes the shape', () => {
  const heart = Noise.SHAPES.heart(60), away = (p) => Math.min(...heart.map((m) => Math.hypot(p[0] - m[0], p[1] - m[1]))); let cloud = Noise.cloud(80, 2); const before = sum(cloud.map(away)) / 80;
  for (let i = 20; i > 0; i -= 1) cloud = cloud.map((p) => Noise.stepBack(p, Noise.bestGuess(p, heart, i / 20), i / 20, (i - 1) / 20)); assert.ok(sum(cloud.map(away)) / 80 < 0.05 && before > 0.3);
  all(Noise.bestGuess([0.2, 0.1], [[1, 0]], 0.5), [1, 0], 1e-12);
});
test('arena: points explain the votes, and votes needed keep their promise', () => {
  const r = rng(8), strong = [300, 100, 0, -100, -300], votes = Array.from({ length: 6000 }, () => { const a = Math.floor(r() * 5), b = (a + 1 + Math.floor(r() * 4)) % 5; return r() < Arena.chance(strong[a], strong[b]) ? [a, b] : [b, a]; }), p = Arena.points(5, votes); all(p.map((v) => v - p[2]), strong, 40);
  near(Arena.chance(400, 0), 10 / 11, 1e-12); near(sum(Arena.counts(37, 0.3)), 1, 1e-9); const n = Arena.votesNeeded(0.55); assert.ok(Arena.onTop(n, 0.55) >= 0.95 && Arena.onTop(n - 2, 0.55) < 0.95); assert.equal(Arena.round(5, r).length, 10);
  const tie = Arena.points(2, [[0, 1, true]]); near(tie[0], tie[1], 1e-9); const [low, high] = Arena.spread(5, votes.slice(0, 200), 60)[0]; assert.ok(low < high);
});
test('pairs: the loss of CLIP as in PyTorch, and learning brings partners together', () => {
  const { cos, scale, loss } = ref.contrast; near(Pairs.contrast(cos, scale).loss, loss, 1e-9); near(sum(Pairs.softmax([1, 2, 3])), 1, 1e-12);
  let s = { photos: [0.3, 2, 4], texts: [3, 5, 1] }, first; for (let i = 0; i < 400; i += 1) { s = Pairs.learn(s.photos, s.texts, 5, 0.2); first ??= s.loss; } assert.ok(s.loss < first / 5, `${first} ${s.loss}`); s.photos.forEach((a, i) => assert.equal(s.texts.map((b) => Math.cos(a - b)).reduce((m, v, k, l) => (v > l[m] ? k : m), 0), i));
});
test('search: rare words count, both lists together, and pieces cover the whole text', () => {
  const k = Search.keywords(['the cat sat on the mat', 'the dog sat', 'a kernel panic in the dog house']); near(k.rare('the'), Math.log(1 + 0.5 / 3.5), 1e-12); assert.ok(k.rare('kernel') > k.rare('dog')); assert.deepEqual(Search.ranked(k.scores('dog kernel')), [2, 1, 0]); assert.equal(k.rare('zebra'), 0); assert.equal(k.scores('zebra').every((v) => v === 0), true);
  const both = Search.fuse([[3, 2, 0], [1, 2, 3]]); near(both[0], 1 / 61 + 1 / 63, 1e-12); near(both[1], 2 / 62, 1e-12); near(both[2], 1 / 61, 1e-12); assert.equal(Search.place([1, 5, 3], [2]), 1); near(Search.cosine([1, 0], [0.6, 0.8]), 0.6, 1e-12);
});
test('forms: only text that can still become a form is allowed', () => {
  assert.equal(Forms.FORMS.length, 280); assert.ok(Forms.allowed('', ' {"day": "Fri') && !Forms.allowed('', ' {"day": "Someday')); assert.ok(!Forms.allowed(' {"day": "Friday"', '')); for (const f of Forms.FORMS.slice(0, 5)) { const v = Forms.read(f); assert.equal(v.length, 3); } assert.equal(Forms.read('{"day": "Friday", "people": 21, "inside": true}'), null); assert.deepEqual(Forms.read(' {"day": "Friday", "people": 2, "inside": false} '), ['Friday', 2, false]);
});
test('judges: agreement beyond luck as in scikit-learn', () => { const { a, b, kappa } = ref.kappa; near(Judges.kappa(a, b), kappa, 1e-9); near(Judges.kappa(a, a), 1, 1e-12); near(Judges.agreement([1, 0, 1, 1], [1, 1, 1, 0]), 0.5, 1e-12); });
test('LoRA: the detour is a product of two small tables, and Shakespeare’s voice knows Shakespeare', () => {
  const small = { a: Float32Array.from([1, 2, 3, 0, 1, 0]), b: Float32Array.from([1, 2, 10, 20]), in: 3, out: 2 }; all(Lora.change(small), [1, 12, 3, 2, 24, 6], 1e-6); all(Lora.change(small, 0.5), [0.5, 6, 1.5, 1, 12, 3], 1e-6);
  const facts = json(data('voices.json')), shape = json(data('stories.json')), base = readWeights(buffer(data('stories-next.bin')), shape.layout), detours = Lora.readDetours(buffer(data('voices.bin')), facts, shape), tok = tokenizer(shape), text = tok.encode('oh good horatio, ile take the ghosts word for a thousand pound.');
  const loss = (p) => { const seen = transformer(p, shape, true).survey(text); return sum(seen.map((s) => s.loss)) / seen.length; }; assert.equal(Lora.blend(base, detours, [0, 0, 0, 0, 0])['blocks.0.qkv.weight'], base['blocks.0.qkv.weight']); assert.ok(loss(Lora.blend(base, detours, [1, 0, 0, 0, 0])) < loss(base) - 1); near(Lora.size(detours[0]), 32768, 0);
});
