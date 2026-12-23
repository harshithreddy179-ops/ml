// The laboratories of modules 21 to 24 against scikit-learn, SciPy, Gymnasium and NetworkX (see make_production_reference.py).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as Bikes from '../js/algorithms/bikes.js';
import * as Queue from '../js/algorithms/queue.js';
import * as Plumbing from '../js/algorithms/plumbing.js';
import * as Release from '../js/algorithms/release.js';
import * as Duels from '../js/algorithms/duels.js';
import * as Maze from '../js/algorithms/maze.js';
import * as Pole from '../js/algorithms/pole.js';
import * as Club from '../js/algorithms/club.js';
import * as Spring from '../js/algorithms/spring.js';
import * as Crew from '../js/algorithms/crew.js';
import { board } from '../js/algorithms/climb.js';
import { rng } from '../js/algorithms/random.js';

const file = (name) => readFileSync(new URL(name, import.meta.url), 'utf8'), ref = JSON.parse(file('./reference-production.json'));
const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} is not within ${eps} of ${b}`);
const all = (a, b, eps) => { assert.equal(a.length, b.length); a.forEach((v, i) => near(v, b[i], eps)); };
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;

test('bikes: the weights of scikit-learn, and training again helps a growing city', () => {
  const days = Bikes.readTable(file('../assets/data/bikes.csv')), X = days.map((d) => Bikes.describe(d)), y = days.map((d) => d.rides);
  assert.equal(days.length, 731); all(Bikes.fit(X.slice(0, 200), y.slice(0, 200)), ref.bikes, 1e-4);
  const once = Bikes.live(X, y, { start: 365, every: 0, window: 365 }), weekly = Bikes.live(X, y, { start: 365, every: 7, window: 60 });
  assert.equal(once.trained.length, 1); assert.ok(weekly.error < 0.7 * once.error); assert.equal(weekly.errors.length, 366);
});
test('drift: the stability index as computed with NumPy, zero for equal crowds', () => { near(Bikes.psi(ref.psi.a, ref.psi.b), ref.psi.value, 1e-9); near(Bikes.psi(ref.psi.a, ref.psi.a), 0, 1e-12); });
test('queue: nobody is served twice at once, and the mean wait agrees with the formula', () => {
  const log = Queue.serve({ rate: 6, seconds: 0.1, people: 60000 }, rng(3)); log.forEach((p, i) => { assert.ok(p.start >= p.came && (!i || p.start >= log[i - 1].end - 1e-9)); });
  near(mean(Queue.waits(log)), Queue.expected(6, 0.1), 0.006); assert.equal(Queue.expected(10, 0.1), Infinity);
  const two = Queue.serve({ rate: 6, seconds: 0.1, servers: 2, people: 20000 }, rng(3)); assert.ok(mean(Queue.waits(two)) < mean(Queue.waits(log))); assert.equal(Queue.percentile([1, 2, 3, 4], 50), 3);
});
test('pipeline: a change reruns exactly what depends on it', () => {
  const files = { data: 1, rules: 1, features: 1, settings: 1, exam: 1, wording: 1 }, store = new Set(Plumbing.plan(files, new Set()).map((s) => s.mark)), rerun = (change) => Plumbing.plan({ ...files, ...change }, store).filter((s) => !s.kept).map((s) => s.id);
  assert.deepEqual(rerun({}), []); assert.deepEqual(rerun({ settings: 2 }), ['train', 'judge', 'report']); assert.deepEqual(rerun({ wording: 2 }), ['report']); assert.equal(rerun({ data: 2 }).length, 6);
  assert.equal(Plumbing.mark('a'), 'e40c292c'); // published test value of FNV-1a
});
test('container: a layer is kept only if all above it are', () => {
  const files = { list: 1, model: 1, code: 1 }, good = ['from', 'needs', 'install', 'model', 'code', 'cmd'], poor = ['from', 'needs', 'code', 'install', 'model', 'cmd'], cost = (order) => { const store = new Set(Plumbing.build(order, files, new Set()).map((l) => l.mark)); return Plumbing.build(order, { ...files, code: 2 }, store).reduce((s, l) => s + l.spent, 0); };
  assert.equal(cost(good), 1); assert.equal(cost(poor), 97); assert.equal(Plumbing.broken(good), null); assert.ok(Plumbing.broken(['install', 'from'])); assert.ok(Plumbing.broken(['from', 'install', 'needs']));
});
test('release: a small first stage protects people, and a good version is rarely stopped', () => {
  const runs = (plan, bad) => Array.from({ length: 40 }, (_, i) => Release.release({ ...Release.PLANS[plan], bad }, rng(i + 1)));
  assert.ok(mean(runs('canary', 0.1).map((r) => r.hit)) < mean(runs('all', 0.1).map((r) => r.hit))); assert.ok(runs('canary', 0.1).every((r) => r.stopped)); assert.ok(runs('canary', 0.02).filter((r) => r.stopped).length <= 2);
  assert.equal(Release.release({ stages: [1], bad: 0.3, shadow: true }, rng(1)).hit, 0);
});
test('duels: the coin test of SciPy, and more seeds mean fewer upsets', () => {
  ref.coin.forEach(([x, y, p]) => near(Duels.coin(x, y), p, 1e-9)); assert.deepEqual(Duels.table([1, 1, 0, 0], [1, 0, 1, 0]), { both: 1, onlyA: 1, onlyB: 1, none: 1 });
  const a = [70, 74, 78, 82], b = [72, 76, 80, 84]; assert.ok(Duels.upsets(a, b, 10, 4000, rng(1)) < Duels.upsets(a, b, 1, 4000, rng(1))); const d = Duels.redraw([1, 0, 1, 0], [1, 1, 1, 0], 200, rng(1)); assert.ok(d[0] >= 0 && d.at(-1) <= 100);
});
test('climb: coin tosses rise on the open half only', () => { const b = board(200, 2000, rng(4)); for (let i = 0; i < 150; i += 1) b.enter(); const last = b.history.at(-1); assert.ok(last.open > 0.6, String(last.open)); assert.ok(last.secret < 0.55, String(last.secret)); });
test('maze: Q-learning finds the values of an exact calculation', () => {
  const l = Maze.learner(Maze.WORLD, rng(2)); for (let i = 0; i < 4000; i += 1) l.episode({ explore: 0.5, learn: 0.3, future: 0.95 });
  const { way, home } = l.path(); assert.ok(home); way.slice(0, -1).forEach(([r, c]) => near(Math.max(...l.Q[r][c]), ref.maze[r][c], 0.05));
});
test('pole: the physics of Gymnasium, and lessons make the pole stand longer', () => {
  let s = ref.pole.walk[0]; ref.pole.pushes.forEach((p, i) => { s = Pole.push(s, p === 1); all(s, ref.pole.walk[i + 1], 1e-9); });
  const random = rng(1); let w = [0, 0, 0, 0], first = 0, last = 0; for (let i = 0; i < 60; i += 1) { const out = Pole.lesson(w, random); w = out.w; if (i < 5) first += mean(out.steps); if (i >= 55) last += mean(out.steps); } assert.ok(last > 4 * first, `${first} ${last}`);
});
test('club: the friendships of NetworkX, and two known members are enough for most', () => {
  assert.deepEqual(Club.FRIENDS.map((e) => [...e].sort((a, b) => a - b)).sort((a, b) => a[0] - b[0] || a[1] - b[1]), ref.club.edges); assert.deepEqual([...Club.TEACHER].sort((a, b) => a - b), ref.club.teacher);
  const known = new Map([[0, 1], [33, -1]]); let o = Array(34).fill(0).map((_, i) => known.get(i) ?? 0); for (let i = 0; i < 6; i += 1) o = Club.listen(o, known); assert.ok(Club.right(o).filter(Boolean).length >= 31);
});
test('spring: the true curve solves its equation, and the law helps where nothing was measured', () => {
  [0, 1, 2.5, 6].forEach((t, i) => near(Spring.truth(t, 0.6, 5), ref.spring[i], 1e-7));
  const points = [0, 0.3, 0.6, 0.9, 1.2, 1.5].map((t) => [t, Spring.truth(t, 0.6, 5)]), bare = Spring.bend(points, { friction: 0.6, stiffness: 5 }), lawful = Spring.bend(points, { trust: 0.3, friction: 0.6, stiffness: 5 });
  assert.ok(Spring.miss(lawful, 0.6, 5, 2, 6) < 0.3 * Spring.miss(bare, 0.6, 5, 2, 6));
});
test('crew: the clock and the law of Amdahl', () => {
  const s = Crew.step({ machines: 4, compute: 8, megabytes: 100, link: 100 }); near(s.work, 2, 1e-12); near(s.talk, 1.5, 1e-12); near(Crew.speedup({ machines: 1, compute: 8, megabytes: 100, link: 1 }), 1, 1e-12); near(Crew.amdahl(1e9, 0.1), 10, 1e-6);
});
