import test from 'node:test';
import assert from 'node:assert/strict';
import * as progress from '../js/progress.js';
import { lessonsOf } from '../js/data/curriculum.js';

const { blank, validate, streak, daysThisWeek, schedule, addDays, dayKey, totalXp } = progress;

const at = (y, m, d) => new Date(y, m - 1, d, 15).getTime();
test('validate: rejects what is not progress', () => {
  for (const bad of [null, 5, 'x', [], {}, { v: 2 }]) assert.throws(() => validate(bad));
});
test('validate: keeps good data and drops the rest', () => {
  const out = validate({ v: 1, theme: 'neon', pace: '__proto__', daysPerWeek: 99, extra: 'x',
    lessons: { 'gradient-descent': { at: 1e12, note: '<b>' }, '<script>': { at: 1e12 }, bad: { at: 'x' } },
    quizzes: { a: { at: 1e12, score: 9, total: 4, box: 1, due: '2026-01-01' }, b: { at: 1e12, score: 3, total: 4, box: 2, due: '2026-01-01' } },
    bookmarks: ['a', 'a', 7, '../x'], events: [{ t: 1e12, type: 'lesson', id: 'a' }, { t: 1e12, type: 'lesson', id: 'a' }, { t: 1, type: 'hack', id: 'a' }] });
  assert.equal(out.theme, 'system'); assert.equal(out.pace, 'light'); assert.equal(out.daysPerWeek, 2); assert.equal(out.extra, undefined);
  assert.deepEqual(out.lessons, { 'gradient-descent': { at: 1e12 } });
  assert.deepEqual(Object.keys(out.quizzes), ['b']); assert.deepEqual(out.bookmarks, ['a']); assert.equal(out.events.length, 1); assert.equal(totalXp(out.events), 50);
  assert.deepEqual(validate(JSON.parse(JSON.stringify(blank()))), blank());
});
test('validate: cards, the year plan and its goal', () => {
  const at = 1e12, out = validate({ v: 1, goal: 'boss', yearHours: 400, roadmap: { 't:generative-ai:lora': { at, x: 1 }, 'a b': { at }, c: 5 }, cards: { bias: { at, box: 2, due: '2026-01-01', y: 1 }, z: { at, box: 9, due: '2026-01-01' }, q: { at, box: 1, due: '<b>' } } });
  assert.equal(out.goal, blank().goal); assert.equal(out.yearHours, blank().yearHours); assert.deepEqual(out.roadmap, { 't:generative-ai:lora': { at } }); assert.deepEqual(out.cards, { bias: { at, box: 2, due: '2026-01-01' } });
  progress.AIMS.forEach((goal) => assert.equal(validate({ v: 1, goal }).goal, goal)); assert.equal(validate({ v: 1, yearHours: 20 }).yearHours, 20);
});
test('streak: counts back from today, forgives a day that has just begun', () => {
  const e = [at(2026, 2, 27), at(2026, 2, 28), at(2026, 3, 1)].map((t) => ({ t }));
  assert.equal(streak(e, '2026-03-01'), 3); assert.equal(streak(e, '2026-03-02'), 3); assert.equal(streak(e, '2026-03-03'), 0); assert.equal(streak([], '2026-03-03'), 0);
});
test('week: Monday to Sunday', () => { const e = [at(2026, 12, 20), at(2026, 12, 21), at(2026, 12, 22), at(2026, 12, 22)].map((t) => ({ t })); assert.equal(daysThisWeek(e, '2026-12-22'), 2); });
test('review schedule: grows on success, resets on a slip, ignores cramming', () => {
  const one = schedule(null, true, '2026-01-01'); assert.deepEqual(one, { box: 1, due: '2026-01-02' });
  assert.deepEqual(schedule(one, true, '2026-01-01'), one);
  assert.deepEqual(schedule(one, true, '2026-01-02'), { box: 2, due: '2026-01-05' });
  assert.deepEqual(schedule({ box: 5, due: '2026-01-02' }, false, '2026-01-02'), { box: 1, due: '2026-01-03' });
});
test('dates: month ends and leap days', () => { assert.equal(addDays('2028-02-28', 1), '2028-02-29'); assert.equal(addDays('2026-12-31', 1), '2027-01-01'); assert.match(dayKey(), /^\d{4}-\d\d-\d\d$/); });
test('explanations stay open until somebody says otherwise', () => {
  assert.equal(blank().explain, true); assert.equal(validate({ v: 1, explain: false }).explain, false); assert.equal(validate({ v: 1, explain: 'no' }).explain, true);
});
test('mastery: every rung counts real work and points at what is missing', () => {
  const lessons = lessonsOf('m9'), project = ['A', 'm9', 'text', 'spam-filter'], [first] = lessons, tasks = lessons.reduce((n, l) => n + l.tasks, 0);
  const counts = () => progress.mastery(lessons, [project]).map(([, done, all]) => [done, all]);
  assert.deepEqual(counts(), [[0, lessons.length], [0, lessons.length], [0, tasks], [0, 1]]);
  progress.completeLesson(first.id); progress.finishQuiz(first.id, 2, 4, []);
  assert.deepEqual(counts().slice(0, 2), [[1, lessons.length], [0, lessons.length]], 'half a quiz is not remembered');
  progress.finishQuiz(first.id, 4, 4, []);
  assert.equal(counts()[1][0], 1); assert.equal(progress.mastery(lessons, [project])[1][4], `#/learn/${lessons[1].id}/check-your-understanding`);
  progress.finishProject('spam-filter'); assert.deepEqual(counts()[3], [1, 1]); assert.equal(progress.mastery(lessons, [project])[3][4], null);
  assert.equal(progress.mastery(lessons, []).length, 3, 'no project, no fourth rung');
});
