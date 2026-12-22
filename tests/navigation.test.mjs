import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LESSONS, lessonById } from '../js/data/curriculum.js';
import { RUNGS, STARTS } from '../js/data/placement.js';
import { TASKS, ALGORITHMS } from '../js/data/algorithms.js';
import { stepsOf, STEPS } from '../js/steps.js';
import { parse } from '../js/markdown.js';
import * as progress from '../js/progress.js';

test('steps: every section of every lesson belongs to one of at most five steps, in order', () => LESSONS.forEach((lesson) => {
  const sections = parse(readFileSync(new URL(`../${lesson.file}`, import.meta.url), 'utf8')).filter((n) => n.type === 'heading' && n.level === 2).map(({ id, text }) => ({ id, text }));
  const steps = stepsOf(sections);
  assert.deepEqual(steps.flatMap((x) => x.sections), sections, lesson.id);
  assert.ok(steps.length >= 3 && steps.length <= 5, `${lesson.id} has ${steps.length} steps`);
  assert.equal(new Set(steps.map((x) => x.name)).size, steps.length, `${lesson.id} repeats a step`);
  assert.ok(steps.every((x) => x.name === 'Learn' || STEPS.includes(x.name)));
}));
test('lessons build only on earlier lessons', () => LESSONS.forEach((lesson, at) => {
  assert.equal(new Set(lesson.needs).size, lesson.needs.length);
  lesson.needs.forEach((id) => { const before = LESSONS.findIndex((l) => l.id === id); assert.ok(before >= 0 && before < at, `${lesson.id} needs ${id}`); });
}));
test('starting points exist, and every placement question has one right answer', () => {
  STARTS.forEach(([, , id]) => assert.ok(lessonById(id), id));
  const order = RUNGS.map((r) => LESSONS.indexOf(lessonById(r.lesson)));
  assert.ok(order.every((x, i) => x >= 0 && (i === 0 || x > order[i - 1])), 'later steps begin at later lessons');
  RUNGS.flatMap((r) => r.questions).forEach((q) => { assert.equal(q.options.filter((o) => o[1]).length, 1, q.q); assert.ok(q.why); });
});
test('every algorithm can be found with a filter, and no filter is empty', () => {
  ALGORITHMS.forEach((a) => assert.ok(TASKS.some(([word]) => a.task.includes(word)), a.id));
  TASKS.forEach(([word]) => assert.ok(ALGORITHMS.some((a) => a.task.includes(word)), word));
});
test('continuing: the open lesson first, then the next unfinished one, then what was skipped', () => {
  assert.deepEqual([progress.resume().lesson.id, progress.resume().started], [LESSONS[0].id, false]);
  progress.set({ last: 'vectors' }); progress.keepPlace('vectors', 'the-mathematics');
  assert.equal(progress.resume().href, '#/learn/vectors/the-mathematics');
  progress.completeLesson('vectors');
  assert.equal(progress.resume().lesson.id, 'matrices'); assert.equal(progress.resume().href, '#/learn/matrices');
  progress.keepPlace('vectors', 'summary'); assert.equal(progress.lessonHref('vectors'), '#/learn/vectors', 'a finished lesson has no place to go on from');
  LESSONS.slice(LESSONS.indexOf(lessonById('vectors'))).forEach((l) => progress.completeLesson(l.id));
  assert.equal(progress.resume().lesson.id, LESSONS[0].id);
  LESSONS.forEach((l) => progress.completeLesson(l.id)); assert.equal(progress.resume(), null);
  assert.deepEqual(progress.tally(LESSONS), { done: LESSONS.length, all: LESSONS.length });
});
test('places in an imported file are checked', () => {
  const { places } = progress.validate({ v: 1, places: { vectors: 'summary', matrices: '<img src=x>', '../x': 'summary', gradients: 7 } });
  assert.deepEqual(places, { vectors: 'summary' });
});
