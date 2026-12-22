import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { parse, walk, inline } from '../js/markdown.js';
import { LESSONS, MODULES, LEVELS, lessonById, moduleById, plan, totalHours } from '../js/data/curriculum.js';
import { GLOSSARY, termById } from '../js/data/glossary.js';
import { ALGORITHMS } from '../js/data/algorithms.js';
import { LABS, labById } from '../js/data/labs.js';
import { PROJECTS } from '../js/data/projects.js';
import { buildIndex, query } from '../js/search.js';

const katex = createRequire(import.meta.url)('../js/vendor/katex/katex.min.js');
const root = new URL('../', import.meta.url);
const read = (file) => readFileSync(new URL(file, root), 'utf8');
const typeset = (tex, where) => { try { katex.renderToString(tex, { throwOnError: true, strict: 'error' }); } catch (e) { assert.fail(`${where}: ${e.message}`); } };
const VIZ = ['regression', 'boundary', 'descent', 'threshold', 'digits', 'fourways'];
const SECTIONS = ['what-are-we-learning', 'why-does-it-matter', 'the-idea-in-plain-words', 'see-it-happen', 'the-mathematics', 'a-worked-example', 'build-it-from-scratch', 'the-same-thing-with-a-library', 'common-mistakes', 'try-it-yourself', 'check-your-understanding', 'summary', 'further-reading'];

/** Every internal address the site can produce must lead somewhere. */
function resolves(href) {
  const [name = '', id, section] = href.replace('#/', '').split('/');
  if (!id) return ['', 'path', 'courses', 'playground', 'algorithms', 'projects', 'research', 'career', 'glossary', 'progress'].includes(name);
  if (name === 'learn') return Boolean(lessonById(id)) && (!section || parse(read(lessonById(id).file)).some((n) => n.id === section));
  if (name === 'courses') return Boolean(moduleById(id));
  if (name === 'playground') return Boolean(labById(id)?.live);
  if (name === 'algorithms') return ALGORITHMS.some((a) => a.id === id);
  if (name === 'glossary') return Boolean(termById(id));
  return false;
}
function check(tree, where) {
  const text = (s) => { for (const n of inline(s)) visit(n); };
  const visit = (n) => {
    if (n.type === 'math' || n.type === 'mathblock') typeset(n.text, where);
    if (n.type === 'term') assert.ok(termById(n.id), `${where}: unknown term ${n.id}`);
    if (n.type === 'link' && n.href.startsWith('#')) assert.ok(resolves(n.href), `${where}: broken link ${n.href}`);
    if (n.type === 'link' && !n.href.startsWith('#')) assert.match(n.href, /^https:\/\//);
    if (n.type === 'lab') assert.ok(VIZ.includes(n.name), `${where}: unknown lab ${n.name}`);
    if (n.type === 'quiz') {
      assert.equal(new Set(n.questions.map((q) => q.id)).size, n.questions.length);
      for (const q of n.questions) {
        assert.equal(q.options.filter((o) => o.ok).length, 1, `${where} ${q.id}: exactly one right answer`);
        text(q.q);
        q.options.forEach((o) => { assert.ok(o.why, `${where} ${q.id}: every option is explained`); text(o.t); text(o.why); });
      }
    }
    if (n.type === 'exercise') { assert.ok(Number.isFinite(n.answer) && n.tolerance > 0 && n.hints.length && n.solution.length); [n.q, ...n.hints, ...n.solution].forEach(text); (n.slips || []).forEach((s) => assert.ok(Math.abs(s.value - n.answer) > n.tolerance)); }
  };
  walk(tree, visit);
}

for (const lesson of LESSONS) {
  test(`lesson: ${lesson.id}`, () => {
    const source = read(lesson.file), tree = parse(source);
    check(tree, lesson.id);
    const ids = tree.filter((n) => n.type === 'heading').map((n) => n.id);
    SECTIONS.forEach((s) => assert.ok(ids.includes(s), `missing section ${s}`));
    assert.equal(new Set(ids).size, ids.length, 'section names are unique');
    lesson.formulas.forEach(([, tex]) => typeset(tex, lesson.id));
    const quiz = tree.find((n) => n.type === 'quiz').questions.map((q) => q.options.findIndex((o) => o.ok));
    assert.ok(new Set(quiz).size > 1, 'the right answer is not always in the same place');
    assert.ok(!source.includes('—'), 'house style: no em dashes');
  });
}
test('career page', () => check(parse(read('content/pages/career.md')), 'career'));
test('curriculum: prerequisites come first and every module is reachable', () => {
  assert.equal(MODULES.length, 25); assert.equal(LEVELS.length, 7);
  MODULES.forEach((m, i) => { assert.equal(m.n, i + 1); m.needs.forEach((n) => assert.ok(n < m.n, `${m.title} needs a later module`)); });
  LESSONS.forEach((l) => assert.ok(moduleById(l.module)));
  const p = plan(5); assert.ok(Math.abs(p[24].to * 5 - totalHours()) < 1e-9);
});
test('glossary: complete and cross-linked', () => GLOSSARY.forEach((g) => {
  assert.ok(g.plain && g.example, g.id);
  if (g.tex) typeset(g.tex, g.id);
  g.related.forEach((id) => assert.ok(termById(id), `${g.id} relates to missing ${id}`));
  g.lessons.forEach((id) => assert.ok(lessonById(id)));
}));
test('algorithms, labs and projects point at real things', () => {
  ALGORITHMS.forEach((a) => { typeset(a.tex, a.id); assert.ok(labById(a.lab).live); assert.ok(!a.lesson || lessonById(a.lesson)); assert.ok(existsSync(new URL(a.source, root))); });
  LABS.forEach((l) => assert.ok(l.live || l.phase));
  const all = PROJECTS.flatMap(([, , list]) => list); assert.equal(all.length, 20); all.forEach(([, needs]) => assert.ok(moduleById(needs)));
});
test('markdown: hostile input stays text', () => {
  const tree = parse('<img src=x onerror=alert(1)> [x](javascript:alert(1)) **b**');
  assert.ok(!JSON.stringify(tree).includes('"href"')); assert.equal(tree[0].children[0].type, 'text');
  assert.throws(() => parse('::: idea\nnever closed'), /never closed/);
});
test('search: finds the right thing first, and every result leads somewhere', () => {
  const index = buildIndex();
  index.forEach((i) => assert.ok(resolves(i.href), `${i.title}: ${i.href}`));
  const first = (q) => query(index, q)[0]?.title;
  assert.match(first('gradient'), /gradient/i); assert.equal(first('learning rate'), 'Learning rate'); assert.match(first('linear reg'), /Linear regression/); assert.equal(first('bayes'), 'Mathematics for ML');
  assert.deepEqual(query(index, 'zzzz'), []); assert.deepEqual(query(index, '   '), []);
});
