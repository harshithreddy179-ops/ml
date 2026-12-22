import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { parse, walk, inline, statements } from '../js/markdown.js';
import { LESSONS, MODULES, LEVELS, lessonById, moduleById, plan, totalHours } from '../js/data/curriculum.js';
import { GLOSSARY, termById } from '../js/data/glossary.js';
import { ALGORITHMS } from '../js/data/algorithms.js';
import { LABS, labById } from '../js/data/labs.js';
import { PROJECTS, projectById } from '../js/data/projects.js';
import { sameOutput, checkFill, checkOrder, shuffled } from '../js/practice-check.js';
import { buildIndex, query } from '../js/search.js';

const katex = createRequire(import.meta.url)('../js/vendor/katex/katex.min.js');
const root = new URL('../', import.meta.url);
const read = (file) => readFileSync(new URL(file, root), 'utf8');
const typeset = (tex, where) => { try { katex.renderToString(tex, { throwOnError: true, strict: 'error' }); } catch (e) { assert.fail(`${where}: ${e.message}`); } };
const VIZ = [...readFileSync(new URL('../js/visualizations/index.js', import.meta.url), 'utf8').matchAll(/^  (\w+): \(\) => import/gm)].map((m) => m[1]);
const PRACTICE_BANK = JSON.parse(readFileSync(new URL('../assets/data/practice.json', import.meta.url), 'utf8'));
const SECTIONS = ['what-are-we-learning', 'why-does-it-matter', 'the-idea-in-plain-words', 'see-it-happen', 'the-mathematics', 'a-worked-example', 'build-it-from-scratch', 'the-same-thing-with-a-library', 'common-mistakes', 'try-it-yourself', 'check-your-understanding', 'summary', 'further-reading'];

const FEWER = ['what-are-we-learning', 'common-mistakes', 'try-it-yourself', 'check-your-understanding', 'summary', 'further-reading'];

/** Every internal address the site can produce must lead somewhere. */
function resolves(href) {
  const [name = '', id, section] = href.replace('#/', '').split('/');
  if (!id) return ['', 'start', 'path', 'courses', 'practice', 'playground', 'algorithms', 'projects', 'research', 'career', 'glossary', 'progress'].includes(name);
  if (name === 'learn') return Boolean(lessonById(id)) && (!section || parse(read(lessonById(id).file)).some((n) => n.id === section));
  if (name === 'courses') return Boolean(moduleById(id));
  if (name === 'playground') return Boolean(labById(id)?.live);
  if (name === 'algorithms') return ALGORITHMS.some((a) => a.id === id);
  if (name === 'practice') return PRACTICE_BANK.some((t) => t.id === id);
  if (name === 'projects') return Boolean(projectById(id));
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
    (lesson.kind ? FEWER : SECTIONS).forEach((s) => assert.ok(ids.includes(s), `missing section ${s}`));
    assert.equal(new Set(ids).size, ids.length, 'section names are unique');
    lesson.formulas.forEach(([, tex]) => typeset(tex, lesson.id));
    const quiz = tree.find((n) => n.type === 'quiz').questions.map((q) => q.options.findIndex((o) => o.ok));
    assert.ok(new Set(quiz).size > 1, 'the right answer is not always in the same place');
    assert.ok(!lesson.practice || PRACTICE_BANK.some((t) => t.id === lesson.practice));
    if (/```python/.test(source)) assert.ok(existsSync(new URL(`notebooks/${lesson.id}.ipynb`, root)), 'has a notebook');
    assert.ok(!source.includes('—'), 'house style: no em dashes');
  });
}
const PROJECT_SECTIONS = ['the-problem', 'what-you-need', 'the-data', 'what-you-will-have-at-the-end', 'step-by-step', 'the-mathematics', 'starter-code', 'hints', 'common-mistakes', 'take-it-further'];
for (const [, , list] of PROJECTS) for (const [, , , id] of list) if (id) test(`project: ${id}`, () => {
  const source = read(`content/projects/${id}.md`), tree = parse(source), ids = tree.filter((n) => n.type === 'heading').map((n) => n.id);
  check(tree, id);
  PROJECT_SECTIONS.filter((s) => s !== 'the-data' || id !== 'guessing-game').forEach((s) => assert.ok(ids.includes(s), `missing ${s}`));
  assert.ok(tree.some((n) => n.lang === 'starter') && tree.some((n) => n.lang === 'tests'));
  assert.ok(tree.filter((n) => n.kind === 'hint').length >= 2);
  assert.ok(!tree.some((n) => n.lang === 'python'), 'the solution stays folded away');
  assert.ok(existsSync(new URL(`notebooks/project-${id}.ipynb`, root))); assert.ok(!source.includes('—'));
});
test('practice: every problem can be answered, and its lesson exists', () => PRACTICE_BANK.forEach((topic) => {
  assert.ok(lessonById(topic.lesson), topic.lesson); assert.ok(existsSync(new URL(`notebooks/practice-${topic.id}.ipynb`, root)));
  topic.problems.forEach((p) => {
    if (p.kind === 'predict') { assert.ok(sameOutput(p.answer, p.answer)); assert.ok(!sameOutput(`${p.answer} 1`, p.answer)); }
    if (p.kind === 'fill') p.answers.forEach((a) => assert.ok(checkFill(p, a).ok, `${topic.id}/${p.id}`));
    if (p.kind === 'order') { p.orders.forEach((o) => assert.ok(checkOrder(p, o))); assert.ok(!checkOrder(p, shuffled(p))); }
  });
}));
test('laboratories: each live one has a loader, notes and a drawing', () => {
  const notes = read('js/data/lab-notes.js'), draw = read('js/views/previews.js');
  LABS.filter((l) => l.live).forEach((l) => { assert.ok(VIZ.includes(l.id), l.id); assert.match(notes, new RegExp(`^  '?${l.id}'?: \\{`, 'm')); assert.match(draw, new RegExp(`^  ${l.id}(\\(|:)`, 'm')); });
  for (const [, id] of notes.matchAll(/lesson: '([^']+)'/g)) assert.ok(lessonById(id), id);
});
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
  const all = PROJECTS.flatMap(([, , list]) => list); assert.ok(all.length >= 20); all.forEach(([, needs]) => assert.ok(moduleById(needs)));
  assert.equal(new Set(all.map(([title]) => title)).size, all.length);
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
  assert.match(first('gradient'), /gradient/i); assert.equal(first('learning rate'), 'Learning rate'); assert.match(first('linear reg'), /Linear regression/); assert.match(first('bayes'), /Bayes/);
  assert.deepEqual(query(index, 'zzzz'), []); assert.deepEqual(query(index, '   '), []);
});

test('displayed formulas split only at outermost gaps', () => {
  assert.deepEqual(statements('a=1,\\qquad b=\\{2\\}'), ['a=1', 'b=\\{2\\}']);
  assert.deepEqual(statements('\\text{x\\qquad y}'), ['\\text{x\\qquad y}']);
  for (const l of LESSONS) walk(parse(read(l.file)), (n) => { if (n.type === 'mathblock') for (const p of statements(n.text)) typeset(p, l.id); });
});
