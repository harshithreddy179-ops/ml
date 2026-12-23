// Writes assets/data/lessons.json: the plain text of the lessons of modules 1 to 20, for the project “Semantic search engine”.
// Run it again after lessons have changed: node training/build_library.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { parse } from '../js/markdown.js';
import { LESSONS, MODULES } from '../js/data/curriculum.js';
import { termById } from '../js/data/glossary.js';
import { QUESTIONS } from './library_questions.mjs';

const KEEP = ['What are we learning?', 'Why does it matter?', 'The idea in plain words', 'Common mistakes', 'Summary'];
const SIGNS = { cdot: '·', times: '×', approx: '≈', le: '≤', ge: '≥', ne: '≠', to: '→', infty: '∞', pm: '±', alpha: 'alpha', beta: 'beta', gamma: 'gamma', lambda: 'lambda', sigma: 'sigma', mu: 'mu', theta: 'theta', eta: 'eta', pi: 'pi', sum: 'sum', ln: 'ln', log: 'log', sqrt: 'root', partial: 'd', nabla: 'gradient' };
/** A short formula inside a sentence, readable without LaTeX. */
const maths = (tex) => tex.replace(/\\text\{([^}]*)\}/g, '$1').replace(/\\[,;! ]/g, ' ').replace(/\\([a-z]+)/gi, (_, name) => SIGNS[name] ?? '').replace(/[{}\\]/g, '');
const plain = (nodes) => (nodes || []).map((n) => n.type === 'term' ? n.text || termById(n.id).term : n.children ? plain(n.children) : n.type === 'math' ? maths(n.text) : n.text || '').join('');
/** One string for each paragraph, list item and callout. */
function pieces(block) {
  if (block.type === 'paragraph') return [plain(block.children)];
  if (block.type === 'list') return block.items.map((item) => Array.isArray(item) ? plain(item) : plain(item.children));
  if (block.type === 'callout' || block.type === 'fold') return [[block.title && !/[.?!:]$/.test(block.title) ? `${block.title}.` : block.title, ...block.children.flatMap(pieces)].filter(Boolean).join(' ')];
  return [];
}
const lessons = LESSONS.filter((l) => Number(l.module.slice(1)) <= 20).map((lesson) => {
  const text = []; let on = false;
  for (const block of parse(readFileSync(new URL(`../${lesson.file}`, import.meta.url), 'utf8'))) {
    if (block.type === 'heading') { on = KEEP.includes(plain(block.children)); continue; }
    if (on) text.push(...pieces(block).map((t) => t.replace(/\s+/g, ' ').replace(/ ([,.])/g, '$1').trim()).filter((t) => t.split(' ').length > 3 && !/^After this lesson/.test(t)));
  }
  return { id: lesson.id, title: lesson.title, module: MODULES.find((m) => m.id === lesson.module).title, summary: lesson.summary, text };
});
const ids = new Set(lessons.map((l) => l.id));
for (const [q, right] of QUESTIONS) for (const id of right) if (!ids.has(id)) throw new Error(`${q}: no lesson ${id}`);
const questions = QUESTIONS.map(([text, right], i) => ({ text, right, part: i % 2 ? 'sealed' : 'try' }));
writeFileSync(new URL('../assets/data/lessons.json', import.meta.url), JSON.stringify({ note: 'The lessons of this site as plain text, and questions with the lessons that answer them.', lessons, questions }, null, 1) + '\n');
console.log(`${lessons.length} lessons, ${lessons.reduce((n, l) => n + l.text.length, 0)} pieces, ${questions.length} questions`);
