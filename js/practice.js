// Practice problems: checking answers is pure and tested; the widgets below only draw and listen.
// Nothing a learner types is ever run. Answers are compared with outputs recorded from real Python.
import { h, swap, announce } from './dom.js';
import { inline } from './markdown.js';
import { inlineNodes } from './render.js';
import { tokens } from './highlight.js';

const flat = (line) => line.trim().replace(/\s+/g, ' ').replace(/\s*([[\](){},:])\s*/g, '$1');
/** Printed output, ignoring spacing that nobody should have to count. */
export const sameOutput = (typed, real) => {
  const clean = (text) => text.replace(/[“”]/g, '"').replace(/[‘’]/g, "'").replace(/−/g, '-').replace(/\r/g, '').split('\n').map(flat).filter(Boolean).join('\n');
  return clean(typed) === clean(real);
};
/** A fragment of code, ignoring spaces and the choice of quotes. */
export const tidyCode = (text) => text.replace(/[“”‘’']/g, '"').replace(/−/g, '-').replace(/("[^"]*")|\s+/g, (all, quoted, at, whole) => quoted ?? (/\w/.test(whole[at - 1] || '') && /\w/.test(whole[at + all.length] || '') ? ' ' : ''));
export function checkFill(problem, typed) {
  const mine = tidyCode(typed);
  if (problem.answers.some((a) => tidyCode(a) === mine)) return { ok: true };
  const slip = Object.entries(problem.slips).find(([text]) => tidyCode(text) === mine);
  return { ok: false, say: slip?.[1] };
}
/** Identical lines are interchangeable, so orders are compared by their text. */
export const checkOrder = (problem, order) => problem.orders.some((good) => good.length === order.length && good.every((line, i) => problem.lines[line] === problem.lines[order[i]]));

/** A fixed shuffle for each problem that is never already solved. */
export function shuffled(problem) {
  const out = problem.lines.map((_, i) => i);
  let seed = [...problem.id].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);
  do for (let i = out.length - 1; i > 0; i -= 1) { seed = (seed * 48271 + 11) % 2147483647; const j = seed % (i + 1); [out[i], out[j]] = [out[j], out[i]]; } while (checkOrder(problem, out));
  return out;
}

const rich = (text) => inlineNodes(inline(text));
const paint = (text) => tokens(text, 'python').map(([kind, t]) => (kind ? h('span', { class: kind }, t) : t));
const block = (code) => h('div', { class: 'code' }, h('pre', { tabindex: 0 }, h('code', {}, paint(code))));
export const KINDS = { predict: 'Predict the output', fill: 'Fill the gap', order: 'Order the lines', bug: 'Find the wrong line' };

/** One problem. `solved` is called the first time it is answered correctly without giving up. */
export function problemCard(problem, { onsolve }) {
  const verdict = h('p', { class: 'verdict', role: 'status' });
  const after = h('div', { class: 'after' });
  let over = false, tries = 0;
  const say = (text, good) => { verdict.className = `verdict ${good ? 'good' : 'bad'}`; swap(verdict, rich(text)); };
  const explain = (extra) => swap(after, h('div', { class: 'callout note' }, extra, h('p', {}, rich(problem.explain))));
  const win = (extra) => { over = true; const xp = onsolve(); say(`Correct.${xp ? ` +${xp} XP.` : ''}`, true); explain(extra); giveUp.hidden = true; };
  const miss = (text) => { tries += 1; giveUp.hidden = tries < 2; say(text, false); };
  const real = (text) => h('div', { class: 'output' }, h('p', {}, 'Prints'), h('pre', { tabindex: 0 }, text));
  const giveUp = h('button', { type: 'button', class: 'btn quiet', hidden: true, onclick: () => { over = true; giveUp.hidden = true; say('Here is the answer. Come back to this one tomorrow.', false); explain(reveal()); } }, 'Show the answer');
  let body, reveal;

  if (problem.kind === 'predict') {
    const lines = problem.answer.split('\n').length;
    const box = h('textarea', { class: 'field type-in', id: `p-${problem.id}`, rows: Math.max(2, lines), spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', placeholder: 'Type what it prints' });
    const go = () => {
      if (over) return;
      if (!box.value.trim()) { say('Type what you think it prints first.', false); return; }
      if (sameOutput(box.value, problem.answer)) { win(real(problem.answer)); return; }
      const typed = box.value.trim().split('\n').length;
      miss(typed !== lines ? `Not yet. It prints ${lines} ${lines === 1 ? 'line' : 'lines'}, and you have ${typed}.` : 'Not yet. Go through it line by line and note what each name holds.');
    };
    box.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); go(); } });
    reveal = () => real(problem.answer);
    body = [block(problem.code), h('label', { class: 'sr', for: box.id }, 'What does it print?'), box, h('div', { class: 'btn-row' }, h('button', { type: 'button', class: 'btn primary', onclick: go }, 'Check'), giveUp)];
  } else if (problem.kind === 'fill') {
    const [before, rest] = problem.code.split('___');
    const input = h('input', { class: 'gap', 'aria-label': 'The missing code', spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', size: Math.max(8, Math.min(24, problem.answers[0].length + 2)) });
    reveal = () => [h('p', {}, 'One answer that works: ', h('code', {}, problem.answers[0])), real(problem.prints)];
    const form = h('form', { onsubmit: (e) => {
      e.preventDefault();
      if (over) return;
      if (!input.value.trim()) { say('The gap is still empty.', false); return; }
      const result = checkFill(problem, input.value);
      if (result.ok) win(real(problem.prints)); else miss(result.say || 'Not one of the answers we have checked. Look at what the result has to be.');
    } }, h('div', { class: 'code' }, h('pre', { tabindex: 0 }, h('code', {}, paint(before), input, paint(rest)))), h('div', { class: 'btn-row' }, h('button', { class: 'btn primary' }, 'Check'), giveUp));
    body = [form];
  } else if (problem.kind === 'order') {
    const start = shuffled(problem);
    let mine = [];
    const pool = h('div', { class: 'lines pool', role: 'group', 'aria-label': 'Lines to use' }), done = h('div', { class: 'lines built', role: 'group', 'aria-label': 'Your program, in order' });
    const draw = (focus) => {
      const line = (i, n, act) => h('button', { type: 'button', onclick: () => { if (!over) act(); } }, n === null ? null : h('span', { class: 'num' }, n + 1), h('code', {}, paint(problem.lines[i])));
      swap(done, mine.length ? mine.map((i, n) => line(i, n, () => { mine.splice(n, 1); draw('pool'); })) : h('p', { class: 'fine' }, 'Press the lines below in the order they should run.'));
      const left = start.filter((i) => !mine.includes(i));
      swap(pool, left.map((i) => line(i, null, () => { mine.push(i); draw('pool'); })));
      pool.hidden = !left.length;
      if (focus) ((left.length ? pool : done).querySelector('button'))?.focus({ preventScroll: true });
    };
    draw();
    reveal = () => [block(problem.orders[0].map((i) => problem.lines[i]).join('\n')), real(problem.prints)];
    body = [done, pool, h('div', { class: 'btn-row' }, h('button', { type: 'button', class: 'btn primary', onclick: () => {
      if (over) return;
      if (mine.length < problem.lines.length) { say('Use every line first.', false); return; }
      if (checkOrder(problem, mine)) win(real(problem.prints)); else miss('Not in this order. Which line needs something that another line creates?');
    } }, 'Check'), h('button', { type: 'button', class: 'btn quiet', onclick: () => { if (!over) { mine = []; draw('pool'); } } }, 'Start again'), giveUp)];
  } else {
    const code = problem.code.split('\n');
    const rows = code.map((text, i) => h('button', { type: 'button', 'aria-label': `Line ${i + 1}: ${text || 'empty'}`, disabled: !text.trim(), onclick: (e) => {
      if (over) return;
      if (i + 1 === problem.line) { e.currentTarget.classList.add('found'); win(reveal()); } else { e.currentTarget.classList.add('missed'); miss(`Line ${i + 1} is fine as it is.`); }
    } }, h('span', { class: 'num' }, i + 1), h('code', {}, paint(text))));
    reveal = () => [h('p', {}, `Line ${problem.line} should be:`), block(problem.fixed), real(problem.prints)];
    body = [h('div', { class: 'lines bug', role: 'group', 'aria-label': 'Choose the wrong line' }, rows), giveUp];
  }
  announce('');
  return h('article', { class: 'problem' }, h('p', { class: 'problem-kind' }, KINDS[problem.kind], h('span', { class: 'stars', 'aria-label': `Difficulty ${problem.level} of 3` }, '●'.repeat(problem.level), h('i', {}, '●'.repeat(3 - problem.level)))), h('p', { class: 'problem-ask' }, rich(problem.prompt)), body, verdict, after);
}
