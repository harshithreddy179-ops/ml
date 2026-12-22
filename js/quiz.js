import { h, plural } from './dom.js';
import { inline } from './markdown.js';
import { inlineNodes } from './render.js';
import * as progress from './progress.js';

const rich = (text) => inlineNodes(inline(text));
const when = (key) => { const [y, m, d] = key.split('-').map(Number); return new Date(y, m - 1, d).toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long' }); };

export function quiz(questions, { id }) {
  const box = h('div', { class: 'quiz' });
  const begin = () => {
    const right = new Set();
    let answered = 0;
    const score = h('div', { class: 'quiz-score' });
    const previous = progress.get().quizzes[id];
    score.append(h('p', {}, previous ? `Last time: ${previous.score} of ${previous.total}. Your first answer to each question is the one that counts.` : `${plural(questions.length, 'question')}. Your first answer to each is the one that counts.`));
    const sets = questions.map((q, n) => {
      let locked = false;
      const buttons = q.options.map((option, i) => {
        const mark = h('span', { class: 'mk', 'aria-hidden': 'true' }, 'ABCDE'[i]);
        const verdict = h('span', { class: 'sr told' });
        const why = h('span', { class: 'why', hidden: true }, rich(option.why));
        const b = h('button', { type: 'button', class: 'opt' }, mark, h('span', { class: 'sr' }, `Option ${'ABCDE'[i]}: `), h('span', {}, rich(option.t), verdict), why);
        b.addEventListener('click', () => {
          if (locked) return;
          locked = true; answered += 1;
          if (option.ok) right.add(q.id);
          buttons.forEach((other, j) => {
            const o = q.options[j];
            other.setAttribute('aria-disabled', 'true');
            if (o.ok || other === b) {
              other.classList.add(o.ok ? 'right' : 'wrong');
              other.querySelector('.mk').textContent = o.ok ? '✓' : '✕';
              other.querySelector('.told').textContent = o.ok ? ' Correct answer.' : ' Not right.';
              other.querySelector('.why').hidden = false;
            }
          });
          if (answered === questions.length) finish();
        });
        return b;
      });
      return h('fieldset', { class: 'q' }, h('legend', {}, `${n + 1}. `, rich(q.q)), buttons);
    });
    const finish = () => {
      const { xp, due } = progress.finishQuiz(id, right.size, questions.length, [...right]);
      score.replaceChildren(
        h('p', { role: 'status' }, h('b', {}, `${right.size} of ${questions.length} on the first try. `), xp ? `+${xp} XP. ` : '', `Look at these again on ${when(due)}.`),
        h('button', { type: 'button', class: 'btn quiet', onclick: () => { begin(); box.querySelector('.opt').focus(); } }, 'Try again'));
    };
    box.replaceChildren(...sets, score);
  };
  begin();
  return box;
}

export const GRADES = ['Warm-up', 'Step up', 'Stretch'];

/** A question with a numeric answer, checked within a tolerance. Hints open one at a time. */
export function exercise(ex, { id }) {
  const key = `${id}:${ex.id}`;
  const input = h('input', { class: 'field', id: `ex-${ex.id}`, inputmode: 'decimal', autocomplete: 'off', placeholder: 'Your answer' });
  const verdict = h('p', { class: 'verdict', role: 'status' });
  const hints = h('div', { class: 'hints' });
  let shown = 0;
  const say = (text, good) => { verdict.replaceChildren(...rich(text)); verdict.className = `verdict ${good ? 'good' : 'bad'}`; };
  if (progress.get().exercises[key]) say('You have solved this one before.', true);
  const form = h('form', { onsubmit: (event) => {
    event.preventDefault();
    const text = input.value.trim().replace('−', '-').replace(',', '.');
    const value = text === '' ? NaN : Number(text);
    if (!Number.isFinite(value)) { say('Enter a number, such as 3.5 or −2.', false); return; }
    if (Math.abs(value - ex.answer) <= ex.tolerance) {
      const xp = progress.solveExercise(key);
      say(`Correct.${xp ? ` +${xp} XP.` : ''}`, true);
      solution.open = true;
    } else {
      const near = ex.slips?.find((s) => Math.abs(value - s.value) <= ex.tolerance);
      say(near ? near.say : 'Not yet. Check your working, or open a hint.', false);
    }
  } }, input, h('button', { class: 'btn primary' }, 'Check'),
  h('button', { type: 'button', class: 'btn quiet', onclick: (e) => {
    hints.append(h('p', { class: 'hint' }, rich(ex.hints[shown]))); shown += 1;
    if (shown >= ex.hints.length) e.target.disabled = true;
  } }, 'Hint'));
  const solution = h('details', {}, h('summary', {}, 'Show the working'), h('div', { class: 'hint' }, ex.solution.map((line) => h('p', {}, rich(line)))));
  return h('div', { class: 'exercise' }, ex.level && h('p', { class: 'grade' }, h('i', { 'aria-hidden': 'true', class: `g-${ex.level}` }, [1, 2, 3].map(() => h('b'))), GRADES[ex.level - 1]), h('label', { for: `ex-${ex.id}` }, rich(ex.q)), form, verdict, hints, solution);
}
