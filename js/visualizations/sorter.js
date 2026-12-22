// Real situations. Which kind of learning fits, if any?
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';

const KINDS = { regression: 'Regression', classification: 'Classification', unsupervised: 'Unsupervised', reinforcement: 'Reinforcement', rule: 'No learning needed' };
const CASES = [
  ['A bank has 50,000 past loans, each marked repaid or not. It wants to judge new applications.', 'classification', 'Past cases come with an answer, and the answer is one of two categories.'],
  ['A bus company wants to know how many minutes late the 08:15 will be tomorrow, using two years of records.', 'regression', 'The answer is a number, and past days come with it.'],
  ['A shop has purchase histories but no labels, and wants to know what kinds of customer it has.', 'unsupervised', 'Nobody has named the groups. The aim is to discover them.'],
  ['A program must learn to balance a two-legged robot by trying movements and falling over.', 'reinforcement', 'It acts, and feedback comes from what happens afterwards.'],
  ['A form must reject dates such as 31 February.', 'rule', 'The calendar has exact rules. A learned model would only add mistakes.'],
  ['A hospital wants to tell from a photo whether a skin mark needs a specialist, using photos that doctors have already judged.', 'classification', 'Labelled photos, two possible answers. The labels are only as good as the doctors who gave them.'],
  ['A farmer wants to estimate the harvest in tonnes from rainfall and temperature in past years.', 'regression', 'Tonnes is a quantity, and past harvests are known.'],
  ['A card company wants to notice payments unlike anything a customer has done before, with no examples of fraud.', 'unsupervised', 'There are no labels, so it can only learn what normal looks like. With labelled fraud it would be classification.'],
  ['A website must add 18% tax to every order.', 'rule', 'It is one multiplication.'],
  ['A thermostat should learn, by adjusting the heating and watching the bill and the comfort, how to run a building cheaply.', 'reinforcement', 'Each action changes what happens next, and the reward arrives later.'],
];
export default function sorter() {
  let at = 0, right = 0, answered = false;
  const stage = h('div', { class: 'sorter' });
  function draw(focus) {
    if (at >= CASES.length) {
      swap(stage, h('p', { class: 'problem-ask' }, `${right} of ${CASES.length} on the first try.`), h('p', {}, 'The first question is always whether past examples come with answers. The second is whether the answer is a number or a category.'), h('button', { type: 'button', class: 'btn', onclick: () => { at = right = 0; draw(true); } }, 'Go through them again'));
      if (right >= 8 && labMilestone('sorter:sorted')) toast('A good eye', 'Eight or more situations recognised.');
      return;
    }
    answered = false;
    const [text, kind, why] = CASES[at], note = h('p', { class: 'status', role: 'status' }), next = h('button', { type: 'button', class: 'btn primary', hidden: true, onclick: () => { at += 1; draw(true); } }, at === CASES.length - 1 ? 'See the result' : 'Next situation');
    const ask = h('p', { class: 'problem-ask', tabindex: -1 }, text);
    swap(stage, h('p', { class: 'fine num' }, `${at + 1} of ${CASES.length}`), ask, h('div', { class: 'chips big' }, Object.entries(KINDS).map(([k, t]) => h('button', { type: 'button', onclick: (e) => {
      if (answered) return;
      answered = true; if (k === kind) right += 1;
      e.currentTarget.classList.add(k === kind ? 'right' : 'wrong');
      stage.querySelectorAll('.chips button').forEach((b, i) => { if (Object.keys(KINDS)[i] === kind) b.classList.add('right'); b.setAttribute('aria-disabled', 'true'); });
      note.textContent = `${k === kind ? 'Yes.' : `Better: ${KINDS[kind].toLowerCase()}.`} ${why}`; next.hidden = false; next.focus();
    } }, t))), note, next);
    if (focus) ask.focus({ preventScroll: true });
  }
  draw();
  return { el: stage, destroy() {} };
}
