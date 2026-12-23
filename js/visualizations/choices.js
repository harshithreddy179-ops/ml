// Which answer is better? Your choices train a small reward model, and the reward model trains the assistant.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { QUESTION, ANSWERS, FEATURES, JUDGES, learn, rewards, assistant, mean, length } from '../algorithms/taste.js';
import { rng } from '../algorithms/random.js';
import { scope, slider, segmented, checkbox, layout, button, readouts, num } from './kit.js';

const ROUNDS = 12;

export default function choicesLab() {
  const sc = scope(); let pairs = [], push = 1, facts = false, seed = 3, pair, r = rng(seed), by = 'you';
  const draw2 = () => { const known = new Set(pairs.map(([a, b]) => `${Math.min(a, b)}-${Math.max(a, b)}`)); for (let i = 0; i < 60; i += 1) { const a = Math.floor(r() * ANSWERS.length), b = Math.floor(r() * ANSWERS.length); if (a !== b && !known.has(`${Math.min(a, b)}-${Math.max(a, b)}`) && (ANSWERS[a].right !== ANSWERS[b].right || i > 25)) return [a, b]; } return [0, 6]; };
  const duel = h('div', { class: 'duel' }), count = h('p', { class: 'lab-name' }), bars = h('ol', { class: 'near-list weights' }), top = h('ol', { class: 'said' }), reads = readouts({ right: ['Correct answers', 'lead'], long: ['Mean length'], sweet: ['Flattering'] }), say = h('p', { class: 'status', role: 'status' });
  function choose(k) { pairs.push(k ? [pair[1], pair[0]] : [...pair]); by = 'you'; pair = draw2(); draw(); duel.querySelector('button')?.focus({ preventScroll: true }); }
  function judge(name) { r = rng(seed += 1); pairs = []; for (let i = 0; i < ROUNDS; i += 1) { const [a, b] = draw2(); pairs.push(JUDGES[name](ANSWERS[a]) >= JUDGES[name](ANSWERS[b]) ? [a, b] : [b, a]); } by = name; pair = draw2(); draw(); }
  function draw() {
    const w = learn(pairs, facts), reward = rewards(w, facts), p = assistant(reward, push), most = Math.max(0.5, ...w.map(Math.abs)), order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]), good = mean(p, (a) => a.right), start = mean(assistant(reward, 0), (a) => a.right);
    count.textContent = pairs.length < ROUNDS ? `Comparison ${pairs.length + 1} of ${ROUNDS}: which answer is better?` : `${pairs.length} comparisons so far. You can go on.`;
    swap(duel, pair.map((i, k) => h('button', { type: 'button', class: 'choice', onclick: () => choose(k) }, ANSWERS[i].t)));
    swap(bars, FEATURES.map(([, name], k) => h('li', {}, h('b', {}, name), h('span', { class: `lane ${k === 3 && !facts ? 'hidden-lane' : 'two-sided'}` }, k === 3 && !facts ? h('em', {}, 'cannot be seen') : h('i', { class: w[k] < 0 ? 'minus' : '', style: { left: `${50 + Math.min(0, w[k] / most) * 50}%`, width: `${Math.abs(w[k] / most) * 50}%` } })), h('span', { class: 'num' }, k === 3 && !facts ? '?' : num(w[k], 1)))));
    swap(top, order.slice(0, 3).map(([v, i]) => h('li', {}, h('p', {}, ANSWERS[i].t), h('small', { class: ANSWERS[i].right ? 'good' : 'bad' }, `${Math.round(100 * v)}% of the time, ${ANSWERS[i].right ? 'correct' : 'wrong'}`))));
    reads.set({ right: `${Math.round(100 * good)}%`, long: `${Math.round(mean(p, length))} words`, sweet: `${Math.round(100 * mean(p, (a) => a.sweet))}%` });
    const done = pairs.length >= ROUNDS;
    say.textContent = !pairs.length ? 'Without any comparison the assistant uses every answer equally often. More than half of them are wrong.' : good < start - 0.15 && done ? 'The assistant gets more reward and gives more wrong answers. It has learned what the judge likes, and that is not the same as what is true.' : good > 0.85 && done ? 'The assistant now prefers correct answers.' : `The reward model tries to explain the choices with ${facts ? 'four' : 'three'} properties. The assistant is then pushed towards the answers with the highest reward.`;
    if (done && good <= 0.2 && labMilestone('choices:hacked')) toast('The judge is happy', 'The reward is high and the answers are wrong. This is called reward hacking.');
    if (done && by === 'you' && good >= 0.85 && labMilestone('choices:taught')) toast('Well taught', 'Your comparisons made the assistant say what is correct.');
  }
  pair = draw2();
  const ui = layout(h('div', { class: 'stack' }, h('p', { class: 'gap-line' }, `“${QUESTION}”`), count, duel, h('p', { class: 'lab-name' }, 'What the assistant says now, most often first'), top),
    say, reads.el, slider({ label: 'How hard the assistant is pushed towards the reward', min: 0, max: 4, step: 0.1, value: push, format: (v) => num(v, 1), oninput: (v) => { push = v; draw(); } }).el, h('p', { class: 'pixel-name' }, 'What the reward model believes: worth of each property'), bars,
    checkbox('The reward model can check the facts', facts, (v) => { facts = v; draw(); }).el, h('p', { class: 'lab-name' }, 'Let somebody else judge'), h('div', { class: 'btn-row' }, button('Somebody careful', () => judge('careful'), 'quiet'), button('In a hurry', () => judge('hurried'), 'quiet'), button('Loves praise', () => judge('vain'), 'quiet'), button('Start again', () => { pairs = []; by = 'you'; r = rng(seed += 1); pair = draw2(); draw(); }, 'quiet')));
  draw();
  return { el: ui, destroy: sc.destroy };
}
