// A language model fills in a form: once as it likes, once with every token forbidden that breaks the form.
import { h, swap, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { allowed, read } from '../algorithms/forms.js';
import { scope, segmented, layout, button, num } from './kit.js';

const show = (t) => t.replace(/ /g, '·').replace(/\n/g, '↵'), percent = (v) => (v < 0.001 ? '<0.1%' : v < 0.1 ? `${num(100 * v, 1)}%` : `${Math.round(100 * v)}%`), NAMES = ['day', 'people', 'inside'];

export default async function force() {
  const file = await fetch('assets/data/form.json').then((r) => r.json()), sc = scope(), messages = [...new Set(file.cases.map((c) => c.message))]; let who = 0, shots = 0, at = 0, tick = 0;
  const pick = () => [false, true].map((strict) => file.cases.find((c) => c.message === messages[who] && c.shots === shots && c.strict === strict)), out = h('div', { class: 'pair' }), next = h('div', { class: 'stack' }), say = h('p', { class: 'status', role: 'status' }), prompt = h('pre', { class: 'code-box' }), slip = h('p', { class: 'mail' }), checks = h('div', { class: 'matrix-wrap' });
  const text = (c, n) => c.steps.slice(0, n).map((s) => s.word).join(''), end = () => Math.max(...pick().map((c) => c.steps.length));
  function draw() {
    const [free, strict] = pick(), done = at >= end(); slip.textContent = messages[who];
    prompt.textContent = `Turn each message into JSON with the fields day, people and inside.\n\n${file.examples.slice(0, shots).map(([m, j]) => `Message: ${m}\nJSON: ${j}\n\n`).join('')}Message: ${messages[who]}\nJSON:`;
    swap(out, [[free, 'As it likes'], [strict, 'Only what fits the form']].map(([c, name]) => { const n = Math.min(at, c.steps.length), over = n === c.steps.length; return h('section', { class: 'written' }, h('h3', {}, name), h('p', { class: 'json' }, c.steps.slice(0, n).map((s, i) => h('span', { class: i === n - 1 && !over ? 'now' : '' }, s.word)), over ? null : h('span', { class: 'caret', 'aria-hidden': 'true' }, '▍')), over ? h('p', { class: c.right ? 'verdict good' : 'verdict bad' }, c.valid ? (c.right ? 'Valid form, right content' : 'Valid form, wrong content') : 'Not a valid form') : null); }));
    const step = strict.steps[at], sofar = text(strict, at);
    swap(next, step ? [h('p', { class: 'pixel-name' }, 'What the model wants to write next, with the form as a filter'), h('ol', { class: 'near-list wants' }, step.free.map(([t, p]) => { const ok = allowed(sofar, t); return h('li', { class: ok ? '' : 'barred' }, h('b', {}, show(t)), h('span', { class: 'lane' }, h('i', { style: { width: `${100 * p}%` } })), h('span', { class: 'num' }, percent(p)), h('span', { class: 'flag' }, ok ? 'fits' : 'breaks the form')); })), h('p', { class: 'fine' }, `${step.open.toLocaleString('en-US')} of 50,257 tokens would keep the form valid. Together the model gives them ${percent(step.mass)}. It takes the best of them: “${show(step.word)}”.`)] : [h('p', { class: 'pixel-name' }, 'What did it understand?'), table(free, strict)]);
    if (done) say.textContent = strict.right ? (free.right ? 'With an example in the prompt, both writers get it right. The form only helps those who already understand.' : 'The filter saved this answer: valid and right.') : `The form is perfect, and the content is wrong. A filter can only forbid. It cannot understand the message.`;
    else say.textContent = at === 0 ? 'Both writers are the same model with the same prompt. Only the filter differs.' : `Token ${at} of ${strict.steps.length}.`;
    if (done && strict.valid && !strict.right && labMilestone('force:valid')) toast('Valid is not right', 'Every bracket is in place, and somebody still reserves the wrong table.');
    if (step && !allowed(sofar, step.free[0][0]) && step.mass < 0.05 && labMilestone('force:blocked')) toast('Against its will', `All tokens that fit have ${percent(step.mass)} together. The filter takes the best of them anyway.`);
    go.textContent = done ? 'Write again' : loop.running ? 'Stop' : at ? 'Go on' : 'Let both write';
  }
  function table(...cases) { const truth = cases[0].truth, cell = (c, i) => { const got = read(text(c, c.steps.length)); return got ? h('td', { class: got[i] === truth[i] ? 'fit' : 'unfit' }, String(got[i])) : h('td', { class: 'unfit' }, '–'); }; return h('table', { class: 'chance' }, h('thead', {}, h('tr', {}, ['Field', 'The message says', 'As it likes', 'Only what fits'].map((t) => h('th', { scope: 'col' }, t)))), h('tbody', {}, NAMES.map((n, i) => h('tr', {}, h('th', { scope: 'row' }, n), h('td', {}, String(truth[i])), cases.map((c) => cell(c, i)))))); }
  const loop = sc.loop(out, () => { tick += 1; if (tick % 14) return true; at += 1; if (at >= end()) { at = end(); loop.stop(); draw(); return false; } draw(); return true; });
  const go = button('Let both write', () => { if (loop.running) loop.stop(); else { if (at >= end()) at = 0; if (reducedMotion()) at = end(); else loop.start(); } draw(); }, 'primary');
  const start = () => { loop.stop(); at = 0; draw(); };
  const share = (v) => h('td', { style: { '--share': `${Math.round((58 * v) / file.many)}%` } }, `${Math.round((100 * v) / file.many)}%`);
  swap(checks, h('table', { class: 'chance' }, h('caption', {}, `${file.many} more messages, counted`), h('thead', {}, h('tr', {}, ['Examples, filter', 'Valid', 'Right'].map((t) => h('th', { scope: 'col' }, t)))), h('tbody', {}, file.rates.map((r) => h('tr', {}, h('th', { scope: 'row' }, `${r.shots}, ${r.strict ? 'with' : 'without'}`), share(r.valid), share(r.right))))));
  const el = layout(h('div', { class: 'stack' }, h('label', { class: 'word-field' }, h('span', {}, 'Message from a guest'), h('select', { class: 'field', onchange: (e) => { who = Number(e.target.value); start(); } }, messages.map((m, i) => h('option', { value: String(i) }, m)))), segmented({ label: 'Examples in the prompt', show: true, value: '0', options: [['0', 'None'], ['1', 'One'], ['2', 'Two']], onchange: (v) => { shots = Number(v); start(); } }).el,
    h('div', { class: 'btn-row' }, go, button('Next token', () => { loop.stop(); at = at >= end() ? 0 : at + 1; draw(); }), button('To the end', () => { loop.stop(); at = end(); draw(); }, 'quiet')), out, next), say, checks, h('p', { class: 'pixel-name' }, 'The whole prompt'), prompt, h('p', { class: 'fine' }, 'GPT-2 with 774 million numbers has never been trained to follow instructions. Modern assistants understand the message far better. The filter works for them in exactly the same way.'));
  draw(); return { el, destroy: sc.destroy };
}
