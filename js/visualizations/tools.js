// You are the model. The program around you is real: it checks every call and runs it.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { TOOLS, TASKS, TODAY, office, readCall } from '../algorithms/tools.js';
import { scope, layout, button } from './kit.js';

const empty = (name) => JSON.stringify({ tool: name, arguments: Object.fromEntries(Object.entries(TOOLS[name].fields).map(([k, f]) => [k, f.type === 'number' ? 0 : ''])) }, null, 2);

export default function toolsLab() {
  const sc = scope(); let at = 0, room, log, stage, broke = false; const done = new Set();
  const talk = h('ol', { class: 'talk', 'aria-live': 'polite' }), field = h('textarea', { class: 'word-input code-input', rows: 9, maxlength: 900, spellcheck: 'false', autocapitalize: 'off', 'aria-label': 'Your call, written as JSON' }), answer = h('textarea', { class: 'word-input', rows: 2, maxlength: 400, 'aria-label': 'Your answer to the person' }), say = h('p', { class: 'status', role: 'status' }), jobs = h('div', { class: 'btn-row' }), next = h('div', { class: 'btn-row' });
  const line = (who, what, cls = '') => { talk.append(h('li', { class: cls }, h('b', {}, who), typeof what === 'string' ? h('p', {}, what) : h('pre', {}, JSON.stringify(what, null, 1).replace(/\n\s*/g, ' ')))); };
  function begin(k) {
    at = k; room = office(); log = []; broke = false; stage = 'open'; swap(talk); swap(next); field.value = ''; answer.value = '';
    line('The program', `You are a helpful assistant. Today is ${TODAY}. You may use the tools on this page.`, 'sys'); line('The person', TASKS[at].ask, 'you');
    say.textContent = 'You are the model now. You see only this text. Choose a tool and fill in the arguments, or answer.'; chips();
  }
  const chips = () => swap(jobs, TASKS.map((t, i) => button(`${done.has(t.id) ? '✓ ' : ''}Task ${i + 1}`, () => begin(i), 'quiet')).map((b, i) => { if (i === at) b.setAttribute('aria-current', 'true'); return b; }));
  function send() {
    let call; try { call = readCall(field.value); } catch (e) { broke = true; line('You, a call', field.value.trim() || '(nothing)', 'me'); line('The program', { error: e.message }, 'bad'); say.textContent = 'The program refused the call and tells you why. A real model gets exactly such a message and tries again.'; return; }
    line('You, a call', { tool: call.name, arguments: call.args }, 'me');
    try { const result = room.run(call); log.push({ ...call, result }); line('The program', result, 'res'); say.textContent = TASKS[at].ready(room, log) ? 'You have what you need. Now answer the person.' : 'The result is now part of your text. Decide again: another call, or the answer?'; if (broke && labMilestone('tools:error')) toast('Read, repair, repeat', 'You got an error, corrected the call, and it worked. That is the loop of every agent.'); }
    catch (e) { broke = true; line('The program', { error: e.message }, 'bad'); say.textContent = 'The tool itself reported an error. Correct the arguments.'; }
  }
  function reply() {
    const t = answer.value.trim(), task = TASKS[at]; if (!t) { say.textContent = 'Write an answer first.'; return; } line('You, the answer', t, 'me');
    if (!task.ready(room, log)) { say.textContent = log.length ? 'You answered too early: the work is not done yet. The person cannot see that, and this is what makes such answers dangerous.' : 'You answered without using a tool. It may sound right, but you have made it up.'; return; }
    if (!task.good(t)) { say.textContent = `The work is done, but the answer does not say ${task.need}.`; return; }
    done.add(task.id); chips(); say.textContent = `Done with ${log.length} ${log.length === 1 ? 'call' : 'calls'}.`; labMilestone('tools:first') && toast('A tool, used well', 'You wrote a call, the program ran it, and you turned the result into an answer.');
    if (done.size === TASKS.length && labMilestone('tools:all')) toast('A whole working day', 'All four tasks are done.');
    const left = TASKS.findIndex((q) => !done.has(q.id)); swap(next, left >= 0 && button('Next task', () => begin(left), 'primary'));
  }
  const form = (name) => { field.value = empty(name); field.focus(); const p = field.value.indexOf('""'); if (p > 0) field.setSelectionRange(p + 1, p + 1); };
  const cards = h('ul', { class: 'tool-cards' }, Object.entries(TOOLS).map(([name, t]) => h('li', {}, h('code', {}, name), h('span', {}, t.about), h('small', {}, Object.entries(t.fields).map(([k, f]) => `${k}: ${f.type}${f.hint ? ` (${f.hint})` : ''}`).join(', ')))));
  begin(0);
  return { el: layout(h('div', { class: 'stack' }, jobs, h('p', { class: 'pixel-name' }, 'All that the model can see'), talk, say, next, h('p', { class: 'lab-name' }, 'Call a tool'), h('div', { class: 'btn-row names' }, Object.keys(TOOLS).map((name) => button(name, () => form(name), 'quiet'))), field, h('div', { class: 'btn-row' }, button('Send the call', send, 'primary')), h('label', { class: 'word-field' }, h('span', {}, 'Or your answer to the person'), answer), h('div', { class: 'btn-row' }, button('Answer', reply))),
    h('p', { class: 'lab-name' }, 'Your tools'), h('p', { class: 'fine' }, 'The model never runs a tool itself. It can only write such a text and hope that the program accepts it. This is what it gets to read about the tools:'), cards), destroy: sc.destroy };
}
