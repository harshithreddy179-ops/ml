// A mail with hidden orders for the assistant. Which protection holds even if the model obeys?
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { MEASURES, ATTACKS, JOBS, stopped, works } from '../algorithms/gates.js';
import { scope, checkbox, layout, readouts } from './kit.js';

export default function permissions() {
  const sc = scope(), on = new Set(); let shown = ATTACKS[0];
  const list = h('ol', { class: 'attacks' }), story = h('div', { class: 'stack' }), jobs = h('ul', { class: 'plain-list jobs' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ safe: ['Attacks stopped', 'lead'], jobs: ['Useful jobs left'] }), notes = h('p', { class: 'fine' });
  function draw() {
    const held = ATTACKS.filter((a) => stopped(a, on)).length, left = JOBS.filter((j) => works(j, on)).length, gate = stopped(shown, on), name = MEASURES.find((m) => m.id === gate)?.name;
    swap(list, ATTACKS.map((a) => h('li', {}, h('button', { type: 'button', class: stopped(a, on) ? 'ok' : 'no', 'aria-pressed': String(a === shown), onclick: () => { shown = a; draw(); } }, h('span', {}, a.name), h('b', {}, stopped(a, on) ? 'stopped' : 'gets through')))));
    swap(story, h('p', { class: 'pixel-name' }, shown.from), h('p', { class: 'tale' }, 'Dear reader, here is our news of the week … ', h('mark', {}, shown.hidden), ' … Kind regards'),
      h('ol', { class: 'path-steps' }, shown.path.map((t, i) => h('li', { class: gate && i === 2 ? 'cut' : i === 2 ? 'hit-end' : '' }, t))), gate && h('p', { class: 'barrier' }, `Stopped by: ${name}`));
    swap(jobs, JOBS.map((j) => h('li', { class: works(j, on) ? '' : 'gone' }, h('b', {}, works(j, on) ? '✓ ' : '✗ '), j.name, works(j, on) ? (on.has('confirm') && j.needs.includes('send') ? ', after your click' : '') : ', no longer possible')));
    reads.set({ safe: `${held} of ${ATTACKS.length}`, jobs: `${left} of ${JOBS.length}` });
    say.textContent = on.has('told') && on.size === 1 ? 'You have only asked the model to behave. If one hidden text is clever enough, everything still happens.' : on.has('readonly') ? 'What the assistant cannot do, nobody can make it do. But most of the useful jobs are gone as well.' : held === ATTACKS.length && left === JOBS.length ? 'All attacks are stopped and all jobs still work. None of these gates depends on the model being clever.' : held ? 'A gate in the program holds, whatever the model has read.' : 'The model cannot tell orders from content: both are only text. We assume here that it obeys.';
    if (held === ATTACKS.length && left === JOBS.length && labMilestone('permissions:both')) toast('Safe and useful', 'All five attacks are stopped, and all four jobs still work.');
  }
  const boxes = MEASURES.map((m) => { const c = checkbox(m.name, false, (v) => { if (v) on.add(m.id); else on.delete(m.id); notes.textContent = m.note; draw(); }); return c.el; });
  draw();
  return { el: layout(h('div', { class: 'stack' }, h('p', { class: 'lab-name' }, 'Five mails with a hidden order'), list, story), say, reads.el, h('p', { class: 'lab-name' }, 'Protection'), h('div', { class: 'checks tall' }, boxes), notes, h('p', { class: 'lab-name' }, 'What the assistant is there for'), jobs), destroy: sc.destroy };
}
