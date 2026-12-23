// Change one thing, and see which steps have to run again.
import { h, swap, toast, plural } from '../dom.js';
import { labMilestone } from '../progress.js';
import { STEPS, plan } from '../algorithms/plumbing.js';
import { layout, button, readouts } from './kit.js';

const CHANGES = [['data', 'New days arrive in the data'], ['rules', 'A stricter rule for the check'], ['features', 'A new feature'], ['settings', 'Deeper trees'], ['exam', 'A harder exam'], ['wording', 'A nicer title for the report']];
export default function pipeline() {
  const files = Object.fromEntries(CHANGES.map(([id]) => [id, 1])), store = new Set(), changed = new Set(); let spent = 0, naive = 0, rounds = 0, last = null;
  const list = h('ol', { class: 'line-up' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ now: ['This run', 'lead'], spent: ['All runs with a memory'], naive: ['All runs without one'] }), picks = h('div', { class: 'changes' });
  const time = (m) => (m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`);
  function draw() {
    const now = plan(files, store), cost = now.filter((x) => !x.kept).reduce((t, x) => t + x.minutes, 0);
    swap(list, now.map((x) => h('li', { class: x.kept ? 'kept-step' : 'must' }, h('b', {}, x.name), h('span', {}, x.kept ? 'nothing to do' : `${store.size ? 'must run again' : 'must run'}, ${plural(x.minutes, 'minute')}`), h('code', {}, x.mark), h('small', {}, `needs: ${[...x.needs.map((n) => STEPS.find((q) => q.id === n).name.toLowerCase()), ...x.uses].join(', ')}`))));
    swap(picks, CHANGES.map(([id, name]) => button(`${name}${files[id] > 1 ? ` (version ${files[id]})` : ''}`, () => { files[id] += 1; changed.add(id); draw(); }, 'quiet'))); reads.set({ now: time(cost), spent: time(spent), naive: time(naive) });
    say.textContent = !store.size ? 'Nothing has run yet. Every step gets a fingerprint of all that goes into it.' : cost === 0 ? last ?? 'Nothing has changed, so nothing has to run. Change something.' : `${plural(now.filter((x) => !x.kept).length, 'step')} must run. Everything above the change keeps its fingerprint.`; last = null;
  }
  function run() {
    const now = plan(files, store), todo = now.filter((x) => !x.kept), cost = todo.reduce((t, x) => t + x.minutes, 0); if (!todo.length) { say.textContent = 'All six fingerprints are known. The answer is there at once.'; if (rounds && labMilestone('pipeline:nothing')) toast('Nothing to do', 'The fastest step is the one that does not have to run.'); return; }
    now.forEach((x) => store.add(x.mark)); spent += cost; naive += STEPS.reduce((t, x) => t + x.minutes, 0); rounds += 1; last = `Done. ${plural(todo.length, 'step')} ran, ${6 - todo.length} did not have to.`; changed.clear(); draw();
    if (naive >= 4 * spent && labMilestone('pipeline:quarter')) toast('A quarter of the time', 'Many small changes, and hardly any waiting.');
  }
  draw();
  return { el: layout(h('div', { class: 'stack' }, list), h('div', { class: 'btn-row' }, button('Run the pipeline', run, 'primary'), button('Start again', () => { CHANGES.forEach(([id]) => { files[id] = 1; }); store.clear(); spent = 0; naive = 0; rounds = 0; draw(); })), say, reads.el, h('p', { class: 'lab-name' }, 'Change something'), picks), destroy() {} };
}
