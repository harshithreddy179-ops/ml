// Take a working model apart, one part at a time. All 32 combinations are calculated live.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { readTable, describe, live } from '../algorithms/bikes.js';
import { layout, button, readouts } from './kit.js';

const NAMES = [['warmth', 'Temperature'], ['curve', 'Curve of the temperature'], ['rain', 'Rain and humidity'], ['workday', 'Working day'], ['recent', 'Only the last 60 days']];
export default async function ablate() {
  const days = readTable(await fetch('assets/data/bikes.csv').then((r) => r.text())), y = days.map((d) => d.rides), memory = new Map(), on = new Set(NAMES.map(([id]) => id)), seen = new Set();
  const error = (set) => { const key = NAMES.map(([id]) => Number(set.has(id))).join(''); if (!memory.has(key)) memory.set(key, live(days.map((d) => describe(d, [...set])), y, { start: 365, every: 7, window: set.has('recent') ? 60 : 9999 }).error); return memory.get(key); };
  const parts = h('div', { class: 'tower' }), table = h('ol', { class: 'near-list worth' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ now: ['Mean error in 2012', 'lead'], full: ['With all parts'], none: ['With none'] }), full = error(on), none = error(new Set());
  function draw() {
    const now = error(on), off = NAMES.filter(([id]) => !on.has(id)); seen.add([...on].sort().join());
    swap(parts, NAMES.map(([id, name]) => h('button', { type: 'button', class: 'part', 'aria-pressed': String(on.has(id)), onclick: () => { if (on.has(id)) on.delete(id); else on.add(id); draw(); } }, h('b', {}, name), h('small', {}, on.has(id) ? 'on' : 'removed'))));
    swap(table, NAMES.map(([id, name]) => { const other = new Set(on); if (on.has(id)) other.delete(id); else other.add(id); const gain = on.has(id) ? error(other) - now : now - error(other); return h('li', {}, h('b', {}, name), h('span', { class: 'lane' }, h('i', { class: gain < 0 ? 'minus' : '', style: { width: `${Math.min(100, Math.abs(gain) / 10)}%` } })), h('span', { class: 'num' }, `${gain < 0 ? '−' : '+'}${Math.round(Math.abs(gain))}`)); }));
    reads.set({ now: `${Math.round(now).toLocaleString('en-US')} rides`, full: String(Math.round(full)), none: Math.round(none).toLocaleString('en-US') }); const noTemp = !on.has('warmth') && !on.has('curve'), one = off.length === 1 ? off[0] : null;
    say.textContent = !off.length ? 'All five parts work together. Remove one, and look at what it costs.' : on.size === 0 ? 'Without any part, the model always says the mean of the past.' : noTemp ? 'Now the temperature is really gone. Each of its two parts could stand in for the other, so removing only one looked harmless.' : one && (one[0] === 'warmth' || one[0] === 'curve') ? 'It costs little. Does this prove that the temperature does not matter? Remove its other part as well.' : one ? `Without “${one[1].toLowerCase()}”, the model misses ${Math.round(now - full)} rides a day more.` : `${off.length} parts are missing.`;
    if (noTemp && labMilestone('ablate:hidden')) toast('Two parts, one job', 'Only together do they show how much the temperature matters.'); if (seen.size >= 12 && labMilestone('ablate:dozen')) toast('A dozen experiments', 'Twelve combinations measured.');
  }
  draw();
  return { el: layout(h('div', { class: 'stack' }, h('p', { class: 'lab-name' }, 'The parts of the bike model'), parts, h('p', { class: 'pixel-name' }, 'What each part is worth in the present combination, in rides a day'), table), say, reads.el, h('div', { class: 'btn-row' }, button('All on', () => { NAMES.forEach(([id]) => on.add(id)); draw(); }), button('All off', () => { on.clear(); draw(); }, 'quiet'))), destroy() {} };
}
