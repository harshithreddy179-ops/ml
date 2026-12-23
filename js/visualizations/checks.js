// Six changes want to go live. Which tests do you need, so that only the good one gets through?
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { readTable, describe, fit, guess } from '../algorithms/bikes.js';
import { layout, checkbox, readouts } from './kit.js';

const DAY = { temp: 15, humidity: 60, wind: 12, sky: 'clear', workday: 1 };
const TESTS = [
  { id: 'holes', name: 'No empty cells', run: ({ days }) => { const n = days.filter((d) => d.temp === '' || d.rides === '').length; return n ? `${n} empty cells` : ''; } },
  { id: 'range', name: 'Only possible values', run: ({ days }) => { const t = Math.max(...days.map((d) => Number(d.temp))); return t > 50 ? `a day with ${Math.round(t)} degrees` : ''; } },
  { id: 'twice', name: 'No day appears twice', run: ({ days }) => { const n = days.length - new Set(days.map((d) => d.date)).size; return n ? `${n} days appear twice` : ''; } },
  { id: 'rain', name: 'Rain must cost rides', run: ({ predict }) => (predict({ ...DAY, sky: 'wet' }) < predict(DAY) ? '' : 'with rain it expects more rides') },
  { id: 'simple', name: 'Better than “the same as last week”', run: ({ error, simple }) => (error < simple ? '' : `error ${Math.round(error)}, copying last week gives ${Math.round(simple)}`) },
  { id: 'runs', name: 'The program starts', run: () => '' },
];
export default async function checks() {
  const all = readTable(await fetch('assets/data/bikes.csv').then((r) => r.text())).filter((d) => d.date < '2012-09'), on = new Set(['runs']);
  const make = (name, days, { rows = (d) => d.slice(-180), bend = (w) => w } = {}) => { const past = days.slice(0, -28).filter((d) => d.temp !== '' && d.rides !== ''), part = rows(past), w = bend(fit(part.map((d) => describe(d)), part.map((d) => d.rides))), exam = days.slice(-28), predict = (d) => guess(w, describe(d)); return { name, days, predict, error: exam.reduce((t, d) => t + Math.abs(predict(d) - d.rides), 0) / 28, simple: exam.reduce((t, d, i) => t + Math.abs(days[days.length - 35 + i].rides - d.rides), 0) / 28 }; };
  const CHANGES = [make('A fresh training, nothing else', all), make('A new sensor sends Fahrenheit', all.map((d, i) => (i >= 400 ? { ...d, temp: d.temp * 1.8 + 32 } : d))), make('One file was loaded twice', [...all, ...all.slice(-90)]), make('A sensor failed for 20 days', all.map((d, i) => (i > 500 && i < 521 ? { ...d, temp: '' } : d))), make('Somebody swapped a sign in the code', all, { bend: (w) => w.map((v, i) => (i === 5 ? -v : v)) }), make('Trained on the oldest days by mistake', all, { rows: (d) => d.slice(0, 180) })];
  const list = h('ol', { class: 'attacks' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ bad: ['Bad changes stopped', 'lead'], tests: ['Tests switched on'] });
  function draw() {
    const found = CHANGES.map((c) => TESTS.filter((t) => on.has(t.id)).map((t) => [t.name, t.run(c)]).filter(([, r]) => r)), bad = found.slice(1).filter((f) => f.length).length;
    swap(list, CHANGES.map((c, i) => h('li', { class: `ship ${found[i].length ? 'held' : i ? 'slips' : 'right-one'}` }, h('span', {}, c.name), h('b', {}, found[i].length ? 'stopped' : 'goes live'), found[i].length ? h('small', {}, found[i].map(([name, why]) => `${name}: ${why}`).join('. ')) : i ? h('small', {}, `Nobody noticed. Its error on the last 28 days: ${Math.round(c.error).toLocaleString('en-US')} rides`) : h('small', {}, `A good change. Its error on the last 28 days: ${Math.round(c.error)} rides`))));
    reads.set({ bad: `${bad} of 5`, tests: String(on.size) }); const one = on.size === 1 && on.has('runs');
    say.textContent = one ? 'All six programs start without an error. For ordinary software that is a good sign. A broken model starts, too.' : bad === 5 ? 'All five mistakes are stopped, and the good change goes live. Look at which test found what: tests of the data, of the behaviour, and of the quality.' : `${5 - bad} bad ${bad === 4 ? 'change still slips' : 'changes still slip'} through.`;
    if (bad === 5 && labMilestone('checks:all')) toast('A tight net', 'Five mistakes stopped, one good change let through.'); if (bad === 5 && on.size === 4 && labMilestone('checks:four')) toast('Four are enough', 'Every test that you do not need is one that you do not have to maintain.');
  }
  draw();
  return { el: layout(h('div', { class: 'stack' }, h('p', { class: 'lab-name' }, 'Six changes, trained live on your device'), list), say, reads.el, h('p', { class: 'lab-name' }, 'Your tests'), h('div', { class: 'checks tall' }, TESTS.map((t) => checkbox(t.name, on.has(t.id), (v) => { if (v) on.add(t.id); else on.delete(t.id); draw(); }).el))), destroy() {} };
}
