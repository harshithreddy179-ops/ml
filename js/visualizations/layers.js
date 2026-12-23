// The order of the lines in a Dockerfile decides how long you wait after every change.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { build, broken } from '../algorithms/plumbing.js';
import { layout, button, readouts } from './kit.js';

export default function layers() {
  const order = ['from', 'code', 'model', 'needs', 'install'], files = { code: 1, model: 1, list: 1 }, store = new Set(); let log = null, note = '';
  const list = h('ol', { class: 'layers' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ last: ['Last build', 'lead'], day: ['A day with 20 changes of the code'] });
  const full = () => [...order, 'cmd'], daily = () => { if (broken(order)) return null; const s2 = new Set(), f = { ...files }; let t = build(full(), f, s2).reduce((a, l) => { s2.add(l.mark); return a; }, 0); for (let i = 0; i < 20; i += 1) { f.code += 1; const b = build(full(), f, s2); b.forEach((l) => { t += l.spent; s2.add(l.mark); }); } return t; };
  const shift = (i, by) => { const j = i + by; if (j < 0 || j >= order.length) return; [order[i], order[j]] = [order[j], order[i]]; log = null; note = broken(order) || 'A new order. Build it once, then change the code.'; draw(); list.querySelectorAll('li')[j]?.querySelector(by < 0 ? '.up' : '.down')?.focus(); };
  function draw() {
    const now = build(full(), files, store), d = daily();
    swap(list, now.map((l, i) => { const did = log?.[i]; return h('li', { class: did ? (did.kept ? 'kept-step' : 'must') : '' }, h('code', {}, l.text), h('span', {}, did ? (did.kept ? 'from the memory' : `built, ${did.spent} s`) : `${l.seconds} s`), i < order.length ? h('span', { class: 'moves' }, h('button', { type: 'button', class: 'up', disabled: i === 0, 'aria-label': `Move up: ${l.text}`, onclick: () => shift(i, -1) }, '↑'), h('button', { type: 'button', class: 'down', disabled: i === order.length - 1, 'aria-label': `Move down: ${l.text}`, onclick: () => shift(i, 1) }, '↓')) : h('span', { class: 'moves' })); }));
    reads.set({ last: log ? `${log.reduce((t, l) => t + l.spent, 0)} s` : '–', day: d === null ? 'does not build' : `${Math.round(d / 60)} min of waiting` }); say.textContent = note;
    if (d !== null && d <= 20 && labMilestone('layers:best')) toast('The best order', 'What changes rarely comes first. What changes daily comes last.');
  }
  function make(what) {
    if (broken(order)) { note = broken(order); draw(); return; } if (what) files[what] += 1; log = build(full(), files, store); log.forEach((l) => store.add(l.mark)); const s2 = log.reduce((t, l) => t + l.spent, 0), first = log.findIndex((l) => !l.kept);
    note = first < 0 ? 'Nothing has changed. The whole image comes from the memory.' : s2 >= 90 && what === 'code' ? 'You changed one line of code, and all packages are installed again: a layer is only as fresh as everything above it.' : what ? `Everything above the change is kept. ${s2} seconds.` : 'The first build has to do everything.'; draw();
    if (what === 'code' && s2 >= 90 && labMilestone('layers:slow')) toast('Ninety seconds for one line', 'The packages have not changed. Only their place in the file is wrong.');
  }
  note = 'Build the image once. Then change one line in app.py and build again.'; draw();
  return { el: layout(h('div', { class: 'stack' }, h('p', { class: 'lab-name' }, 'Dockerfile'), list), h('div', { class: 'btn-row' }, button('Build', () => make(), 'primary')), h('div', { class: 'btn-row' }, button('Change app.py and build', () => make('code')), button('New model and build', () => make('model')), button('New package and build', () => make('list'))), say, reads.el), destroy() {} };
}
