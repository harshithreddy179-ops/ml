// Thirty-nine trainings and their logbook. Which one may go live?
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { layout, button, segmented, readouts } from './kit.js';

const COLS = [['run', 'Run'], ['model', 'Model'], ['days', 'Days'], ['data', 'Data'], ['seed', 'Seed'], ['exam', 'Error']];
export default async function runs() {
  const file = await fetch('assets/data/runs.json').then((r) => r.json()), rows = file.rows.map(([run, model, columns, days, seed, data, exam, later]) => ({ run, model, columns, days, seed, data, exam, later }));
  let sort = 'run', only = 'all', chosen = null, live = false; const tried = [], table = h('div', { class: 'scroll-table', tabindex: 0, role: 'region', 'aria-label': 'All runs' }), card = h('div', { class: 'stack' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ exam: ['Error in the exam (July to September)', 'lead'], later: ['Error after going live (October to December)'] });
  const verdict = (r) => (r.data === file.leaky ? ['no', `Its data has the fingerprint ${r.data}. All other runs used ${file.clean}. This newer file already contained the days of the exam, so the model had seen the answers.`] : r.seed === null ? ['no', 'Nobody wrote down a seed. Train it again and you get another model with another error. You cannot repair or defend what you cannot repeat.'] : null);
  function draw() {
    const list = rows.filter((r) => only === 'all' || r.model === only).sort((a, b) => (typeof a[sort] === 'string' ? a[sort].localeCompare(b[sort]) || a.exam - b.exam : (a[sort] ?? 99) - (b[sort] ?? 99)));
    swap(table, h('table', { class: 'chance runs' }, h('thead', {}, h('tr', {}, COLS.map(([id, name]) => h('th', { scope: 'col', 'aria-sort': sort === id ? 'ascending' : 'none' }, h('button', { type: 'button', onclick: () => { sort = id; draw(); } }, name, sort === id ? ' ↑' : ''))))),
      h('tbody', {}, list.map((r) => h('tr', { class: r === chosen ? 'right' : '' }, COLS.map(([id]) => (id === 'run' ? h('th', { scope: 'row' }, h('button', { type: 'button', 'aria-pressed': String(r === chosen), 'aria-label': `Run ${r.run}`, onclick: () => { chosen = r; live = false; draw(); } }, String(r.run))) : h('td', { class: id === 'exam' ? '' : 'plain' }, id === 'seed' ? (r.seed ?? '–') : id === 'exam' ? r.exam.toLocaleString('en-US') : r[id]))))))));
    if (!chosen) { swap(card, h('p', {}, 'Choose a run in the table.')); reads.set({ exam: '–', later: '–' }); say.textContent = 'Which model do you send to the city? Sort by error, then read the other columns, too.'; return; }
    const v = verdict(chosen), fair = rows.filter((r) => !verdict(r)), best = Math.min(...fair.map((r) => r.exam));
    swap(card, h('p', { class: 'lab-name' }, `Run ${chosen.run}: ${chosen.model}, last ${chosen.days} days, ${chosen.columns}`), !live && button('Send it live', () => { live = true; if (!tried.includes(chosen.run)) tried.push(chosen.run); draw(); if (!verdict(chosen) && chosen.exam === best && labMilestone('runs:honest')) toast('The best honest run', 'Not the smallest number in the table, but one that you can trust and repeat.'); if (chosen.data === file.leaky && labMilestone('runs:leak')) toast('Too good to be true', 'It had seen the exam before.'); }, 'primary'));
    reads.set({ exam: `${chosen.exam.toLocaleString('en-US')} rides`, later: live ? `${chosen.later.toLocaleString('en-US')} rides` : 'not yet' });
    say.textContent = !live ? 'Look at its data and its seed before you decide.' : v ? v[1] : chosen.exam === best ? 'The best run whose data is clean and which can be repeated. It still gets worse in autumn, because the season changes. That is what retraining is for.' : `Honest and repeatable. But another honest run has a smaller error: ${best}.`; say.className = `status ${!live ? '' : v ? 'bad' : 'good'}`;
  }
  draw();
  return { el: layout(h('div', { class: 'stack' }, segmented({ label: 'Show', value: 'all', options: [['all', 'All 39 runs'], ['line', 'Line'], ['forest', 'Forest'], ['boosting', 'Boosting']], onchange: (v) => { only = v; draw(); } }).el, table), card, say, reads.el), destroy() {} };
}
