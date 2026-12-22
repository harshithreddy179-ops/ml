// A series becomes an ordinary table: every day is a row, and its columns are read from the days before it.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { leastSquares, linearly } from '../algorithms/columns.js';
import { mean } from '../algorithms/series.js';
import { scope, slider, checkbox, readouts, board, layout, linear, axes, ticks, num } from './kit.js';

const DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
let loading;
const load = () => (loading ??= fetch(new URL('../../assets/data/sales.csv', import.meta.url)).then((r) => { if (!r.ok) throw new Error('sales.csv'); return r.text(); }).then((text) => text.trim().split(/\r?\n/).slice(1).map((l) => { const [day, advert, sales] = l.split(','); return { day, advert: Number(advert), sales: Number(sales), week: (new Date(`${day}T12:00:00Z`).getUTCDay() + 6) % 7 }; })).catch((e) => { loading = null; throw e; }));
/** Columns that are known on the morning of day t. `cells` names the days that are read. */
export const COLUMNS = [
  ['Yesterday', (d, t) => [d[t - 1].sales], (t) => [t - 1]],
  ['Same day last week', (d, t) => [d[t - 7].sales], (t) => [t - 7]],
  ['Average of the last 28 days', (d, t) => [mean(d.slice(t - 28, t).map((q) => q.sales))], (t) => Array.from({ length: 28 }, (_, k) => t - 28 + k)],
  ['Weekday', (d, t) => DAYS.slice(1).map((_, k) => (d[t].week === k + 1 ? 1 : 0)), () => []],
  ['Advert planned today', (d, t) => [d[t].advert], () => []],
];
const FROM = 60, TEST = 120;
/** Trains on the older days and returns the average miss on the last `TEST` days. */
export function judge(d, chosen) {
  const row = (t) => chosen.flatMap((j) => COLUMNS[j][1](d, t)), cut = d.length - TEST, days = (a, b) => Array.from({ length: b - a }, (_, i) => a + i), train = days(FROM, cut), test = days(cut, d.length);
  const scale = 100, X = train.map((t) => row(t).map((v) => v / scale)), w = leastSquares(X, train.map((t) => d[t].sales), 0.01), guess = linearly(w, test.map((t) => row(t).map((v) => v / scale)));
  return { error: mean(guess.map((g, i) => Math.abs(g - d[test[i]].sales))), at: (t) => linearly(w, [row(t).map((v) => v / scale)])[0] };
}
export default async function lags() {
  const sc = scope(), d = await load(), first = d.length - TEST; let t = first + 30, on = new Set([0]), model;
  const naive = mean(d.slice(first).map((q, i) => Math.abs(q.sales - d[first + i - 7].sales)));
  const graph = board(sc, { label: 'Daily sales, with the day to predict and the days that are read', height: 270, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 44, r: 12, t: 28, b: 42 }, from = t - 32, list = d.slice(from, t + 6), sx = linear(from - 0.5, t + 5.5, pad.l, w - pad.r), top = Math.max(...list.map((q) => q.sales)) * 1.08, sy = linear(0, top, hgt - pad.b, pad.t), wide = sx(1) - sx(0), read = new Set([...on].flatMap((j) => COLUMNS[j][2](t))), solid = new Set([...on].filter((j) => j !== 2).flatMap((j) => COLUMNS[j][2](t)));
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [], yTicks: ticks(0, top, 4), xLabel: 'Day', yLabel: 'Items sold (simulated)' }), list.map((q, i) => { const k = from + i, kind = k === t ? 'g5' : k > t ? 'later' : solid.has(k) ? 'g0' : read.has(k) ? 'g0 soft' : 'rest'; return s('rect', { class: `day ${kind}`, x: sx(k) - wide / 2 + 1, width: Math.max(2, wide - 2), y: sy(q.sales), height: sy(0) - sy(q.sales) }); }),
      list.map((q, i) => (q.week === 0 ? s('text', { class: 'map-name', x: sx(from + i), y: hgt - pad.b + 17, 'text-anchor': 'middle' }, 'Mon') : null)), s('path', { class: 'tick-mark', d: `M${sx(t) - wide / 2 - 1} ${sy(model.at(t))}h${wide + 2}` }), s('text', { class: 'tree-word', x: sx(t), y: pad.t - 8, 'text-anchor': 'middle' }, 'predict this day')]);
  } });
  const reads = readouts({ miss: [`Average miss, last ${TEST} days`, 'lead'], base: ['Repeating last week'], gain: ['Better by'] }), say = h('p', { class: 'status', role: 'status' }), table = h('div', { class: 'stars-scroll', tabindex: 0, role: 'region', 'aria-label': 'The table that the model learns from' });
  const head = (j) => COLUMNS[j][0], cell = (j, k) => (j === 3 ? DAYS[d[k].week] : j === 4 ? (d[k].advert ? 'yes' : 'no') : String(Math.round(COLUMNS[j][1](d, k)[0])));
  function draw() {
    graph.redraw(); const chosen = [...on].sort();
    swap(table, h('table', { class: 'star-table' }, h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Day'), chosen.map((j) => h('th', { scope: 'col' }, head(j))), h('th', { scope: 'col' }, 'Sold that day'))), h('tbody', {}, [t - 2, t - 1, t].map((k) => h('tr', { class: k === t ? 'today' : null }, h('th', { scope: 'row' }, d[k].day), chosen.map((j) => h('td', { class: 'known' }, cell(j, k))), h('td', { class: 'hidden-star' }, k === t ? '?' : String(d[k].sales)))))));
  }
  function learn(byHand) {
    model = judge(d, [...on].sort()); draw(); const gain = 1 - model.error / naive;
    reads.set({ miss: num(model.error, 1), base: num(naive, 1), gain: `${Math.round(100 * gain)}%` });
    say.textContent = gain < 0 ? 'Worse than simply repeating last week, which needs no model at all.' : !on.has(3) && !on.has(1) ? 'It cannot know that weekends are different. Give it a column about the week.' : !on.has(4) ? 'Good. What about days with an advert? They are planned, so the column is known in advance.' : gain > 0.2 ? 'A plain linear regression, and a good forecaster. The columns did the work.' : 'Better than the simple rule. Try another column.';
    if (byHand && gain > 0.2 && labMilestone('lags:table')) toast('A series is a table', 'The right columns turned an ordinary regression into a forecaster.');
  }
  const boxes = COLUMNS.map(([name], j) => checkbox(name, on.has(j), (v) => { if (v) on.add(j); else on.delete(j); if (!on.size) { on.add(0); boxes[0].input.checked = true; } learn(true); }));
  const day = slider({ label: 'Day to predict', min: first, max: d.length - 7, step: 1, value: t, format: (v) => d[Math.round(v)].day, oninput: (v) => { t = Math.round(v); draw(); } });
  learn(false);
  return { el: h('div', { class: 'stack' }, layout([graph.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ Read by the columns'), h('span', { class: 'k1' }, '■ To predict'), h('span', {}, '□ Not yet known')), day.el], reads.el, say, h('p', { class: 'lab-name' }, 'Columns, all known that morning'), h('div', { class: 'stack' }, boxes.map((b) => b.el))), h('div', {}, h('p', { class: 'lab-name' }, 'The table it becomes, last three rows'), table)), destroy: sc.destroy };
}
