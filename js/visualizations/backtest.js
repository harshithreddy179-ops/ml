// Testing a forecaster the only honest way: stand at a moment, look ahead, move on.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { FORECASTERS, backtest as run, mean } from '../algorithms/series.js';
import { SERIES } from './seasons.js';
import { scope, slider, segmented, button, readouts, board, layout, linear, axes, ticks, num, rush } from './kit.js';

export default async function backtest({ series = 'co2', method = 'last' } = {}) {
  const sc = scope(); let id = series, all = await SERIES[id].load(), who = method, folds = 5, shown = 5, results;
  const S = () => SERIES[id];
  const pad = { l: 48, r: 10, t: 26, b: 34 };
  const chart = board(sc, { label: 'The series and the forecasts made at each stop', height: 330, role: 'img', draw(layer, w, hgt) {
    const n = all.length, from = Math.max(0, n - S().m * 12), part = results[who].folds.slice(0, shown), stop = part.length ? part.at(-1).at : results[who].folds[0].at, values = [...all.slice(from), ...results[who].folds.flatMap((f) => f.guess)], a = Math.min(...values), b = Math.max(...values), g = (b - a) * 0.06, sx = linear(from, n - 1, pad.l, w - pad.r), sy = linear(a - g, b + g, hgt - pad.b, pad.t);
    const line = (list, at) => list.map((v, i) => `${i ? 'L' : 'M'}${sx(at + i).toFixed(1)} ${sy(v).toFixed(1)}`).join('');
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: ticks(from, n - 1, 5).filter((t) => t % 1 === 0), yTicks: ticks(a, b, 4), fx: (t) => (S().start ? (S().start + t / 12).toFixed(0) : t), yLabel: S().label, xLabel: S().start ? 'Year' : 'Day' }),
      part.map((f, i) => s('rect', { class: i === part.length - 1 ? 'window live' : 'window', x: sx(f.at) - 1, width: sx(f.at + S().m - 1) - sx(f.at) + 2, y: pad.t, height: hgt - pad.t - pad.b })), s('path', { class: 'line-a thin', d: line(all.slice(from, stop), from) }), s('path', { class: 'line-ghost', d: line(all.slice(stop - 1), stop - 1) }), part.map((f) => s('path', { class: 'line-b', d: line(f.guess, f.at) })), s('line', { class: 'now-line', x1: sx(stop - 0.5), x2: sx(stop - 0.5), y1: pad.t, y2: hgt - pad.b })]);
  } });
  const table = h('div', { class: 'cols' }), reads = readouts({ e: ['Average miss', 'lead'], cheat: ['With a shuffled split instead'] }), say = h('p', { class: 'status', role: 'status' });
  /** Hide random points and fill them from their neighbours in time: what a shuffled split really tests. */
  const cheat = () => { const miss = []; for (let i = 1; i < all.length - 1; i += 5) miss.push(Math.abs(all[i] - (all[i - 1] + all[i + 1]) / 2)); return mean(miss); };
  function calc() { results = Object.fromEntries(Object.keys(FORECASTERS).map((k) => [k, run(all, S().m, k, { folds })])); draw(); }
  function draw() {
    chart.redraw(); const worst = Math.max(...Object.values(results).map((r) => r.error)), best = Object.keys(results).reduce((a, b) => (results[b].error < results[a].error ? b : a)), focus = [...table.children].indexOf(document.activeElement);
    const kids = Object.entries(FORECASTERS).map(([k, f]) => h('button', { type: 'button', class: 'col-row', 'aria-pressed': String(k === who), onclick: () => { loop.stop(); who = k; shown = folds; draw(); if (results[k].error === results[best].error && labMilestone('backtest:best')) toast('Tested by time', 'Judged only on moments that the method had not seen.'); } }, h('b', {}, f.name), h('span', { class: 'lane' }, h('i', { style: { width: `${(100 * results[k].error) / worst}%` } })), h('span', { class: 'num' }, num(results[k].error)))); table.replaceChildren(...kids); if (focus >= 0) kids[focus].focus();
    reads.set({ e: num(results[who].error), cheat: num(cheat()) });
    const s0 = results.season.error, r = results[who].error;
    say.textContent = shown < folds ? `Stop ${shown} of ${folds}. Trained only on what lies left of the dashed line, it looks one season ahead.` : who === best ? `The best of these five here. ${who === 'season' || who === 'last' || who === 'average' ? 'A rule without any training won, which happens often. Always include one.' : `It beats “same time last season” by ${Math.round(100 * (1 - r / s0))}%.`}` : r > s0 ? 'Worse than repeating last season, which costs nothing. A model like this should not be used.' : `Better than repeating last season, but “${FORECASTERS[best].name.toLowerCase()}” is better still.`;
  }
  let wait = 0; const loop = sc.loop(chart.box, () => { wait += 1; if (wait % 45) return true; shown += 1; draw(); return shown < folds; });
  const play = button('Walk through time', () => { shown = 1; wait = 0; draw(); if (!rush(() => { shown += 1; return shown < folds; })) loop.start(); else draw(); }, 'primary');
  const pick = segmented({ show: true, label: 'Series', value: id, options: ['co2', 'sales', 'walk'].map((k) => [k, SERIES[k].name]), onchange: async (k) => { loop.stop(); const q = await SERIES[k].load(); id = k; all = q; shown = folds; calc(); } });
  const stops = slider({ label: 'Stops', min: 2, max: 8, step: 1, value: folds, format: String, oninput: (v) => { loop.stop(); folds = v; shown = v; calc(); } });
  calc();
  return { el: layout([chart.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— What was known'), h('span', { class: 'k1' }, '— Forecasts'), h('span', {}, '— Faint: what then happened'))], reads.el, say, h('div', { class: 'btn-row' }, play), h('p', { class: 'lab-name' }, 'Forecaster, and its average miss'), table, stops.el, pick.el), destroy: sc.destroy };
}
