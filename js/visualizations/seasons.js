// A real series taken apart: trend, season, rest, and its memory of its own past.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { decompose, difference, acf, mean } from '../algorithms/series.js';
import { rng, gaussian } from '../algorithms/random.js';
import { scope, segmented, checkbox, readouts, board, layout, linear, axes, ticks, num } from './kit.js';

const read = async (name, column) => { const r = await fetch(new URL(`../../assets/data/${name}.csv`, import.meta.url)); if (!r.ok) throw new Error(name); return (await r.text()).trim().split(/\r?\n/).slice(1).map((l) => Number(l.split(',')[column])); };
export const SERIES = {
  co2: { name: 'Carbon dioxide', m: 12, unit: 'month', start: 1959, per: 12, label: 'Parts per million', load: async () => (await read('co2', 1)).slice(0, 240) },
  sales: { name: 'Shop sales', m: 7, unit: 'day', start: 0, per: 7, label: 'Items sold', load: async () => (await read('sales', 2)).slice(130, 270) },
  noise: { name: 'Pure noise', m: 12, unit: 'step', start: 0, per: 12, label: 'Value', load: async () => { const r = rng(5); return Array.from({ length: 180 }, () => 50 + 6 * gaussian(r)); } },
  walk: { name: 'Random walk', m: 12, unit: 'step', start: 0, per: 12, label: 'Value', load: async () => { const r = rng(11); let v = 50; return Array.from({ length: 180 }, () => (v += 2 * gaussian(r))); } },
};
export default async function seasons({ series = 'co2', view: start = 'parts' } = {}) {
  const sc = scope(); let id = series, v = await SERIES[id].load(), view = start, step = false, year = false;
  const line = (sx, sy, list, from = 0) => { let d = '', pen = false; list.forEach((q, i) => { if (q === null) { pen = false; return; } d += `${pen ? 'L' : 'M'}${sx(i + from).toFixed(1)} ${sy(q).toFixed(1)}`; pen = true; }); return d; };
  const span = (list) => { const q = list.filter((x) => x !== null), a = Math.min(...q), b = Math.max(...q), g = (b - a) * 0.08 || 1; return [a - g, b + g]; };
  const pad = { l: 48, r: 10, t: 26, b: 34 }, S = () => SERIES[id], when = (i) => (S().start ? String(Math.round(S().start + i / S().per)) : `${Math.round(i)}`);
  const changed = () => { let q = v, lost = 0; if (year) { q = difference(q, S().m); lost += S().m; } if (step) { q = difference(q, 1); lost += 1; } return [q, lost]; };
  const main = board(sc, { label: 'The series', height: 460, role: 'img', draw(layer, w, hgt) {
    const sx = linear(0, v.length - 1, pad.l, w - pad.r), xt = S().start ? ticks(0, v.length - 1, 5).map((t) => Math.round(t / 60) * 60).filter((t, i, a) => a.indexOf(t) === i && t < v.length) : ticks(0, v.length - 1, 5);
    const panel = (list, from, top, tall, name, cls, last, zero, flat) => { const [a, b] = flat || span(list), sy = linear(a, b, top + tall - (last ? 34 : 14), top + 24), p = { ...pad, t: top + 24, b: last ? 34 : 14 }; return [axes({ x: sx, y: sy, w, hgt: top + tall, pad: p, xTicks: last ? xt : [], yTicks: ticks(a, b, 3), fx: when, yLabel: name, xLabel: last && (S().start ? 'Year' : `${S().unit[0].toUpperCase()}${S().unit.slice(1)}s`) }), zero && s('line', { class: 'step-line', x1: pad.l, x2: w - pad.r, y1: sy(0), y2: sy(0) }), s('path', { class: cls, d: line(sx, sy, list, from) })]; };
    if (view === 'parts') { const { trend, season, rest } = decompose(v, S().m), wide = Math.max(...season.map(Math.abs), ...rest.filter((q) => q !== null).map(Math.abs)) * 1.15, k = hgt / 4; add(layer, [panel(v, 0, 0, k, `The series: ${S().label.toLowerCase()}`, 'line-a'), panel(trend, 0, k, k, '= Trend', 'line-c'), panel(season, 0, 2 * k, k, '+ Season', 'line-b', false, true, [-wide, wide]), panel(rest, 0, 3 * k, k, '+ What is left', 'line-a thin', true, true, [-wide, wide])]); return; }
    const [q, lost] = changed(), k = hgt / 2, r = acf(q, S().m * 2 + 4), sk = linear(0, r.length - 1, pad.l + 8, w - pad.r - 8), sr = linear(-1, 1, hgt - 42, k + 30), edge = 1.96 / Math.sqrt(q.length);
    add(layer, [panel(q, lost, 0, k, step || year ? 'Changes' : S().label, 'line-a', true, step || year), axes({ x: sk, y: sr, w, hgt, pad: { ...pad, t: k + 30, b: 42 }, xTicks: ticks(0, r.length - 1, 6).filter((t) => t % 1 === 0), yTicks: [-1, 0, 1], xLabel: `Compared with this many ${S().unit}s earlier`, yLabel: 'Autocorrelation' }),
      s('rect', { class: 'reach few', x: pad.l, width: w - pad.l - pad.r, y: sr(edge), height: sr(-edge) - sr(edge) }), r.map((c, i) => [s('line', { class: i % S().m === 0 ? 'line-b' : 'line-a', x1: sk(i), x2: sk(i), y1: sr(0), y2: sr(c) }), s('circle', { class: `mark ${i % S().m === 0 ? 'g5' : 'g0'}`, cx: sk(i), cy: sr(c), r: 4 })])]);
  } });
  const reads = readouts({ a: ['Memory, one step back'], b: ['Memory, one season back'], c: ['Average, first and second half'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    main.redraw(); const [q] = view === 'parts' ? [v] : changed(), r = acf(q, S().m), half = q.length >> 1, edge = 1.96 / Math.sqrt(q.length), one = mean(q.slice(0, half)), two = mean(q.slice(half)); steps.hidden = view === 'parts';
    reads.set({ a: num(r[1]), b: num(r[S().m]), c: `${num(one, 1)} and ${num(two, 1)}` });
    if (view === 'parts') say.textContent = { co2: 'Real measurements from Hawaii. The slow climb, the breathing of the forests each year, and very little left over.', sales: 'Simulated sales. The season is a week long. The large leftovers are the days of a festival and of advertising.', noise: 'There is nothing to find here. The method still prints a “season”, but it is no larger than the rest.', walk: 'Each value is the last one plus a random step. The trend looks convincing, and means nothing for the future.' }[id];
    else say.textContent = !step && !year ? (r[1] > 0.6 ? 'The bars fade slowly: the series wanders or climbs, so it is not stationary. Take differences.' : 'The bars drop at once.') : Math.max(...r.slice(1).map(Math.abs)) < 3 * edge && Math.abs(r[S().m]) < 3.4 * edge ? 'Hardly any memory is left. The rest is close to noise, and that is the goal.' : r[S().m] > 0.5 ? 'The slow fade is gone, but every season the orange bars return. Subtract the same time last season as well.' : r[1] > 0.5 ? 'The season is gone. Neighbours still resemble each other, which an autoregression can use.' : r[S().m] < -0.3 ? 'The orange bar has turned negative. That is the usual trace of a seasonal difference, and a model can use it.' : 'Now it moves around a constant level. The bars that remain show what a model can still use.';
    if (view === 'memory' && id === 'co2' && step && year && labMilestone('seasons:still')) toast('Standing still', 'You turned 20 years of climbing carbon dioxide into a stationary series.');
  }
  const views = segmented({ show: true, label: 'View', value: view, options: [['parts', 'Take it apart'], ['memory', 'Memory and differences']], onchange: (q) => { view = q; draw(); } });
  const steps = h('div', { class: 'stack' }, checkbox('Subtract the step before', false, (q) => { step = q; draw(); }).el, checkbox('Subtract the same time last season', false, (q) => { year = q; draw(); }).el);
  const pick = segmented({ show: true, label: 'Series', value: id, options: Object.entries(SERIES).map(([k, q]) => [k, q.name]), onchange: async (k) => { const q = await SERIES[k].load(); id = k; v = q; draw(); } });
  draw();
  return { el: layout(main.box, reads.el, say, views.el, steps, pick.el), destroy: sc.destroy };
}
