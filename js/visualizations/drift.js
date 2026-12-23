// Watching the inputs of a model that was trained in 2011. Which alarm matters?
import { h, s, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { readTable, describe, fit, guess, psi } from '../algorithms/bikes.js';
import { scope, slider, segmented, layout, readouts, board, linear, num } from './kit.js';

const COLUMNS = [['temp', 'Temperature'], ['humidity', 'Humidity'], ['wind', 'Wind'], ['rides', 'Rides (known later)']], MONTHS = 'January February March April May June July August September October November December'.split(' ');
export default async function drift() {
  const days = readTable(await fetch('assets/data/bikes.csv').then((r) => r.text())), old = days.slice(0, 365), month = (d) => Number(d.date.slice(5, 7)) - 1, w = fit(old.map((d) => describe(d)), old.map((d) => d.rides));
  const sc = scope(); let at = 0, base = 'year', shown = 'temp'; const now = () => days.filter((d) => d.date >= '2012' && month(d) === at), before = () => (base === 'year' ? old : old.filter((d) => [11, 0, 1].includes((month(d) - at + 12) % 12)));
  const picture = board(sc, { label: 'Two crowds of values: before in outline, now filled', height: 210, role: 'img', draw(g, wide, hgt) {
    const a = before().map((d) => d[shown]), b = now().map((d) => d[shown]), all = days.map((d) => d[shown]), lo = Math.min(...all), hi = Math.max(...all), n = 16, x = linear(lo, hi, 8, wide - 8), share = (v) => { const c = Array(n).fill(0); v.forEach((t) => { c[Math.min(n - 1, Math.floor((n * (t - lo)) / (hi - lo)))] += 1 / v.length; }); return c; };
    const p = share(a), q = share(b), y = linear(0, Math.max(...p, ...q), hgt - 26, 10), step = (wide - 16) / n;
    g.append(...q.map((v, i) => s('rect', { class: 'px-b', 'fill-opacity': 0.75, x: 8 + i * step + 1, y: y(v), width: step - 2, height: hgt - 26 - y(v) })), s('path', { class: 'before-line', d: `M8 ${hgt - 26}${p.map((v, i) => `V${y(v)}H${8 + (i + 1) * step}`).join('')}V${hgt - 26}` }),
      s('text', { x: 8, y: hgt - 7, 'font-size': 13 }, num(lo, 0)), s('text', { x: wide - 8, y: hgt - 7, 'text-anchor': 'end', 'font-size': 13 }, `${num(hi, 0)}${{ temp: ' °C', humidity: '%', wind: ' km/h', rides: ' rides' }[shown]}`), s('line', { class: 'base', x1: 8, x2: wide - 8, y1: hgt - 26, y2: hgt - 26 }), s('title', {}, `${x(lo)}`));
  } });
  const rows = h('ol', { class: 'near-list alarm' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ error: ['Mean error of the model', 'lead'], first: ['Its error in 2011'] }), looked = new Set();
  const home = old.reduce((t, d) => t + Math.abs(guess(w, describe(d)) - d.rides), 0) / 365;
  function draw() {
    const a = before(), b = now(), marks = COLUMNS.map(([id, name]) => ({ id, name, v: psi(a.map((d) => d[id]), b.map((d) => d[id])) })), miss = b.map((d) => guess(w, describe(d)) - d.rides), error = miss.reduce((t, v) => t + Math.abs(v), 0) / b.length, few = miss.filter((v) => v < 0).length;
    swap(rows, marks.map((m) => h('li', { class: m.v >= 0.25 ? 'loud' : '' }, h('button', { type: 'button', 'aria-pressed': String(m.id === shown), onclick: () => { shown = m.id; draw(); } }, m.name), h('span', { class: 'lane' }, h('i', { style: { width: `${Math.min(100, (100 * m.v) / 3)}%` } }), h('s', { style: { left: `${(100 * 0.25) / 3}%` } })), h('span', { class: 'num' }, num(m.v)))));
    reads.set({ error: `${Math.round(error).toLocaleString('en-US')} rides`, first: `${Math.round(home)} rides` }); picture.redraw(); looked.add(at);
    const temp = marks[0].v; say.textContent = `${few} of ${b.length} guesses were too low. ${base === 'year' && temp >= 0.25 ? 'The temperature sounds a loud alarm, but only because one month is compared with a whole year. The model has seen such days.' : 'Compared with the same season, the alarms of the weather are much quieter.'} ${marks[3].v > 1 ? 'What really changed are the rides, and those you learn only afterwards.' : ''}`;
    if (looked.size === 12 && labMilestone('drift:year')) toast('A whole year watched', 'In no month did the weather explain the error.');
    if (base === 'season' && temp < 0.25 && error > 2000 && labMilestone('drift:quiet')) toast('All quiet, all wrong', 'No alarm from the temperature, and more than 2,000 rides off every day.');
  }
  draw();
  return { el: layout(h('div', { class: 'stack' }, picture.box, h('p', { class: 'key' }, h('span', { class: 'k3' }, '▭ before'), h('span', { class: 'k1' }, '■ this month')), h('p', { class: 'pixel-name' }, 'PSI: how different are the two crowds? The line marks 0.25'), rows), say, reads.el,
    slider({ label: 'Month of 2012', min: 0, max: 11, step: 1, value: 0, format: (v) => MONTHS[v], oninput: (v) => { at = v; draw(); } }).el, segmented({ label: 'Compare with', show: true, value: 'year', options: [['year', 'All of 2011'], ['season', 'The same season of 2011']], onchange: (v) => { base = v; draw(); } }).el), destroy: sc.destroy };
}
