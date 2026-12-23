// One year of a living model: how often to train it again, and on how many days?
import { h, s, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { readTable, describe, live } from '../algorithms/bikes.js';
import { scope, slider, segmented, layout, readouts, board, linear } from './kit.js';

const START = 366 - 1, whole = (v) => Math.round(v).toLocaleString('en-US'), RHYTHM = [['0', 'Never again'], ['91', 'Every quarter'], ['30', 'Every month'], ['7', 'Every week'], ['1', 'Every day']];
export default async function retrain() {
  const days = readTable(await fetch('assets/data/bikes.csv').then((r) => r.text())), X = days.map((d) => describe(d)), y = days.map((d) => d.rides), sc = scope(); let every = 0, window = 365, run;
  const picture = board(sc, { label: 'Rides on each day of 2012, and what the model expected', height: 300, role: 'img', draw(g, w, hgt) {
    const n = y.length - START, x = linear(0, n - 1, 44, w - 6), v = linear(0, 9000, hgt - 24, 10); g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, 3000, 6000, 9000].map((t) => [s('line', { x1: 44, x2: w - 6, y1: v(t), y2: v(t) }), s('text', { x: 38, y: v(t) + 4, 'text-anchor': 'end' }, whole(t))]), ['Jan', 'Apr', 'Jul', 'Oct'].map((m, i) => s('text', { x: x(i * 91), y: hgt - 6 }, m))),
      ...run.trained.length <= 60 ? run.trained.map((t) => s('line', { class: 'trained', x1: x(t - START), x2: x(t - START), y1: hgt - 24, y2: hgt - 32 })) : [], ...y.slice(START).map((r, i) => s('circle', { class: 'day-dot', cx: x(i), cy: v(r), r: 2.4 })), s('path', { class: 'size-line on', d: `M${run.guesses.map((t, i) => `${x(i)} ${v(Math.max(0, Math.min(9000, t)))}`).join('L')}` }));
  } });
  const curve = board(sc, { label: 'Mean error over four weeks', height: 130, role: 'img', draw(g, w, hgt) {
    const e = run.errors, smooth = e.map((_, i) => { const part = e.slice(Math.max(0, i - 27), i + 1); return part.reduce((a, b) => a + b, 0) / part.length; }), x = linear(0, e.length - 1, 44, w - 6), v = linear(0, 3500, hgt - 8, 8);
    g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, 1500, 3000].map((t) => [s('line', { x1: 44, x2: w - 6, y1: v(t), y2: v(t) }), s('text', { x: 38, y: v(t) + 4, 'text-anchor': 'end' }, whole(t))])), s('path', { class: 'error-line', d: `M${smooth.map((t, i) => `${x(i)} ${v(Math.min(3500, t))}`).join('L')}` }));
  } });
  const reads = readouts({ error: ['Mean error in 2012', 'lead'], times: ['Trainings'], back: ['Error in the last month'] }), say = h('p', { class: 'status', role: 'status' });
  function change() {
    run = live(X, y, { start: START, every, window }); picture.redraw(); curve.redraw(); const last = run.errors.slice(-30).reduce((a, b) => a + b, 0) / 30;
    reads.set({ error: `${whole(run.error)} rides`, times: String(run.trained.length), back: `${whole(last)} rides` });
    say.textContent = !every ? `Trained once, on the ${window} days before. The city kept on discovering the bikes, and the model did not hear of it.` : window > 300 ? 'It is trained again and again, but most of what it reads is old. Old days pull it back into the past.' : window < 25 ? 'It only knows the last few weeks, so it has hardly seen rain or heat. Now chance decides.' : run.error < 760 ? 'Fresh enough to follow the growth, long enough to know the weather.' : 'Better than never. The steps in the blue line show how it falls behind and catches up.';
    if (run.error < 750 && labMilestone('retrain:fresh')) toast('Well kept', 'Less than 750 rides off, on a year that the first model missed by 2,000.');
    if (every === 1 && run.error > 1200 && labMilestone('retrain:old')) toast('Busy, but stuck', 'Trained every single day, and still pulled back by old data.');
  }
  change();
  return { el: layout(h('div', { class: 'stack' }, picture.box, h('p', { class: 'key' }, h('span', { class: 'k3' }, '● real rides'), h('span', { class: 'k0' }, '– what the model expected'), h('span', { class: 'k2' }, '| trained again')), h('p', { class: 'pixel-name' }, 'Mean error of the last four weeks, in rides a day'), curve.box), say, reads.el,
    segmented({ label: 'Train again', show: true, value: '0', options: RHYTHM, onchange: (v) => { every = Number(v); change(); } }).el, slider({ label: 'Days that it learns from', min: 14, max: 365, step: 1, value: window, format: (v) => (v === 365 ? 'the last 365' : `the last ${v}`), oninput: (v) => { window = v; change(); } }).el, h('p', { class: 'fine' }, 'On 29 October, the hurricane Sandy hit the city. Only 22 bikes were rented. No amount of training foresees that.')), destroy: sc.destroy };
}
