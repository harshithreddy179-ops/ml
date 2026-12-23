// Nine measurements of a swinging weight. What does a curve know that also knows physics?
import { h, s, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { END, truth, bend, miss } from '../algorithms/spring.js';
import { scope, slider, checkbox, layout, button, readouts, board, linear, num } from './kit.js';

const FRICTION = 0.4, STIFFNESS = 9;
export default function spring() {
  const sc = scope(); let count = 9, until = 2.5, noise = 0.03, trust = 0, believed = 9, seed = 4, reveal = false, points = [], curve;
  const picture = board(sc, { label: 'Height of the weight over time: measurements, the learned curve, and the truth', height: 320, role: 'img', draw(g, w, hgt) {
    const x = linear(0, END, 36, w - 8), y = linear(-1.25, 1.25, hgt - 26, 10), path = (f) => `M${Array.from({ length: 181 }, (_, i) => { const t = (END * i) / 180; return `${x(t).toFixed(1)} ${y(Math.max(-1.6, Math.min(1.6, f(t)))).toFixed(1)}`; }).join('L')}`;
    g.append(s('rect', { class: 'unseen', x: x(until), y: 10, width: x(END) - x(until), height: hgt - 36 }), s('g', { class: 'axes', 'aria-hidden': 'true' }, [-1, 0, 1].map((v) => [s('line', { x1: 36, x2: w - 8, y1: y(v), y2: y(v) }), s('text', { x: 30, y: y(v) + 4, 'text-anchor': 'end' }, String(v).replace('-', '−'))]), [0, 2, 4, 6].map((v) => s('text', { x: x(v), y: hgt - 7, 'text-anchor': v === 6 ? 'end' : 'middle' }, v === 6 ? '6 seconds' : String(v)))), s('text', { x: x(END) - 6, y: 26, 'text-anchor': 'end', 'font-size': 13 }, 'nobody measured here'));
    if (reveal) g.append(s('path', { class: 'truth-line', d: path((t) => truth(t, FRICTION, STIFFNESS)) })); g.append(s('path', { class: `size-line on ${trust ? 'with-law' : ''}`, d: path(curve) }), ...points.map(([t, v]) => s('circle', { class: 'px-b', cx: x(t), cy: y(v), r: 6 }))); } });
  const reads = readouts({ out: ['Mean error where nobody measured', 'lead'], in: ['Mean error where we measured'] }), say = h('p', { class: 'status', role: 'status' });
  function change() {
    const r = rng(seed); points = Array.from({ length: count }, (_, i) => { const t = (until * i) / (count - 1); return [t, truth(t, FRICTION, STIFFNESS) + noise * gaussian(r)]; }); curve = bend(points, { trust, friction: FRICTION, stiffness: believed }); const out = miss(curve, FRICTION, STIFFNESS, until, END), ins = miss(curve, FRICTION, STIFFNESS, 0, until); picture.redraw(); reads.set({ out: num(out, 3), in: num(ins, 3) });
    say.textContent = !trust ? 'Between the points the curve is good. After the last point it knows nothing, and sinks to zero.' : Math.abs(believed - STIFFNESS) > 1.5 ? 'You taught it a wrong law. Now it is wrong with great confidence, and even leaves the measurements.' : out < 0.05 ? 'The law fills the future. The points only have to say how it began.' : 'The law helps, but the few points say too little about the beginning.';
    if (trust && out < 0.02 && labMilestone('spring:future')) toast('A look ahead', 'Right about a time that nobody measured.'); if (trust && Math.abs(believed - STIFFNESS) >= 3 && labMilestone('spring:wrong')) toast('A wrong law', 'Knowledge helps only if it is true.');
  }
  change();
  return { el: layout(h('div', { class: 'stack' }, picture.box, h('p', { class: 'key' }, h('span', { class: 'k1' }, '● measurement'), h('span', { class: 'k0' }, '– what the program learned'), h('span', { class: 'k3' }, '┄ the truth, if shown'))), checkbox('The curve must obey the law of the spring', false, (v) => { trust = v ? 0.05 : 0; change(); }).el, checkbox('Show the truth', false, (v) => { reveal = v; picture.redraw(); }).el, say, reads.el,
    slider({ label: 'Measurements', min: 3, max: 30, step: 1, value: count, format: String, oninput: (v) => { count = v; change(); } }).el, slider({ label: 'Measured until', min: 0.5, max: 5, step: 0.25, value: until, format: (v) => `${num(v, 2)} seconds`, oninput: (v) => { until = v; change(); } }).el, slider({ label: 'Noise of the measurements', min: 0, max: 0.3, step: 0.01, value: noise, format: (v) => num(v), oninput: (v) => { noise = v; change(); } }).el, slider({ label: 'Stiffness in the law (really 9)', min: 4, max: 16, step: 0.25, value: believed, format: (v) => num(v, 2), oninput: (v) => { believed = v; change(); } }).el, button('Measure again', () => { seed += 1; change(); })), destroy: sc.destroy };
}
