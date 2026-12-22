// Paint two kinds of points, then see how seven algorithms divide the same field.
import { h, s, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { SHAPES, shapePoints } from '../algorithms/datasets.js';
import { CLASSIFIERS, defaults, accuracy } from '../algorithms/classifiers.js';
import { scope, slider, segmented, readouts, button, handle, layout, num } from './kit.js';
import { plane, glyph, paint, twoSided } from './plane.js';

const percent = (v) => (Number.isFinite(v) ? `${Math.round(100 * v)}%` : '–');
/** Accuracy on points the model did not see: five models, each tested on the fifth it was not given. */
export function crossCheck(id, points, dials, folds = 5) {
  const random = rng(7), order = points.map((p) => [random(), p]).sort((a, b) => a[0] - b[0]).map((q) => q[1]);
  let right = 0;
  for (let f = 0; f < folds; f += 1) {
    const learn = order.filter((_, i) => i % folds !== f), held = order.filter((_, i) => i % folds === f);
    if (new Set(learn.map((p) => p.label)).size < 2 || !held.length) return NaN;
    right += accuracy(CLASSIFIERS[id].fit(learn, dials), held) * held.length;
  }
  return right / order.length;
}

export default function classifiers({ algorithm = 'knn', data = 'moons', compare = true, locked = false } = {}) {
  const sc = scope(), dials = Object.fromEntries(Object.keys(CLASSIFIERS).map((id) => [id, defaults(id)]));
  let id = algorithm, kind = data, seed = 5, points = shapePoints(kind, seed, 90), brush = 0, model = null, ground = null, own = false, cursor = [5, 5];
  const grip = handle(sc, { label: 'Brush. Arrow keys move it, Enter places a point.', cls: 'brush', move: (x, y) => { cursor = [clamp(field.sx.invert(x)), clamp(field.sy.invert(y))]; field.redraw(); }, nudge: (dx, dy) => { cursor = [clamp(cursor[0] + dx * 0.25), clamp(cursor[1] + dy * 0.25)]; field.redraw(); } });
  sc.on(grip.node, 'keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); touch(...cursor); } });
  const field = plane(sc, { label: 'Two classes of points and the area each algorithm gives to them', ground: () => ground, over: [grip.node], draw(sx, sy) {
    grip.put(sx(cursor[0]), sy(cursor[1]));
    return [model?.support?.map((p) => s('circle', { class: 'wrong-ring', cx: sx(p.x), cy: sy(p.y), r: 8.5 })),
      points.map((p) => glyph(p.label, sx(p.x), sy(p.y), 4))];
  } });
  grip.wire(field.box); field.svg.classList.add('paintable');
  const reads = readouts({ held: ['Right on unseen points', 'lead'], train: ['Right on its own points'], n: ['Points'] });
  const say = h('p', { class: 'status', role: 'status' }), dialBox = h('div', { class: 'stack' }), minis = h('div', { class: 'mini' });
  const clamp = (v) => Math.min(9.9, Math.max(0.1, v));

  function touch(x, y) {
    if (x < 0 || x > 10 || y < 0 || y > 10) return;
    if (brush === 2) points = points.filter((p) => Math.hypot(p.x - x, p.y - y) > 0.5);
    else points.push({ x: clamp(x), y: clamp(y), label: brush });
    own = true; refresh();
  }
  sc.on(field.svg, 'click', (e) => { if (!grip.node.contains(e.target)) touch(...field.here(e)); });
  let last = null;
  sc.on(field.svg, 'pointermove', (e) => { if (e.pointerType !== 'mouse' || !(e.buttons & 1) || grip.node.contains(e.target)) return; const p = field.here(e); if (last && Math.hypot(p[0] - last[0], p[1] - last[1]) < 0.55) return; last = p; touch(...p); });

  const ABOUT = {
    logistic: 'One straight border. Whatever the data does, it cannot bend.', knn: 'Each place asks its nearest points. Small k follows every point; large k smooths.',
    bayes: 'It fits one bell curve per class along each axis, so it sees shapes only as upright ovals.', tree: 'Yes-or-no questions about one axis at a time, so every border is a horizontal or vertical step.',
    forest: 'Many different trees vote. The steps blur into a softer border.', boosting: 'Small trees added one after another, each repairing what is left.',
    svm: 'The border with the widest empty margin. Ringed points are its support vectors: remove any other point and nothing changes.' };
  function refresh() {
    const both = new Set(points.map((p) => p.label)).size === 2 && points.length >= 4;
    model = both ? CLASSIFIERS[id].fit(points, dials[id]) : null; ground = model && twoSided(model);
    field.redraw();
    reads.set({ held: both ? percent(crossCheck(id, points, dials[id])) : '–', train: both ? percent(accuracy(model, points)) : '–', n: String(points.length) });
    say.textContent = both ? ABOUT[id] : 'Paint at least four points, with both kinds among them, and the model appears.';
    if (own && both && id !== 'logistic' && points.length >= 12 && crossCheck('logistic', points, {}) < 0.7 && crossCheck(id, points, dials[id]) > 0.9 && labMilestone('classifiers:beyond')) toast('Beyond a line', 'You painted data that a straight line cannot learn, and found a model that can.');
    later();
  }
  let timer = 0;
  function later() { if (!compare) return; clearTimeout(timer); timer = setTimeout(drawMinis, 140); }
  sc.add(() => clearTimeout(timer));
  const boxes = Object.entries(CLASSIFIERS).map(([key, c]) => { const canvas = h('canvas', { 'aria-hidden': 'true' }), text = h('span'); const node = h('button', { type: 'button', onclick: () => { id = key; build(); refresh(); } }, canvas, h('b', {}, c.name), text); return { key, canvas, text, node }; });
  if (compare) minis.append(...boxes.map((b) => b.node));
  function drawMinis() {
    const both = new Set(points.map((p) => p.label)).size === 2 && points.length >= 4;
    for (const b of boxes) {
      const w = b.canvas.clientWidth || 160, hgt = w / 1.25, m = both ? CLASSIFIERS[b.key].fit(points, dials[b.key]) : null;
      paint(b.canvas, field.box, m && twoSided(m), { w, hgt, cell: 5, strong: 0.5 });
      const c = b.canvas.getContext('2d'), k = b.canvas.width / w, st = getComputedStyle(field.box);
      points.forEach((p) => { c.fillStyle = st.getPropertyValue(p.label ? '--amber' : '--cobalt'); c.beginPath(); c.arc((p.x / 10) * w * k, (1 - p.y / 10) * hgt * k, 1.7 * k, 0, 7); c.fill(); });
      b.text.textContent = `${percent(both ? crossCheck(b.key, points, dials[b.key]) : NaN)} on unseen points`;
      b.node.setAttribute('aria-pressed', String(b.key === id));
    }
  }
  function build() {
    dialBox.replaceChildren(...CLASSIFIERS[id].dials.map(([key, label, min, max, step]) => slider({ label, min, max, step, value: dials[id][key], format: (v) => (key.startsWith('log') ? num(10 ** v, v < 0 ? 2 : 1) : String(v)), oninput: (v) => { dials[id][key] = v; refresh(); } }).el));
    boxes.forEach((b) => b.node.setAttribute('aria-pressed', String(b.key === id)));
  }
  const brushes = segmented({ show: true, label: 'Brush', value: '0', options: [['0', '● Circle'], ['1', '✕ Cross'], ['2', 'Eraser']], onchange: (v) => { brush = Number(v); } });
  const shapes = segmented({ show: true, label: 'Data', value: kind, options: Object.entries(SHAPES).map(([k, v]) => [k, v.name]), onchange: (k) => { kind = k; own = false; points = shapePoints(kind, seed, 90); refresh(); } });
  const names = !locked && !compare ? segmented({ show: true, label: 'Algorithm', value: id, options: Object.entries(CLASSIFIERS).map(([k, v]) => [k, v.name]), onchange: (k) => { id = k; build(); refresh(); } }).el : null;
  build(); refresh();
  sc.on(document, 'themechange', later); if (compare) sc.sized(minis, later);
  const el = h('div', {}, layout(field.box, reads.el, say, names, dialBox, h('p', { class: 'fine' }, 'Click or tap the field to add points. With a mouse you can also drag to spray.'), brushes.el, shapes.el,
    h('div', { class: 'btn-row' }, button('New sample', () => { seed += 1; own = false; points = shapePoints(kind, seed, 90); refresh(); }), button('Clear', () => { points = []; own = true; refresh(); }, 'quiet'))), compare && h('div', {}, h('h3', { class: 'mini-title' }, 'The same points, seven ways'), minis));
  return { el, destroy: sc.destroy };
}
