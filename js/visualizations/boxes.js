// Finding objects: measure an overlap, tidy up the many boxes of a real detector, and compare a mask pixel by pixel.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { iou, suppress } from '../algorithms/images.js';
import { scope, slider, segmented, checkbox, readouts, layout, draggable, num, css, ARROWS } from './kit.js';

const box = ([kind, x, y, w, hgt]) => ({ kind, x, y, w, h: hgt }), percent = (v) => `${Math.round(100 * v)}%`;
const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
/** Pairs the surest boxes with objects first. A box counts when it covers an object of its kind by at least one half. */
export function judge(kept, truth) {
  const taken = new Set(), good = [];
  for (const b of kept) { let best = -1, most = 0.5; truth.forEach((t, i) => { const v = iou(b, t); if (!taken.has(i) && t.kind === b.kind && v >= most) { best = i; most = v; } }); good.push(best >= 0); if (best >= 0) taken.add(best); }
  return { good, found: taken };
}

export default async function boxes({ tab = 'tidy' } = {}) {
  const file = await (await fetch('assets/data/scenes.json')).json(), sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }), scenes = file.scenes.map((q) => ({ ...q, truth: q.truth.map(box), boxes: q.boxes.map(([kind, score, x, y, w, hgt]) => ({ kind, score, x, y, w, h: hgt })) }));
  const credit = () => h('p', { class: 'fine' }, 'Photographs: Oxford-IIIT Pet Dataset, CC BY-SA 4.0.');
  const photo = (id, label, tall, over) => h('div', { class: 'photo', style: { 'aspect-ratio': `1000 / ${tall}` } }, h('img', { src: `assets/photos/${id}.webp`, alt: label, width: 500, height: Math.round(tall / 2), decoding: 'async' }), over);
  const frame = (tall, label) => s('svg', { class: 'photo-over', viewBox: `0 0 1000 ${tall}`, role: 'img', 'aria-label': label });
  const rect = (b, cls) => s('rect', { class: `find ${cls}`, x: b.x, y: b.y, width: b.w, height: b.h });

  /* 1. How well does one box fit? */
  let scene = 0, mine = { x: 330, y: 330, w: 420, h: 300 };
  function overlapTab() {
    const q = scenes[2], t = q.truth[0], over = frame(q.tall, 'Your box and the true box'), layer = s('g'), body = h('div', { class: 'grab-box', tabindex: 0, role: 'group', 'aria-label': 'Your box. Arrow keys move it, Shift with arrow keys changes its size.' }), corner = h('i', { class: 'grab-corner' }), reads = readouts({ v: ['Overlap (IoU)', 'lead'], both: ['Shared, of the picture'], all: ['Covered by either'] }), say = h('p', { class: 'status', role: 'status' });
    add(over, layer); body.append(corner); const stage = photo(q.id, 'A cat lying on the keyboard of a laptop', q.tall, [over, body]);
    const draw = () => {
      mine.w = Math.max(60, Math.min(1000 - mine.x, mine.w)); mine.h = Math.max(60, Math.min(q.tall - mine.y, mine.h)); const v = iou(mine, t), x1 = Math.max(mine.x, t.x), y1 = Math.max(mine.y, t.y), sw = Math.max(0, Math.min(mine.x + mine.w, t.x + t.w) - x1), sh = Math.max(0, Math.min(mine.y + mine.h, t.y + t.h) - y1);
      layer.replaceChildren(); add(layer, [sw * sh > 0 && s('rect', { class: 'shared', x: x1, y: y1, width: sw, height: sh }), rect(t, 'truth'), rect(mine, 'mine')]); Object.assign(body.style, { left: `${mine.x / 10}%`, top: `${(100 * mine.y) / q.tall}%`, width: `${mine.w / 10}%`, height: `${(100 * mine.h) / q.tall}%` });
      const all = mine.w * mine.h + t.w * t.h - sw * sh; const whole = 1000 * q.tall; reads.set({ v: num(v, 2), both: `${num((100 * sw * sh) / whole, 1)}%`, all: `${num((100 * all) / whole, 1)}%` });
      say.textContent = v === 0 ? 'No overlap at all: 0.' : v < 0.5 ? 'Below 0.5. Most tests would count the cat as not found, although your box touches it.' : v < 0.75 ? 'At least 0.5: the usual limit for “found”. Look how loosely the box may still sit.' : v < 0.9 ? 'A good fit. Strict tests ask for 0.75 or more.' : 'Almost perfect. Two people who mark the same object rarely agree better than this.';
      if (v >= 0.9 && labMilestone('boxes:fit')) toast('Steady hand', 'Your box overlaps the true one by more than 90%.');
    };
    const unit = () => 1000 / stage.getBoundingClientRect().width; let from = null;
    draggable(sc, body, stage, { start: () => { from = null; }, move: (x, y) => { const k = unit(); if (from) { mine.x = Math.max(0, Math.min(1000 - mine.w, mine.x + (x - from[0]) * k)); mine.y = Math.max(0, Math.min(q.tall - mine.h, mine.y + (y - from[1]) * k)); } from = [x, y]; draw(); } });
    draggable(sc, corner, stage, { move: (x, y) => { const k = unit(); mine.w = x * k - mine.x; mine.h = y * k - mine.y; draw(); } });
    sc.on(body, 'keydown', (e) => { const d = ARROWS[e.key]; if (!d) return; e.preventDefault(); if (e.shiftKey) { mine.w += d[0] * 10; mine.h -= d[1] * 10; } else { mine.x = Math.max(0, Math.min(1000 - mine.w, mine.x + d[0] * 10)); mine.y = Math.max(0, Math.min(q.tall - mine.h, mine.y - d[1] * 10)); } draw(); });
    swap(main, h('p', { class: 'task-line' }, 'Put your box around the cat, as tightly as you can.'), stage, h('p', { class: 'key' }, h('span', { class: 'k1' }, '— your box'), h('span', { class: 'k0' }, '- - the true box'), h('span', {}, 'Drag the box, or its corner'))); swap(side, reads.el, say, h('p', { class: 'formula-line wrap' }, 'IoU = shared ÷ covered by either'), credit()); draw();
  }

  /* 2. Too many boxes */
  let sure = 0.05, cut = 1, showTruth = true;
  function tidyTab() {
    const q = scenes[scene], over = frame(q.tall, 'Boxes of the detector'), reads = readouts({ n: ['Boxes left', 'lead'], found: ['Objects found'], wrong: ['Extra boxes'] }), say = h('p', { class: 'status', role: 'status' });
    const draw = () => {
      const strong = q.boxes.filter((b) => b.score >= sure), { kept } = cut < 1 ? suppress(strong, cut) : { kept: strong.map((_, i) => i) }, boxesLeft = kept.map((i) => strong[i]), { good, found } = judge(boxesLeft, q.truth), extra = good.filter((g) => !g).length;
      over.replaceChildren(); add(over, [showTruth && q.truth.map((t) => rect(t, 'truth')), [...boxesLeft].reverse().map((b) => { const ok = good[boxesLeft.indexOf(b)]; return rect(b, ok ? 'hit' : boxesLeft.length > 25 ? 'extra many' : 'extra'); }), boxesLeft.length <= 12 && boxesLeft.map((b, i) => { const word = `${b.kind} ${percent(b.score)}`, y = Math.max(34, b.y); return s('g', { class: good[i] ? 'tag hit' : 'tag' }, s('rect', { x: b.x, y: y - 34, width: word.length * 17 + 14, height: 34 }), s('text', { x: b.x + 7, y: y - 9 }, word)); })]);
      reads.set({ n: String(boxesLeft.length), found: `${found.size} of ${q.truth.length}`, wrong: String(extra) }); const done = found.size === q.truth.length && !extra;
      say.textContent = done ? 'One box for every object and nothing else. This is what a detector is meant to hand over.' : cut >= 1 ? `${boxesLeft.length} boxes for ${q.truth.length} objects. The network looks at thousands of places at once, and neighbouring places report the same object.` : found.size < q.truth.length ? `Missed: ${q.truth.filter((_, i) => !found.has(i)).map((t) => t.kind).join(' and ')}. ${q.id === 'kittens' ? 'Two overlapping kittens look like one large cat to this detector. No clean-up can repair that.' : q.id === 'dogs' && found.size === 2 ? 'It lies behind the fence, and the detector is only 15% sure of it. Accept less sure boxes and see what it costs.' : 'Accept less sure boxes and see what it costs.'}` : `All found, but ${extra} ${extra === 1 ? 'box is' : 'boxes are'} too many.${q.id === 'dogs' && extra < 3 ? ' With the half-hidden dog a false box came in. Every detector has to choose between missing objects and false alarms.' : ''}`;
      if (done && labMilestone('boxes:tidy')) toast('Tidy', 'Exactly one box for every object.');
    };
    const dials = [slider({ label: 'Keep only boxes at least this sure', min: 0.05, max: 0.95, step: 0.01, value: sure, format: percent, oninput: (v) => { sure = v; draw(); } }), slider({ label: 'Remove a weaker box that overlaps by more than', min: 0.1, max: 1, step: 0.05, value: cut, format: (v) => (v >= 1 ? 'off' : num(v, 2)), oninput: (v) => { cut = v; draw(); } })];
    swap(main, segmented({ label: 'Photograph', options: scenes.map((v, i) => [String(i), v.name]), value: String(scene), onchange: (v) => { scene = Number(v); tidyTab(); } }).el, photo(q.id, q.name, q.tall, over), h('p', { class: 'key' }, h('span', { class: 'k1' }, '— finds an object'), h('span', { class: 'k0' }, '- - true box'), h('span', {}, '— extra')));
    swap(side, reads.el, say, dials.map((d) => d.el), checkbox('Show the true boxes', showTruth, (v) => { showTruth = v; draw(); }).el, credit()); draw();
  }

  /* 3. Pixel by pixel */
  let which = 0, least = 0.5, look = 'both';
  function maskTab() {
    const q = file.masks[which], chance = bytes(q.chance), truth = bytes(q.truth), canvas = h('canvas', { class: 'photo-over', width: q.w, height: q.h, role: 'img', 'aria-label': 'The mask of the model over the photograph' }), reads = readouts({ v: ['Overlap (IoU)', 'lead'], dice: ['Dice score'], same: ['Pixels right'], blank: ['Pixels right if it paints nothing', 'whole'] }), say = h('p', { class: 'status', role: 'status' });
    const draw = () => {
      const c = canvas.getContext('2d'), image = c.createImageData(q.w, q.h), hex = (n) => { const v = parseInt((css(document.body, n) || '#1f44ff').slice(1), 16); return [v >> 16, (v >> 8) & 255, v & 255]; }, blue = hex('--cobalt'), amber = hex('--amber'); let both = 0, one = 0, other = 0, right = 0, all = 0, empty = 0;
      for (let i = 0; i < chance.length; i += 1) { const a = chance[i] / 255 >= least, t = truth[i] === 1; if (truth[i] !== 3) { all += 1; both += a && t; one += a; other += t; right += a === t; empty += !t; } const paint = look === 'model' ? a && blue : look === 'truth' ? truth[i] !== 2 && blue : truth[i] === 3 ? null : a && t ? blue : a !== t ? amber : null; if (paint) image.data.set([...paint, 165], i * 4); }
      c.putImageData(image, 0, 0); const v = both / Math.max(1, one + other - both);
      reads.set({ v: num(v, 2), dice: num((2 * both) / Math.max(1, one + other), 2), same: percent(right / all), blank: percent(empty / all) });
      say.textContent = `${v > 0.85 ? 'Most of the animal is painted, pixel by pixel.' : least > 0.8 ? 'Too strict: parts of the animal are missing.' : least < 0.2 ? 'Too generous: the paint runs over the edge.' : 'The rough shape is right; the edges are not.'} “Pixels right” looks good even for a model that paints nothing, because most pixels are background. That is why overlap is the usual measure.`;
    };
    const say2 = { both: h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ painted and right'), h('span', { class: 'k1' }, '■ wrong, or missing')), model: h('p', { class: 'key' }, h('span', { class: 'k0' }, `■ the model says “${q.kind}”`)), truth: h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ outlined by a person')) }[look];
    swap(main, segmented({ label: 'Photograph', options: file.masks.map((v, i) => [String(i), v.name]), value: String(which), onchange: (v) => { which = Number(v); maskTab(); } }).el, photo(q.id, q.name, Math.round((1000 * q.h) / q.w), canvas), say2, segmented({ label: 'Show', options: [['both', 'Compare'], ['model', 'Model'], ['truth', 'Person']], value: look, onchange: (v) => { look = v; maskTab(); } }).el);
    swap(side, reads.el, say, slider({ label: `Paint a pixel when “${q.kind}” is at least this likely`, min: 0.02, max: 0.98, step: 0.01, value: least, format: percent, oninput: (v) => { least = v; draw(); } }).el, h('p', { class: 'fine' }, 'The rim that the person marked as unsure is left out of the count.'), credit()); draw();
  }
  const open = (v) => { tab = v; ({ fit: overlapTab, tidy: tidyTab, mask: maskTab })[v](); };
  open(tab); sc.on(document, 'themechange', () => { if (tab === 'mask') maskTab(); });
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'Step', options: [['fit', 'Overlap'], ['tidy', 'Too many boxes'], ['mask', 'Pixel by pixel']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
