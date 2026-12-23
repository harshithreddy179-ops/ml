// The decision boundary field. A real logistic regression model: the line and the
// confidence bands are drawn from its weights, and "Let the machine try" runs gradient descent on them.
import { h, announce, debounce, toast, reducedMotion } from '../dom.js';
import { term } from '../terms.js';
import { labMilestone } from '../progress.js';
import { classPoints, CLASS_SETS } from '../algorithms/datasets.js';
import { unpack, measure } from '../algorithms/digits.js';
import * as model from '../algorithms/logistic-regression.js';
import { scope, slider, segmented, readouts, button, draggable, ARROWS, css, fade, num, rush } from './kit.js';

const RATE = 0.8, DECAY = 0.002, MAX_STEPS = 1500;
const MARGIN = 0.94;

const SETS = { digits: { name: 'Handwritten 3s and 8s' }, ...CLASS_SETS };
let field = null; // the handwriting, fetched once
const loadField = () => (field ??= fetch(new URL('../../assets/data/field.json', import.meta.url)).then((r) => { if (!r.ok) throw new Error('field.json'); return r.json(); }).then(prepare).catch((e) => { field = null; throw e; }));

/** Places every digit by two measurements of its ink, each put on a standard scale. */
function prepare({ images, labels }) {
  const pixels = images.map(unpack), facts = pixels.map(measure);
  const standard = (key) => { const v = facts.map((f) => f[key]), mu = v.reduce((a, b) => a + b) / v.length, sd = Math.sqrt(v.reduce((a, b) => a + (b - mu) ** 2, 0) / v.length); return v.map((q) => (q - mu) / sd); };
  const u = standard('lowerLeft'), v = standard('bottom');
  return pixels.map((p, i) => ({ u: u[i], v: v[i], pixels: p, label: labels[i] === '8' ? 1 : 0 }));
}

export default async function boundary({ hero = false } = {}) {
  let digits = null;
  try { digits = await loadField(); } catch { /* offline: the synthetic sets still work */ }
  const sc = scope();
  let kind = digits ? 'digits' : 'clouds', intro = hero && digits && !reducedMotion() ? 0 : 1, sprites = null, seed = 11, a = 1.6, points = [], ends = [{ x: 0, y: 0 }, { x: 0, y: 1 }], k = 3, m, steps = 0, best = null, trained = false, probe = null;

  const canvas = h('canvas', { role: 'img', 'aria-label': 'Examples of two classes, divided by a movable line' });
  const lens = h('canvas', { class: 'lens', width: 8, height: 8, 'aria-hidden': 'true' });
  const names = ['One end of the line', 'Middle of the line', 'Other end of the line'];
  const knobs = names.map((name, i) => h('button', { type: 'button', class: `knob${i === 1 ? ' mid' : ''}`, 'aria-label': `${name}. Use the arrow keys to move it.` }));
  const nudge = h('p', { class: 'nudge', 'aria-hidden': 'true' }, 'Drag me');
  const tipText = h('span');
  const tip = h('div', { class: 'probe', hidden: true }, lens, tipText);
  const stage = h('div', { class: 'arena' }, canvas, knobs, nudge, tip);
  const status = h('p', { class: 'status', role: 'status' });
  const reads = readouts({
    accuracy: [term('accuracy', 'Accuracy'), 'lead'], wrong: ['Mistakes'],
    confidence: ['Average confidence'], loss: [term('log-loss', 'Log loss')],
  });
  const steep = slider({ label: 'How quickly it gets sure', min: 0.6, max: 14, value: k, step: 0.1, format: (v) => v.toFixed(1), oninput: (v) => { k = v; stop(); fromHandles(); byHand(); } });
  const sets = segmented({ label: 'Data', value: kind, options: Object.entries(SETS).filter(([id]) => id !== 'digits' || digits).map(([id, set]) => [id, set.name]), onchange: (id) => { kind = id; reset(); } });
  const train = button('Let the machine try', () => (loop.running ? stop() : begin()), 'primary');
  const another = h('div', { class: 'btn-row' }, button('Scatter new points', () => { seed += 1; reset(); }, 'quiet'));
  const panel = h('div', { class: 'panel' }, reads.el, status, h('div', { class: 'btn-row' }, train, button('Reset', () => reset(), 'quiet')), steep.el, sets.el,
    another);
  const el = h('div', { class: `boundary${hero ? ' hero-lab' : ''}` }, stage, panel);

  let W = 0, H = 0;
  const px = (p) => [((p.x + a) / (2 * a)) * W, ((1 - p.y) / 2) * H];
  const world = (x, y) => ({ x: Math.max(-a * MARGIN, Math.min(a * MARGIN, (x / W) * 2 * a - a)), y: Math.max(-MARGIN, Math.min(MARGIN, 1 - (y / H) * 2)) });

  function fromHandles() { m = model.fromLine(ends[0], ends[1], k); update(); }

  /** Where the model's line crosses the field, pulled in a little so the handles stay reachable. */
  function toHandles() {
    k = model.steepness(m);
    const hits = [];
    const X = a * MARGIN, Y = MARGIN;
    if (Math.abs(m.wy) > 1e-9) for (const x of [-X, X]) { const y = -(m.wx * x + m.b) / m.wy; if (Math.abs(y) <= Y) hits.push({ x, y }); }
    if (Math.abs(m.wx) > 1e-9) for (const y of [-Y, Y]) { const x = -(m.wy * y + m.b) / m.wx; if (Math.abs(x) < X) hits.push({ x, y }); }
    if (hits.length < 2) return;
    let [p, q] = hits;
    if (model.fromLine(p, q, k).wx * m.wx + model.fromLine(p, q, k).wy * m.wy < 0) [p, q] = [q, p];
    const mix = (t) => ({ x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t });
    ends = [mix(0.14), mix(0.86)];
    steep.set(k);
  }

  function solveQuietly() {
    let t = m;
    for (let i = 0; i < MAX_STEPS; i += 1) t = model.step(points, t, RATE, DECAY);
    return model.evaluate(points, t);
  }

  function reset() {
    loop.stop(); sprites = null;
    const few = W < 560;
    another.hidden = kind === 'digits';
    points = kind === 'digits'
      ? digits.slice(0, few ? 110 : 180).map((d) => ({ x: clampTo(d.u * 0.37 * a, a * 0.94), y: clampTo(d.v * 0.36, 0.9), label: d.label, pixels: d.pixels }))
      : classPoints(kind, seed, few ? 130 : 220, 2 * a);
    ends = kind === 'digits' ? [{ x: -a * 0.62, y: 0.3 }, { x: a * 0.52, y: 0.62 }] : [{ x: -a * 0.52, y: -0.5 }, { x: a * 0.34, y: 0.62 }];
    k = 3; steps = 0; trained = false; steep.set(k);
    m = model.fromLine(ends[0], ends[1], k);
    if (model.evaluate(points, m).accuracy < 0.5) { ends.reverse(); m = model.fromLine(ends[0], ends[1], k); }
    best = solveQuietly();
    train.textContent = 'Let the machine try';
    status.textContent = {
      moons: 'These shapes interlock. See how far a straight line can get.',
      digits: 'Real handwriting. Put the 3s on one side and the 8s on the other. Ringed digits are on the wrong side.',
    }[kind] || 'Drag the line until as few points as possible are ringed.';
    update();
  }

  function tick() {
    for (let i = 0; i < 3; i += 1) { m = model.step(points, m, RATE, DECAY); steps += 1; }
    const g = model.gradient(points, m, DECAY);
    toHandles();
    update();
    if (Math.hypot(g.gx, g.gy, g.gb) > 0.0015 && steps < MAX_STEPS) return true;
    finish();
    return false;
  }
  function begin() {
    steps = 0; stage.classList.add('touched');
    train.textContent = 'Stop';
    status.textContent = 'Gradient descent is nudging the line, a little on every step, towards lower log loss.';
    if (!rush(tick)) loop.start();
  }
  function stop() { if (loop.running) { loop.stop(); train.textContent = 'Let the machine try'; status.textContent = `Stopped after ${steps} steps.`; } }
  function finish() {
    trained = true;
    train.textContent = 'Let the machine try';
    const now = model.evaluate(points, m);
    status.textContent = kind === 'moons'
      ? `${steps} steps, and still ${now.wrong} mistakes. No straight line can follow this shape. That limit belongs to the model, not the training.`
      : `Settled after ${steps} steps: ${now.wrong} mistakes. It lowers log loss, not the mistake count, so you may still beat it by hand.`;
  }

  const say = debounce(() => { const e = model.evaluate(points, m); announce(`Accuracy ${(100 * e.accuracy).toFixed(0)} percent, ${e.wrong} mistakes`); }, 500);
  function byHand() {
    stage.classList.add('touched');
    const now = model.evaluate(points, m);
    say();
    if (trained && now.wrong <= best.wrong && labMilestone('boundary:beat')) toast('Out-drew the machine', `You matched its ${best.wrong} mistakes by hand.`);
    if (trained) status.textContent = now.wrong <= best.wrong ? `You: ${now.wrong} mistakes. The machine: ${best.wrong}. Well drawn.` : `You: ${now.wrong} mistakes. The machine: ${best.wrong}.`;
  }

  function place(i, target) {
    stop();
    if (i === 1) {
      const mid = { x: (ends[0].x + ends[1].x) / 2, y: (ends[0].y + ends[1].y) / 2 };
      const dx = target.x - mid.x, dy = target.y - mid.y;
      const moved = ends.map((p) => ({ x: p.x + dx, y: p.y + dy }));
      if (moved.every((p) => Math.abs(p.x) <= a * MARGIN + 1e-6 && Math.abs(p.y) <= MARGIN + 1e-6)) ends = moved;
    } else {
      const e = i === 0 ? 0 : 1;
      if (Math.hypot(target.x - ends[1 - e].x, target.y - ends[1 - e].y) < 0.15) return;
      ends[e] = target;
    }
    fromHandles();
    byHand();
  }
  const spot = (i) => (i === 1 ? { x: (ends[0].x + ends[1].x) / 2, y: (ends[0].y + ends[1].y) / 2 } : ends[i ? 1 : 0]);

  knobs.forEach((knob, i) => {
    draggable(sc, knob, stage, { move: (x, y) => place(i, world(x, y)) });
    sc.on(knob, 'keydown', (e) => {
      const dir = ARROWS[e.key];
      if (!dir) return;
      e.preventDefault();
      const size = e.shiftKey ? 0.16 : 0.03, p = spot(i);
      place(i, world(...px({ x: p.x + dir[0] * size, y: p.y + dir[1] * size })));
    });
  });
  sc.on(stage, 'pointermove', (e) => {
    if (e.pointerType === 'touch') return;
    const box = stage.getBoundingClientRect();
    probe = [e.clientX - box.left, e.clientY - box.top];
    showProbe();
  });
  sc.on(stage, 'pointerleave', () => { probe = null; tip.hidden = true; });
  function showProbe() {
    if (!probe) return;
    const p = model.probability({ x: (probe[0] / W) * 2 * a - a, y: 1 - (probe[1] / H) * 2 }, m);
    if (intro < 1) return;
    const names = kind === 'digits' ? ['a 3', 'an 8'] : ['circle', 'cross'];
    let near = null, gap = 20;
    if (kind === 'digits') for (const q of points) { const [x, y] = px(q), d = Math.hypot(x - probe[0], y - probe[1]); if (d < gap) { gap = d; near = q; } }
    tip.hidden = false;
    lens.hidden = !near;
    if (near) {
      const view = model.probability(near, m), says = view > 0.5 ? 1 : 0;
      stamp(lens, near.pixels, css(el, '--ink'));
      tipText.textContent = says === near.label ? `Someone wrote ${names[near.label]}. The line agrees, ${Math.round(100 * Math.max(view, 1 - view))}% sure.` : `Someone wrote ${names[near.label]}. The line says ${names[says]}, ${Math.round(100 * Math.max(view, 1 - view))}% sure.`;
    } else tipText.textContent = `Here it would say ${names[p > 0.5 ? 1 : 0]}, ${Math.round(100 * Math.max(p, 1 - p))}% sure`;
    const bw = tip.offsetWidth, bh = tip.offsetHeight;
    tip.style.transform = `translate(${probe[0] + 20 + bw > W ? probe[0] - bw - 16 : probe[0] + 20}px, ${Math.max(4, Math.min(H - bh - 6, probe[1] - bh / 2))}px)`;
  }

  function update() {
    const e = model.evaluate(points, m);
    reads.set({ accuracy: `${(100 * e.accuracy).toFixed(1)}%`, wrong: `${e.wrong} of ${points.length}`, confidence: `${(100 * e.confidence).toFixed(0)}%`, loss: num(e.loss, 3) });
    knobs.forEach((knob, i) => { const [x, y] = px(spot(i)); knob.style.transform = `translate(${x}px, ${y}px)`; });
    const [nx, ny] = px(ends[1]);
    nudge.style.transform = `translate(${Math.min(nx + 26, W - 90)}px, ${ny - 16}px)`;
    showProbe();
    draw();
  }

  function draw() {
    if (!W || !points.length) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    const c = canvas.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ink = css(el, '--ink'), sheet = css(el, '--sheet'), grid = css(el, '--grid'), blue = css(el, '--cobalt'), orange = css(el, '--amber');
    c.fillStyle = sheet; c.fillRect(0, 0, W, H);
    const drawn = ease((intro - 0.62) / 0.38); // how much of the line has appeared
    c.globalAlpha = drawn;

    // Confidence as colour: one gradient running at right angles to the line.
    const unit = H / 2; // pixels per world unit
    const len = model.steepness(m) || 1e-6;
    const n = [m.wx / len, -m.wy / len]; // towards "cross", in screen directions
    const [ox, oy] = px(model.project({ x: 0, y: 0 }, m));
    const reach = (6 / len) * unit;
    for (const [colour, sign] of [[blue, -1], [orange, 1]]) {
      const g = c.createLinearGradient(ox, oy, ox + sign * n[0] * reach, oy + sign * n[1] * reach);
      for (let i = 0; i <= 10; i += 1) {
        const sure = 2 * model.sigmoid((6 * i) / 10) - 1;
        g.addColorStop(i / 10, fade(colour, sure * 0.3));
      }
      const far = 2 * (W + H);
      c.save();
      c.beginPath(); // only this side of the line
      c.moveTo(ox - n[1] * far, oy + n[0] * far); c.lineTo(ox + n[1] * far, oy - n[0] * far);
      c.lineTo(ox + n[1] * far + sign * n[0] * far, oy - n[0] * far + sign * n[1] * far);
      c.lineTo(ox - n[1] * far + sign * n[0] * far, oy + n[0] * far + sign * n[1] * far);
      c.clip(); c.fillStyle = g; c.fillRect(0, 0, W, H); c.restore();
    }

    c.globalAlpha = 1;
    c.strokeStyle = grid; c.lineWidth = 1; c.beginPath();
    const cell = 28;
    for (let x = (W / 2) % cell; x < W; x += cell) { c.moveTo(Math.round(x) + 0.5, 0); c.lineTo(Math.round(x) + 0.5, H); }
    for (let y = (H / 2) % cell; y < H; y += cell) { c.moveTo(0, Math.round(y) + 0.5); c.lineTo(W, Math.round(y) + 0.5); }
    c.stroke();

    // Lines of equal confidence, like contour lines on a map.
    c.font = `500 12px ${css(el, '--sans')}`; c.textBaseline = 'middle'; c.textAlign = 'center';
    if (drawn === 1) for (const [p, colour] of [0.75, 0.9, 0.99].flatMap((q) => [[q, 1], [q, -1]])) {
      const d = (Math.log(p / (1 - p)) / len) * unit * colour;
      const cx = ox + n[0] * d, cy = oy + n[1] * d;
      const seg = clip(cx, cy, -n[1], n[0], W, H);
      if (!seg) continue;
      c.globalAlpha = 0.34; c.strokeStyle = ink; c.lineWidth = 1;
      c.beginPath(); c.moveTo(seg[0], seg[1]); c.lineTo(seg[2], seg[3]); c.stroke();
      const size = Math.hypot(seg[2] - seg[0], seg[3] - seg[1]);
      if (size > 170) {
        const low = seg[1] > seg[3] ? [seg[0], seg[1], seg[2], seg[3]] : [seg[2], seg[3], seg[0], seg[1]];
        const t = 46 / size, lx = low[0] + (low[2] - low[0]) * t, ly = low[1] + (low[3] - low[1]) * t;
        let angle = Math.atan2(n[0], -n[1]);
        if (angle > Math.PI / 2) angle -= Math.PI; if (angle <= -Math.PI / 2) angle += Math.PI;
        c.save(); c.translate(lx, ly); c.rotate(angle); c.globalAlpha = 1;
        const text = `${p * 100}% sure`, tw = c.measureText(text).width + 10;
        c.fillStyle = sheet; c.fillRect(-tw / 2, -8, tw, 16); c.fillStyle = ink; c.fillText(text, 0, 0.5); c.restore();
      }
      c.globalAlpha = 1;
    }

    const r = W < 560 ? 3.6 : 4.4;
    c.lineWidth = 2; c.lineCap = 'round';
    const side = W < 560 ? 21 : 27;
    if (kind === 'digits') sprites ??= new Map(points.map((p) => [p, inkShape(p.pixels, p.label ? orange : blue, 56)]));
    const cols = Math.ceil(Math.sqrt((points.length * W) / H)), rows = Math.ceil(points.length / cols);
    points.forEach((p, i) => {
      let [x, y] = px(p);
      if (intro < 1) { // from a page of handwriting to measured positions
        const t = spring((intro - 0.12 - 0.22 * ((i * 37) % points.length) / points.length) / 0.4);
        const hx = ((i % cols) + 0.5) * (W / cols), hy = (Math.floor(i / cols) + 0.5) * (H / rows);
        x = hx + (x - hx) * t; y = hy + (y - hy) * t;
        c.globalAlpha = Math.min(1, intro * 9);
      }
      const wrong = (model.score(p, m) > 0 ? 1 : 0) !== p.label;
      c.strokeStyle = p.label ? orange : blue;
      c.beginPath();
      if (p.pixels) c.drawImage(sprites.get(p), x - side / 2, y - side / 2, side, side);
      else if (p.label) { c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); } else c.arc(x, y, r, 0, 7);
      c.stroke();
      if (wrong) { c.globalAlpha = drawn; c.strokeStyle = ink; c.lineWidth = 1.5; c.beginPath(); c.arc(x, y, p.pixels ? side * 0.62 : r + 5.5, 0, 7); c.stroke(); c.lineWidth = 2; }
      c.globalAlpha = 1;
    });
    if (kind === 'digits' && drawn === 1) {
      c.fillStyle = ink; c.font = `500 13px ${css(el, '--sans')}`; c.textBaseline = 'alphabetic';
      const label = (text, x, y, align) => { c.textAlign = align; const tw = c.measureText(text).width; c.fillStyle = fade(sheet, 0.85); c.fillRect(align === 'right' ? x - tw - 5 : x - 5, y - 14, tw + 10, 20); c.fillStyle = ink; c.fillText(text, x, y); };
      label('More ink in the lower left →', W - 14, H - 14, 'right');
      label('↑ More of its ink at the bottom', 14, 24, 'left');
    }
    const seg = clip(ox, oy, -n[1], n[0], W, H);
    if (seg && drawn) {
      const mx = (seg[0] + seg[2]) / 2, my = (seg[1] + seg[3]) / 2, at = (x, y) => [mx + (x - mx) * drawn, my + (y - my) * drawn];
      c.strokeStyle = ink; c.lineWidth = 3; c.beginPath(); c.moveTo(...at(seg[0], seg[1])); c.lineTo(...at(seg[2], seg[3])); c.stroke();
    }
  }

  // The opening: a page of handwriting is measured, sorted, then divided. Any touch skips to the end.
  let began = 0;
  const opening = sc.loop(stage, () => { began ||= performance.now(); intro = Math.min(1, (performance.now() - began) / 2600); draw(); if (intro === 1) ready(); return intro < 1; });
  const ready = () => { intro = 1; opening.stop(); stage.classList.add('ready'); update(); };
  const skip = () => { if (intro < 1) ready(); };
  sc.on(stage, 'pointerdown', skip); sc.on(el, 'focusin', skip); sc.on(panel, 'pointerdown', skip);

  sc.on(document, 'themechange', () => { sprites = null; draw(); });
  const loop = sc.loop(stage, tick);
  sc.sized(stage, (w, hgt) => {
    const first = !W, before = a;
    W = w; H = hgt; a = Math.min(2.8, Math.max(0.6, W / H));
    if (first) { reset(); if (intro < 1) opening.start(); else ready(); }
    else if (Math.abs(a - before) > 0.02) { // stretch everything with the frame so nothing jumps
      const f = a / before;
      points.forEach((p) => { p.x *= f; }); ends.forEach((p) => { p.x *= f; });
      fromHandles();
    } else update();
  });
  return { el, destroy: sc.destroy };
}

/** The part of an infinite line through (x, y) with direction (dx, dy) inside the box. */
function clip(x, y, dx, dy, W, H) {
  let lo = -1e9, hi = 1e9;
  for (const [p, d, max] of [[x, dx, W], [y, dy, H]]) {
    if (Math.abs(d) < 1e-9) { if (p < 0 || p > max) return null; continue; }
    const t1 = -p / d, t2 = (max - p) / d;
    lo = Math.max(lo, Math.min(t1, t2)); hi = Math.min(hi, Math.max(t1, t2));
  }
  return hi > lo ? [x + dx * lo, y + dy * lo, x + dx * hi, y + dy * hi] : null;
}

const clampTo = (v, m) => Math.max(-m, Math.min(m, v));
const ease = (t) => { const u = Math.max(0, Math.min(1, t)); return u * u * (3 - 2 * u); };
/** A lightly damped spring that starts at 0 and settles at 1. */
const spring = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : 1 - Math.exp(-6 * t) * Math.cos(7 * t) * (1 - t));

/** Paints one 8 by 8 digit in a single colour, with ink as opacity. */
export function stamp(canvas, pixels, colour) {
  canvas.width = 8; canvas.height = 8;
  const c = canvas.getContext('2d'), v = parseInt(colour.slice(1), 16), image = c.createImageData(8, 8);
  for (let i = 0; i < 64; i += 1) image.data.set([v >> 16, (v >> 8) & 255, v & 255, Math.round(255 * Math.min(1, pixels[i] * 1.15))], i * 4);
  c.putImageData(image, 0, 0);
  return canvas;
}

const bell = (d) => { const a = Math.abs(d); return a < 1 ? 1 - 2.25 * a * a + 1.25 * a * a * a : a < 2 ? 3 - 6 * a + 3.75 * a * a - 0.75 * a * a * a : 0; }; // cubic interpolation, a little sharpened
const reaches = new Map();
/** For every pixel along one side: how loudly it hears each of the 8 cells. The same for rows and columns, so it is worked out once. */
function reachOf(n) {
  if (!reaches.has(n)) {
    const table = new Float32Array(n * 8);
    for (let p = 0; p < n; p += 1) for (let cell = 0; cell < 8; cell += 1) table[p * 8 + cell] = bell(((p + 0.5) / n) * 9 - 1 - cell); // half a pixel of margin all round
    reaches.set(n, table);
  }
  return reaches.get(n);
}

/** The same digit with its edges smoothed for display, so it reads as handwriting at any size. */
export function inkShape(pixels, colour, n = 96) {
  const canvas = document.createElement('canvas'); canvas.width = canvas.height = n;
  const c = canvas.getContext('2d'), v = parseInt(colour.slice(1), 16), image = c.createImageData(n, n), { data } = image, reach = reachOf(n);
  const row = new Float32Array(8);
  for (let py = 0, at = 0; py < n; py += 1) {
    for (let x = 0; x < 8; x += 1) { let sum = 0; for (let y = 0; y < 8; y += 1) sum += pixels[y * 8 + x] * reach[py * 8 + y]; row[x] = sum; } // first downwards, then across
    for (let px = 0; px < n; px += 1, at += 4) {
      let sum = 0;
      for (let x = 0; x < 8; x += 1) sum += row[x] * reach[px * 8 + x];
      const t = Math.max(0, Math.min(1, (sum - 0.4) / Math.max(0.05, 9 / n)));
      data[at] = v >> 16; data[at + 1] = (v >> 8) & 255; data[at + 2] = v & 255; data[at + 3] = Math.round(255 * t * t * (3 - 2 * t));
    }
  }
  c.putImageData(image, 0, 0);
  return canvas;
}
