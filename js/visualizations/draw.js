// Draw a digit, see what the model sees, what it decides, and why. Then correct it and watch it learn.
import { h, announce, debounce, reducedMotion } from '../dom.js';
import { reader, loadReader } from '../reader.js';
import { predict, votes, learn, accuracy, fromStrokes } from '../algorithms/digits.js';
import { scope, button, css, fade } from './kit.js';
import { inkShape } from './boundary.js';

const REGIONS = ['top left', 'top', 'top right', 'left side', 'centre', 'right side', 'bottom left', 'bottom', 'bottom right'];
const pct = (v) => (v > 0.995 ? '>99%' : `${Math.round(v * 100)}%`);

/** Adds the 64 votes up into nine named regions, so the reason can be said in words. */
export function reasons(v) {
  const sums = Array(9).fill(0);
  v.forEach((x, i) => { const row = i >> 3, col = i & 7; sums[(row < 3 ? 0 : row < 5 ? 1 : 2) * 3 + (col < 3 ? 0 : col < 5 ? 1 : 2)] += x; });
  const order = sums.map((x, i) => [x, REGIONS[i]]).sort((a, b) => b[0] - a[0]);
  const best = order[0][0];
  return { pro: order.filter(([x]) => x > 0.15 && x > best * 0.45).slice(0, 2).map((r) => r[1]), con: order.filter(([x]) => x < -0.3).slice(-1).map((r) => r[1]) };
}

export default async function draw() {
  await loadReader();
  const sc = scope();
  let strokes = [], pen = false, queued = false, mode = 'votes', shown = null, teaching = 0;

  const tiny = document.createElement('canvas'); tiny.width = tiny.height = 32;
  const small = tiny.getContext('2d', { willReadFrequently: true });
  const line = (c, path) => { c.beginPath(); path.forEach((p, i) => (i ? c.lineTo(p.x, p.y) : c.moveTo(p.x, p.y))); if (path.length === 1) c.lineTo(path[0].x + 0.01, path[0].y); c.stroke(); };
  const bitmap = (paths, width) => {
    small.clearRect(0, 0, 32, 32); small.lineWidth = width; small.lineCap = small.lineJoin = 'round';
    paths.forEach((p) => line(small, p));
    const data = small.getImageData(0, 0, 32, 32).data;
    return Array.from({ length: 1024 }, (_, i) => data[i * 4 + 3] > 127);
  };

  const pad = h('canvas', { class: 'pad', role: 'img', 'aria-label': 'Drawing pad. Draw a digit from 0 to 9 with a finger, a pen or a mouse. If you use a keyboard, choose one of the examples below.' });
  const padBox = h('div', { class: 'pad-box' }, pad);
  const padHint = h('p', { class: 'pad-hint' }, 'Draw a digit here');
  padBox.append(padHint);
  const eye = h('canvas', { class: 'eye', role: 'img', 'aria-label': 'The digit as the model receives it, 8 by 8 pixels' });
  const eyeBox = h('div', { class: 'eye-box' }, eye);
  const answer = h('p', { class: 'answer', 'aria-hidden': 'true' });
  const sure = h('p', { class: 'sure' });
  const why = h('p', { class: 'why' });
  const bars = Array.from({ length: 10 }, (_, d) => { const fill = h('i'), text = h('span', { class: 'num' }); return { el: h('li', {}, h('b', {}, d), h('span', { class: 'lane' }, fill), text), fill, text }; });
  const status = h('p', { class: 'teach-note', role: 'status' });
  const teachers = h('div', { class: 'teach-keys', role: 'group', 'aria-label': 'Tell it the right answer' }, Array.from({ length: 10 }, (_, d) => h('button', { type: 'button', onclick: () => teach(d) }, d)));
  const forget = button('Undo what I taught it', () => { stopTeaching(); reader.set({ model: reader.original, taught: 0 }); status.textContent = 'Back to the original 650 numbers.'; }, 'quiet');
  const modes = h('div', { class: 'seg', role: 'group', 'aria-label': 'What to show' }, [['pixels', 'Pixels'], ['votes', 'Votes']].map(([id, text]) => h('button', { type: 'button', 'data-mode': id, onclick: () => { mode = id; glide(); } }, text)));

  const clearest = (d) => reader.images.filter((x, i) => reader.labels[i] === d).map((x) => [predict(reader.original, x).probabilities[d], x]).sort((a, b) => b[0] - a[0])[0][1];
  const missed = reader.images.findIndex((x, i) => predict(reader.original, x).digit !== reader.labels[i]);
  const picks = [[2, clearest(2)], [4, clearest(4)], [7, clearest(7)], [9, clearest(9)], [reader.labels[missed], reader.images[missed], true]];
  const examples = h('div', { class: 'examples' }, h('p', {}, 'Or use real handwriting:'), picks.map(([d, pixels, wrong]) => h('button', { type: 'button', 'aria-label': wrong ? `Example: ${/^8/.test(d) ? 'an' : 'a'} ${d} it gets wrong` : `Example: a handwritten ${d}`, title: wrong ? 'One it gets wrong' : null, class: wrong ? 'tricky' : null, onclick: () => { strokes = []; reader.set({ pixels, strokes: null }); } }, inkShape(pixels, '#0c1430'))));

  const el = h('div', { class: 'draw' },
    h('div', { class: 'draw-in' }, padBox, h('div', { class: 'btn-row' }, button('Clear', () => { strokes = []; reader.set({ pixels: null, strokes: null }); status.textContent = ''; pad.focus?.(); })), examples),
    h('div', { class: 'draw-eye' }, h('h3', {}, 'What it sees'), eyeBox, modes, h('p', { class: 'eye-key' })),
    h('div', { class: 'draw-out' }, h('h3', {}, 'What it says'), h('div', { class: 'verdict-row' }, answer, h('div', {}, sure, why)), h('ol', { class: 'bars', 'aria-label': 'Confidence for each digit' }, bars.map((b) => b.el)),
      h('div', { class: 'teach' }, h('p', {}, h('b', {}, 'Wrong? '), 'Tell it the right answer and it will learn from your drawing.'), teachers, status, forget)));
  const key = el.querySelector('.eye-key');

  /* ---- drawing ---- */
  let S = 0;
  const spot = (e) => { const r = pad.getBoundingClientRect(); return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height }; };
  sc.on(pad, 'pointerdown', (e) => {
    if (e.button) return;
    e.preventDefault(); stopTeaching();
    pad.setPointerCapture(e.pointerId);
    if (!reader.strokes) strokes = []; // the pad was showing an example
    pen = true; strokes.push([spot(e)]); queue();
  });
  sc.on(pad, 'pointermove', (e) => { if (!pen) return; const now = strokes[strokes.length - 1]; for (const q of e.getCoalescedEvents?.() || [e]) now.push(spot(q)); queue(); });
  const lift = () => { if (pen) { pen = false; queue(); speak(); } };
  sc.on(pad, 'pointerup', lift); sc.on(pad, 'pointercancel', lift);
  function queue() { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; reader.set({ strokes, pixels: fromStrokes(strokes, bitmap) }); }); }

  function paintPad() {
    if (!S) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    pad.width = pad.height = Math.round(S * dpr);
    const c = pad.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.strokeStyle = 'rgba(12, 20, 48, .09)'; c.lineWidth = 1; c.beginPath();
    for (let i = 1; i < 8; i += 1) { const p = Math.round((i * S) / 8) + 0.5; c.moveTo(p, 0); c.lineTo(p, S); c.moveTo(0, p); c.lineTo(S, p); }
    c.stroke();
    if (reader.strokes?.length) { c.lineWidth = S * 0.085; c.lineCap = c.lineJoin = 'round'; c.strokeStyle = '#0c1430'; reader.strokes.forEach((p) => line(c, p.map((q) => ({ x: q.x * S, y: q.y * S })))); }
    else if (reader.pixels) { c.imageSmoothingQuality = 'high'; const m = S * 0.12; c.drawImage(inkShape(reader.pixels, '#0c1430', 256), m, m, S - 2 * m, S - 2 * m); }
    padHint.hidden = Boolean(reader.pixels);
  }

  /* ---- the 8 by 8 view, gliding between ink and votes ---- */
  let E = 0;
  const target = () => {
    const out = reader.read();
    if (!out) return { ink: Array(64).fill(0), vote: Array(64).fill(0) };
    const second = out.probabilities.map((p, d) => [p, d]).filter(([, d]) => d !== out.digit).sort((a, b) => b[0] - a[0])[0][1];
    return { ink: Array.from(reader.pixels), vote: votes(reader.model, reader.pixels, out.digit, second), second };
  };
  let now = { ink: Array(64).fill(0), vote: Array(64).fill(0), mix: 1 }, goal = target();
  const gliding = sc.loop(eyeBox, () => {
    let far = 0;
    const go = (from, to) => { const d = to - from; far = Math.max(far, Math.abs(d)); return from + d * 0.24; };
    now = { ink: now.ink.map((v, i) => go(v, goal.ink[i])), vote: now.vote.map((v, i) => go(v, goal.vote[i])), mix: go(now.mix, mode === 'votes' ? 1 : 0) };
    paintEye();
    return far > 0.004;
  });
  function glide() {
    goal = target();
    modes.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
    if (reducedMotion()) { now = { ink: goal.ink, vote: goal.vote, mix: mode === 'votes' ? 1 : 0 }; paintEye(); } else gliding.start();
    const out = reader.read();
    key.replaceChildren(...(!out ? ['Your drawing, shrunk to 64 numbers.'] : mode === 'pixels' ? ['The whole drawing, shrunk to 64 numbers. This is everything it gets.'] : [h('i', { class: 'dot-a' }), ` ink that argues for ${out.digit}  `, h('i', { class: 'dot-b' }), ` ink that argues for ${goal.second}`]));
  }
  function paintEye() {
    if (!E) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    if (eye.width !== Math.round(E * dpr)) eye.width = eye.height = Math.round(E * dpr);
    const c = eye.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, E, E);
    const cell = E / 8, most = Math.max(0.6, ...now.vote.map(Math.abs));
    for (let i = 0; i < 64; i += 1) {
      const x = (i & 7) * cell, y = (i >> 3) * cell, ink = now.ink[i], v = now.vote[i] / most;
      c.fillStyle = 'rgba(255,255,255,.1)'; c.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      c.fillStyle = `rgba(255,255,255,${(ink * (1 - now.mix)).toFixed(3)})`; c.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      const side = (cell - 2) * Math.sqrt(Math.abs(v)) * now.mix;
      if (side > 0.5) {
        c.fillStyle = v > 0 ? '#ffffff' : '#ffb35c';
        c.fillRect(x + (cell - side) / 2, y + (cell - side) / 2, side, side);
      }
    }
  }

  /* ---- the answer ---- */
  function show() {
    const out = reader.read();
    el.classList.toggle('blank', !out);
    bars.forEach((b, d) => { const p = out ? out.probabilities[d] : 0; b.fill.style.transform = `scaleX(${p.toFixed(4)})`; b.text.textContent = out ? pct(p) : ''; b.el.classList.toggle('top', Boolean(out) && d === out.digit); });
    teachers.querySelectorAll('button').forEach((b) => { b.disabled = !out; });
    forget.hidden = !reader.taught;
    if (!out) { answer.textContent = '?'; sure.textContent = 'Waiting for a digit'; why.textContent = 'Draw anything from 0 to 9. The answer changes while you draw.'; shown = null; return; }
    if (shown !== out.digit) { answer.textContent = out.digit; answer.classList.remove('bounce'); void answer.offsetWidth; answer.classList.add('bounce'); shown = out.digit; }
    sure.textContent = out.confidence < 0.55 ? `${pct(out.confidence)} sure. That is a guess.` : `${pct(out.confidence)} sure`;
    const second = goal.second ?? target().second, r = reasons(votes(reader.model, reader.pixels, out.digit, second));
    why.textContent = `${r.pro.length ? `Mostly because of the ink at the ${r.pro.join(' and the ')}.` : 'No single area decided it.'} Its second choice was ${second}${r.con.length ? `, because of the ${r.con[0]}` : ''}.`;
  }
  const speak = debounce(() => { const out = reader.read(); announce(out ? `It says ${out.digit}, ${pct(out.confidence)} sure. ${why.textContent}` : 'The pad is empty'); }, 700);

  /* ---- learning from a correction ---- */
  function stopTeaching() { teaching = 0; }
  function teach(truth) {
    if (!reader.pixels) return;
    const before = accuracy(reader.model, reader.images, reader.labels);
    const mine = ++teaching + Math.random();
    teaching = mine;
    let steps = 0;
    const once = () => {
      if (teaching !== mine) return;
      steps += 1;
      reader.set({ model: learn(reader.model, reader.pixels, truth, 0.12), taught: reader.taught + 1 });
      const out = reader.read();
      if ((out.digit !== truth || out.confidence < 0.8) && steps < 60) { if (reducedMotion()) once(); else requestAnimationFrame(() => requestAnimationFrame(once)); return; }
      const after = accuracy(reader.model, reader.images, reader.labels);
      status.textContent = `${steps} small ${steps === 1 ? 'step' : 'steps'} of gradient descent, and it now says ${out.digit}. On ${reader.images.length} digits it has never seen: ${(before * 100).toFixed(1)}% right before, ${(after * 100).toFixed(1)}% after.${after < before ? ' Learning one example hard can cost it others.' : ''}`;
      teaching = 0;
    };
    status.textContent = 'Learning…';
    once();
  }

  const refresh = (patch) => { if (!patch || 'pixels' in patch || 'strokes' in patch) paintPad(); glide(); show(); };
  sc.add(reader.listen(refresh));
  sc.sized(padBox, (w) => { S = w; paintPad(); });
  sc.sized(eyeBox, (w) => { E = w; paintEye(); });
  refresh();
  return { el, destroy() { stopTeaching(); sc.destroy(); } };
}
