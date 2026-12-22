// One digit travels through the model, scrubbed by scroll in both directions.
// Every square on screen is a real quantity: a pixel, or that pixel times one of the 640 learned weights.
import { h, reducedMotion } from '../dom.js';
import { reader, loadReader } from '../reader.js';
import { scope, css, fade } from './kit.js';
import { inkShape } from './boundary.js';

const STEPS = [
  ['It starts as ink', 'This is the digit from the pad above. Draw a different one and this whole scene changes with it.'],
  ['Ink becomes 64 numbers', 'The model never sees a picture. It gets a grid of 8 by 8 numbers, from 0 for blank to 1 for solid ink.'],
  ['Every number votes ten times', 'Each pixel is multiplied by a learned weight, once for every digit it might be. Blue votes for that digit, orange votes against.'],
  ['The votes pile up', 'For each digit, votes in favour stack upwards and votes against hang below. What is left when they cancel is the score. The grey block is a fixed head start each digit learned.'],
  ['Scores become confidence', 'A last formula, softmax, turns ten scores into ten shares that add up to 100%. The tallest is the answer.'],
];
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const ease = (t) => { const u = clamp(t); return u * u * u * (u * (6 * u - 15) + 10); };
const mix = (a, b, t) => a + (b - a) * t;

export default async function story() {
  await loadReader();
  const sc = scope();
  let W = 0, H = 0, at = 0, aim = 0, step = -1, scene = null;
  const canvas = h('canvas', { role: 'img', 'aria-label': 'The digit moving through the model, one stage at a time' });
  const stage = h('div', { class: 'story-stage' }, canvas);
  const title = h('h3'), text = h('p');
  const dots = STEPS.map(([name], i) => h('button', { type: 'button', 'aria-label': `Stage ${i + 1}: ${name}`, onclick: () => goTo(i) }));
  const pin = h('div', { class: 'story-pin' }, h('div', { class: 'story-text' }, h('h2', {}, 'What happened in there?'), h('div', { class: 'story-step', 'aria-live': 'polite' }, title, text), h('div', { class: 'story-dots' }, dots)), stage);
  const el = h('div', { class: 'story' }, pin);

  const room = () => el.offsetHeight - pin.offsetHeight;
  const goTo = (i) => { const top = el.getBoundingClientRect().top + scrollY; scrollTo({ top: top + (room() * (i + 0.02)) / (STEPS.length - 1 + 0.04), behavior: reducedMotion() ? 'auto' : 'smooth' }); };

  function prepare() {
    const pixels = reader.pixels || reader.images[0];
    const { weights, bias } = reader.model;
    const out = { ...(reader.read() || { scores: weights.map(() => 0), probabilities: weights.map(() => 0.1), digit: 0 }) };
    const cells = weights.map((row) => row.map((w, i) => w * pixels[i]));
    let high = 0, low = 0;
    const stacks = cells.map((v, d) => { // where every vote sits once stacked
      let up = Math.max(0, bias[d]), down = Math.min(0, bias[d]);
      const slabs = v.map((x) => { const from = x >= 0 ? up : down; if (x >= 0) up += x; else down += x; return [from, from + x]; });
      high = Math.max(high, up); low = Math.min(low, down);
      return slabs;
    });
    scene = { pixels, out, cells, stacks, high, low, most: Math.max(0.1, ...cells.flat().map(Math.abs)), ink: null };
  }

  function draw() {
    if (!W) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    const c = canvas.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    const ink = css(el, '--ink'), blue = css(el, '--cobalt'), orange = css(el, '--amber'), mute = css(el, '--ink-2'), lineColour = css(el, '--line-2');
    const { pixels, out, cells, stacks, high, low, most } = scene;
    const sans = css(el, '--sans'), mono = css(el, '--mono');
    const p = at * 4; // 0 to 4, one unit per stage
    const split = ease(p), fan = ease((p - 1.05) / 0.9), pile = ease((p - 2.05) / 0.85), net = ease((p - 2.95) / 0.3), share = ease((p - 3.25) / 0.6);

    const big = Math.min(W * 0.86, H * 0.86, 520), bx = (W - big) / 2, by = (H - big) / 2, cell = big / 8;
    if (split < 1) { // the soft original
      scene.ink ??= inkShape(pixels, ink, 320);
      c.globalAlpha = 1 - ease(split * 1.6); c.imageSmoothingQuality = 'high'; c.drawImage(scene.ink, bx, by, big, big); c.globalAlpha = 1;
    }
    const gap = mix(0, cell * 0.12, split);
    if (fan < 1) {
      const alpha = 1 - ease((fan - 0.25) / 0.6);
      for (let i = 0; i < 64; i += 1) {
        const x = bx + (i & 7) * cell, y = by + (i >> 3) * cell, side = cell - gap;
        c.globalAlpha = split * alpha;
        c.strokeStyle = lineColour; c.lineWidth = 1; c.strokeRect(x + gap / 2 + 0.5, y + gap / 2 + 0.5, side - 1, side - 1);
        c.fillStyle = fade(ink, pixels[i]); c.fillRect(x + gap / 2, y + gap / 2, side, side);
        const show = ease((split - 0.45 - 0.3 * ((i >> 3) / 8)) / 0.25);
        if (show > 0 && cell > 26) {
          c.globalAlpha = show * alpha; c.font = `500 ${Math.min(15, cell * 0.33)}px ${mono}`; c.textAlign = 'center'; c.textBaseline = 'middle';
          c.fillStyle = pixels[i] > 0.5 ? css(el, '--paper') : mute; c.fillText(pixels[i] === 0 ? '0' : pixels[i] === 1 ? '1' : pixels[i].toFixed(2).slice(1), x + cell / 2, y + cell / 2 + 1);
        }
      }
      c.globalAlpha = 1;
    }
    if (fan <= 0) return;

    // Ten columns, one for each possible answer.
    const col = W / 10, foot = H - 40, mini = Math.min(W / 5 - 14, H / 2 - 64, 190), mc = mini / 8;
    const wide = col * 0.62, top = 44, span = foot - 26 - top, unit = span / (high - low), base = top + high * unit;
    const best = Math.max(...out.probabilities);
    for (let d = 0; d < 10; d += 1) {
      const cx = col * (d + 0.5), gcx = (W / 5) * ((d % 5) + 0.5), gx = gcx - mini / 2, gy = H * (d < 5 ? 0.25 : 0.75) - mini / 2 - 16;
      const chosen = d === out.digit;
      for (let i = 0; i < 64; i += 1) {
        const v = cells[d][i];
        if (Math.abs(v) < 0.004) continue;
        const wait = 0.35 * ((d * 7 + (i >> 3)) % 10) / 10, f = ease((fan - wait * 0.8) / (1 - 0.28)), g = ease((pile - 0.3 * (i / 64)) / 0.7);
        const sx = bx + (i & 7) * cell + gap / 2, sy = by + (i >> 3) * cell + gap / 2, ss = cell - gap;
        let x = mix(sx, gx + (i & 7) * mc, f), y = mix(sy, gy + (i >> 3) * mc, f), w = mix(ss, mc - 0.6, f), hgt = w;
        if (g > 0) { const [a, b] = stacks[d][i]; const y0 = base - Math.max(a, b) * unit; x = mix(x, cx - wide / 2, g); w = mix(w, wide, g); y = mix(y, y0, g); hgt = mix(hgt, Math.max(0.6, Math.abs(b - a) * unit), g); }
        c.globalAlpha = Math.min(1, f * 1.5) * mix(mix(0.25, 1, Math.min(1, (Math.abs(v) / most) * 1.8)), 0.92, g) * (1 - net * 0.86) * (1 - share);
        c.fillStyle = v > 0 ? blue : orange;
        c.fillRect(x, y, w, hgt);
      }
      const b0 = reader.model.bias[d], settle = ease((pile - 0.5) * 2);
      if (settle > 0) { c.globalAlpha = settle * (1 - net * 0.86) * (1 - share); c.fillStyle = mute; c.fillRect(cx - wide / 2, base - Math.max(0, b0) * unit, wide, Math.abs(b0) * unit); }
      c.globalAlpha = 1;
      if (net > 0) { // what survives the cancelling, then its share of 100%
        const score = out.scores[d], y0 = base - Math.max(0, score) * unit, h0 = Math.abs(score) * unit;
        const h1 = Math.max(2, out.probabilities[d] * span), y1 = foot - 26 - h1;
        c.globalAlpha = net * (share > 0 && !chosen ? mix(1, 0.45, share) : 1);
        c.fillStyle = score >= 0 || share > 0.5 ? blue : orange;
        c.fillRect(cx - wide / 2, mix(y0, y1, share), wide, mix(h0, h1, share));
        c.globalAlpha = 1;
      }
      const labels = ease((fan - 0.5) / 0.4);
      c.textAlign = 'center'; c.textBaseline = 'alphabetic'; c.globalAlpha = labels;
      const grow = chosen ? share : 0;
      c.fillStyle = grow > 0.5 ? css(el, '--cobalt-text') : ink; c.font = `700 ${mix(20, Math.min(34, col * 0.8), grow)}px ${sans}`; c.fillText(d, mix(gcx, cx, ease(pile * 1.3)), mix(gy + mini + 26, foot + 14, ease(pile * 1.3)));
      if (share > 0.4 && (chosen || (out.probabilities[d] > 0.02 && col > 44))) { c.globalAlpha = ease((share - 0.4) / 0.5); c.fillStyle = ink; c.font = `600 ${chosen ? 18 : 13}px ${sans}`; const q = out.probabilities[d]; c.fillText(q > 0.995 ? '>99%' : `${Math.round(q * 100)}%`, cx, foot - 26 - (q / best) * best * span - 9); }
      c.globalAlpha = 1;
    }
    if (pile > 0.5 && share < 1) { c.globalAlpha = ease((pile - 0.5) * 2) * (1 - share); c.strokeStyle = ink; c.lineWidth = 1.5; c.beginPath(); c.moveTo(0, base); c.lineTo(W, base); c.stroke(); c.globalAlpha = 1; }
  }

  function caption() {
    const i = Math.min(4, Math.round(aim * 4));
    if (i === step) return;
    step = i; [title.textContent, text.textContent] = STEPS[i];
    dots.forEach((d, j) => (j === i ? d.setAttribute('aria-current', 'step') : d.removeAttribute('aria-current')));
  }
  const follow = sc.loop(stage, () => { at += (aim - at) * 0.16; if (Math.abs(aim - at) < 0.0004) at = aim; draw(); return at !== aim; });
  function onScroll() {
    const r = room();
    if (r <= 0) return;
    const raw = clamp(-el.getBoundingClientRect().top / r) * 4;
    // Rest for a moment on every stage so it can be read, then move on.
    const n = Math.min(3, Math.floor(raw)); aim = (n + clamp((raw - n - 0.16) / 0.68)) / 4;
    caption();
    if (reducedMotion()) { const s = Math.round(aim * 4) / 4; if (s !== at) { at = s; draw(); } } else if (aim !== at) follow.start();
  }
  sc.on(window, 'scroll', onScroll, { passive: true });
  sc.add(reader.listen(() => { prepare(); draw(); }));
  sc.on(document, 'themechange', () => { scene.ink = null; });
  prepare(); caption();
  sc.sized(stage, (w, hgt) => { W = w; H = hgt; onScroll(); draw(); });
  return { el, destroy: sc.destroy };
}
