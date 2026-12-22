// Gradient descent on a curve you can see all of. The machine cannot: it only reads height and slope at one spot.
import { h, s, add, toast } from '../dom.js';
import { term } from '../terms.js';
import { labMilestone } from '../progress.js';
import { CURVES, descend } from '../algorithms/gradient-descent.js';
import { scope, slider, segmented, readouts, button, draggable, ARROWS, linear, axes, num, rush } from './kit.js';

export default function descent({ curve: first = 'bowl' } = {}) {
  const sc = scope();
  let kind = first, curve = CURVES[kind], x = curve.start, rate = curve.rate, trail = [], wait = 0, w = 0, hgt = 0;
  const PAD = { l: 34, r: 14, t: 26, b: 38 };
  const back = s('g');
  const ball = s('g', { class: 'theta', role: 'slider', tabindex: 0, 'aria-label': 'Position on the curve', 'aria-valuemin': -4, 'aria-valuemax': 4 }, s('circle', { class: 'hit', r: 24 }), s('circle', { class: 'core', r: 9 }));
  const svg = s('svg', { class: 'plot', role: 'group', 'aria-label': 'A curve with a ball resting on it' }, back, ball);
  const box = h('div', { class: 'plot-box curve-box' }, svg);
  const status = h('p', { class: 'status', role: 'status' });
  const work = h('p', { class: 'work num' });
  const reads = readouts({ x: ['Position x'], f: ['Height (loss)'], slope: [term('derivative', 'Slope here')], steps: ['Steps taken'] });
  const rateSlider = slider({ label: 'Learning rate', min: 0.01, max: 2.4, log: true, value: rate, format: (v) => v.toFixed(2), oninput: (v) => { rate = v; draw(); } });
  const run = button('Roll', () => (loop.running ? stop() : begin()), 'primary');
  const say = (text) => { status.textContent = text; };
  const HELP = {
    bowl: 'One valley. Try a learning rate of 1.9, then 2.1. Something changes at exactly 2.',
    valleys: 'Two valleys, one deeper. Which one you reach depends on where you start.',
    plateau: 'Nearly flat on the left. Where the slope is almost zero, so are the steps.',
  };
  const sets = segmented({ label: 'Curve', value: kind, options: Object.entries(CURVES).map(([id, c]) => [id, c.name]), onchange: (id) => { kind = id; curve = CURVES[id]; rate = curve.rate; rateSlider.set(rate); reset(); } });
  const el = h('div', { class: 'descent' }, h('div', { class: 'cell' }, box, work),
    h('div', { class: 'side' }, reads.el, status, h('div', { class: 'btn-row' }, run, button('One step', () => { stop(); tick(); }), button('Reset', () => reset(), 'quiet')), rateSlider.el, sets.el));

  function reset() { loop.stop(); run.textContent = 'Roll'; x = curve.start; trail = []; say(HELP[kind]); draw(); }
  function place(next) { stop(); x = Math.max(-4, Math.min(4, next)); trail = []; draw(); }
  function tick() {
    trail.push(x);
    const slope = curve.d(x);
    x = descend(curve, x, rate);
    let more = true;
    if (!Number.isFinite(x) || Math.abs(x) > 40) {
      say(`It escaped after ${trail.length} steps. Every step landed further up the far side than the last. Lower the learning rate.`);
      x = Math.sign(x || 1) * 4; more = false;
    } else if (Math.abs(curve.d(x)) < 0.004) {
      more = false;
      const flat = kind === 'plateau' && Math.abs(x - 1.2) > 1;
      if (flat) say(`Stopped after ${trail.length} steps on nearly level ground, far from the bottom. A tiny slope does not mean you have arrived.`);
      else if (kind === 'valleys' && x > 0) {
        say(`Settled after ${trail.length} steps in the shallower valley. From here every direction is uphill, so it cannot know a deeper one exists.`);
        if (labMilestone('descent:trapped')) toast('Stuck in the wrong valley', 'You found a local minimum.');
      } else say(`Settled after ${trail.length} steps. The slope is almost zero.`);
    } else if (trail.length >= 400) { say('Still moving after 400 steps. It is either crawling or bouncing.'); more = false; } else if (trail.length === 1 || Math.abs(slope) > 0) say(slope > 0 ? 'The ground rises to the right, so it steps left.' : 'The ground rises to the left, so it steps right.');
    if (!more) run.textContent = 'Roll';
    draw();
    return more;
  }
  const loop = sc.loop(el, () => { wait += 1; return wait % (trail.length < 12 ? 16 : 5) ? true : tick(); });
  function begin() { run.textContent = 'Pause'; if (!rush(tick, 400)) loop.start(); }
  function stop() { loop.stop(); run.textContent = 'Roll'; }

  let sx = linear(-4, 4, 0, 1), sy = linear(0, 9, 1, 0);
  draggable(sc, ball, box, { move: (px) => place(sx.invert(px)) });
  sc.on(ball, 'keydown', (e) => { const d = ARROWS[e.key]; if (d) { e.preventDefault(); place(x + (d[0] || d[1]) * (e.shiftKey ? 0.5 : 0.1)); } });

  function draw() {
    const slope = curve.d(x), height = curve.f(x), next = descend(curve, x, rate);
    reads.set({ x: num(x), f: num(height), slope: num(slope), steps: String(trail.length) });
    work.textContent = `next x = ${num(x)} − ${rate.toFixed(2)} × ${slope < 0 ? `(${num(slope)})` : num(slope)} = ${num(next)}`;
    ball.setAttribute('aria-valuenow', x.toFixed(2));
    ball.setAttribute('aria-valuetext', `x ${num(x)}, height ${num(height)}, slope ${num(slope)}`);
    if (!w) return;
    svg.setAttribute('viewBox', `0 0 ${w} ${hgt}`);
    sx = linear(-4, 4, PAD.l, w - PAD.r); sy = linear(0, curve.top, hgt - PAD.b, PAD.t);
    let d = '';
    for (let i = 0; i <= 160; i += 1) { const v = -4 + i / 20; d += `${i ? 'L' : 'M'}${sx(v).toFixed(1)} ${sy(curve.f(v)).toFixed(1)}`; }
    const reach = 1.1 / Math.hypot(1, slope * 0.6);
    const seen = trail.slice(-60).filter((v) => Math.abs(v) <= 4);
    back.replaceChildren();
    add(back, [
      axes({ x: sx, y: sy, w, hgt, pad: PAD, xTicks: [-4, -2, 0, 2, 4], yTicks: [0, 3, 6, 9], xLabel: 'Parameter x', yLabel: 'Loss' }),
      s('path', { class: 'ground', d: `${d}L${sx(4)} ${sy(0)}L${sx(-4)} ${sy(0)}Z` }), s('path', { class: 'curve', d }),
      s('line', { class: 'tangent', x1: sx(x - reach), y1: sy(height - reach * slope), x2: sx(x + reach), y2: sy(height + reach * slope) }),
      seen.map((v, i) => s('circle', { class: 'was', cx: sx(v), cy: sy(curve.f(v)), r: 4, opacity: 0.25 + (0.75 * (i + 1)) / seen.length })),
      Math.abs(next) <= 4 && Math.abs(next - x) > 0.05 && s('g', { class: 'next' }, s('path', { d: `M${sx(x)} ${sy(height)}Q${(sx(x) + sx(next)) / 2} ${Math.min(sy(height), sy(curve.f(next))) - 34} ${sx(next)} ${sy(curve.f(next)) - 7}` }), s('circle', { cx: sx(next), cy: sy(curve.f(next)), r: 6 })),
    ]);
    ball.setAttribute('transform', `translate(${sx(x)} ${sy(height)})`);
  }
  reset();
  sc.sized(box, (a, b) => { w = a; hgt = b; draw(); });
  return { el, destroy: sc.destroy };
}
