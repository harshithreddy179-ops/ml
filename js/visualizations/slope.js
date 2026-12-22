// A line through two points on a curve. Bring the points together and it becomes the slope at one point.
import { h, s, add } from '../dom.js';
import { scope, readouts, segmented, slider, board, handle, layout, linear, axes, num } from './kit.js';

export const FUNCTIONS = {
  square: { name: 'x²', f: (x) => x * x, d: (x) => 2 * x, x: [-3, 3], y: [-1, 9], rule: '2x' },
  cube: { name: 'x³ − 3x', f: (x) => x ** 3 - 3 * x, d: (x) => 3 * x * x - 3, x: [-2.5, 2.5], y: [-6, 6], rule: '3x² − 3' },
  sine: { name: 'sin x', f: Math.sin, d: Math.cos, x: [-4, 4], y: [-1.6, 1.6], rule: 'cos x' },
  exp: { name: 'eˣ', f: Math.exp, d: Math.exp, x: [-3, 2.2], y: [-1, 9], rule: 'eˣ' },
  relu: { name: 'max(0, x)', f: (x) => Math.max(0, x), d: (x) => (x > 0 ? 1 : x < 0 ? 0 : NaN), x: [-3, 3], y: [-1, 3], rule: '0 or 1' },
};
export default function slope({ fn = 'square' } = {}) {
  const sc = scope();
  let kind = fn, c = FUNCTIONS[kind], x = 1, step = 1, sx = linear(-3, 3, 0, 1), sy = sx;
  const grip = handle(sc, { label: 'Point on the curve', move: (px) => put(sx.invert(px)), nudge: (dx, dy) => put(x + (dx || dy) * 0.1) });
  const put = (v) => { x = Math.round(Math.max(c.x[0], Math.min(c.x[1], v)) * 20) / 20; draw(); };
  const PAD = { l: 34, r: 14, t: 26, b: 38 };
  const chart = board(sc, { label: 'A curve, a point on it, and a line through two points', height: 380, over: [grip.node], draw(layer, w, hgt) {
    sx = linear(c.x[0], c.x[1], PAD.l, w - PAD.r); sy = linear(c.y[0], c.y[1], hgt - PAD.b, PAD.t);
    let path = ''; for (let i = 0; i <= 200; i += 1) { const v = c.x[0] + ((c.x[1] - c.x[0]) * i) / 200; path += `${i ? 'L' : 'M'}${sx(v).toFixed(1)} ${sy(c.f(v)).toFixed(1)}`; }
    const m = (c.f(x + step) - c.f(x)) / step, line = (v) => c.f(x) + m * (v - x), t = c.d(x);
    const id = 'slope-clip', span = (g) => ({ x1: sx(c.x[0]), y1: sy(g(c.x[0])), x2: sx(c.x[1]), y2: sy(g(c.x[1])) });
    add(layer, [s('clipPath', { id }, s('rect', { x: PAD.l, y: PAD.t, width: w - PAD.l - PAD.r, height: hgt - PAD.t - PAD.b })),
      axes({ x: sx, y: sy, w, hgt, pad: PAD, xTicks: [-4, -3, -2, -1, 0, 1, 2, 3, 4].filter((v) => v >= c.x[0] && v <= c.x[1]), yTicks: kind === 'sine' ? [-1, 0, 1] : [-6, -3, 0, 3, 6, 9].filter((v) => v >= c.y[0] && v <= c.y[1]), xLabel: 'x', yLabel: c.name }),
      s('g', { 'clip-path': `url(#${id})` }, s('path', { class: 'curve', d: path }), Number.isFinite(t) && s('line', { class: 'best-line', ...span((v) => c.f(x) + t * (v - x)) }), s('line', { class: 'tangent', ...span(line) }),
        s('path', { class: 'rise', d: `M${sx(x)} ${sy(c.f(x))}H${sx(x + step)}V${sy(c.f(x + step))}` }), s('circle', { class: 'p-dot', cx: sx(x + step), cy: sy(c.f(x + step)), r: 5 }))]);
    grip.put(sx(x), sy(c.f(x)), `Point at x = ${num(x)}. Arrow keys move it.`);
  } });
  grip.wire(chart.box);
  const reads = readouts({ m: ['Slope through both points', 'lead'], t: ['Exact slope at x'], x: ['x'], gap: ['Difference'] });
  const work = h('p', { class: 'work num' }), say = h('p', { class: 'status', role: 'status' });
  const hs = slider({ label: 'Gap h between the points', min: 0.001, max: 2, log: true, value: step, format: (v) => (v < 0.01 ? v.toFixed(4) : v.toFixed(2)), oninput: (v) => { step = v; draw(); } });
  function draw() {
    chart.redraw();
    const m = (c.f(x + step) - c.f(x)) / step, t = c.d(x);
    reads.set({ m: num(m, 3), t: num(t, 3), x: num(x), gap: num(Math.abs(m - t), 4) });
    work.textContent = `(f(${num(x + step, 3)}) − f(${num(x)})) / ${step < 0.01 ? step.toFixed(4) : step.toFixed(2)} = ${num(m, 3)}`;
    say.textContent = Number.isNaN(t) ? 'At the corner the slope from the left is 0 and from the right is 1. There is no single derivative here. Neural network libraries simply pick one of them.'
      : Math.abs(m - t) < 0.01 ? `The two lines have merged. The slope at this point is ${num(t)}. For ${c.name} the rule is ${c.rule}.` : 'The solid line passes through two points. Shrink the gap and it settles onto the dashed line, which touches at one point only.';
  }
  const pick = segmented({ label: 'Function', value: kind, options: Object.entries(FUNCTIONS).map(([k, v]) => [k, v.name]), onchange: (k) => { kind = k; c = FUNCTIONS[k]; put(Math.min(1, c.x[1])); } });
  draw();
  return { el: layout([chart.box, work], reads.el, say, hs.el, pick.el), destroy: sc.destroy };
}
