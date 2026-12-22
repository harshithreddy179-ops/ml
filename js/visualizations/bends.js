// A network with one input is a line with bends, one for every neuron. Bend it by hand, or let gradient descent do it.
import { h, s, add, toast, plural } from '../dom.js';
import { labMilestone } from '../progress.js';
import { fromBends, bent, bendLearner } from '../algorithms/network.js';
import { scope, segmented, readouts, board, handle, layout, button, linear, axes, ticks, num, rush } from './kit.js';

const TARGETS = { hill: ['Hill', (x) => 1.5 + 7 * Math.exp(-(((x - 5) / 1.9) ** 2))], wave: ['Wave', (x) => 5 + 3 * Math.sin(x * 0.95)], stairs: ['Step', (x) => 2 + 6 / (1 + Math.exp(-3 * (x - 5)))], valley: ['Two levels', (x) => (x < 3 ? 8 - 1.6 * x : x < 7 ? 3.2 : 3.2 + 1.5 * (x - 7))] };
const GRID = Array.from({ length: 61 }, (_, i) => i / 6), clamp = (v, a, b) => Math.min(b, Math.max(a, v)), START = (n) => Array.from({ length: n + 2 }, (_, i) => [(10 * i) / (n + 1), 5]);
export const gapOf = (points, target) => { const net = fromBends(points); return Math.sqrt(GRID.reduce((t, x) => t + (bent(net, x) - target(x)) ** 2, 0) / GRID.length); };

export default function bends({ target = 'hill', neurons = 3 } = {}) {
  const sc = scope(); let kind = target, points = START(neurons), straight = false, learn = null, count = 0, taught = false;
  const goal = () => TARGETS[kind][1];
  const place = (i, x, y) => { stop(); taught = false; const last = points.length - 1; points[i] = [i === 0 ? 0 : i === last ? 10 : clamp(x, points[i - 1][0] + 0.15, points[i + 1][0] - 0.15), clamp(y, -1, 11)]; draw(true); };
  const grips = Array.from({ length: 10 }, (_, i) => handle(sc, { label: 'Bend', cls: 'v-a', move: (x, y) => place(i, sx.invert(x), sy.invert(y)), nudge: (dx, dy) => place(i, points[i][0] + dx * 0.1, points[i][1] + dy * 0.1) }));
  let sx = linear(0, 10, 0, 1), sy = sx;
  const main = board(sc, { label: 'The target and the line that the network draws', height: 330, over: grips.map((g) => g.node), draw(layer, w, hgt) {
    const pad = { l: 34, r: 14, t: 26, b: 42 }; sx = linear(0, 10, pad.l, w - pad.r); sy = linear(-1, 11, hgt - pad.b, pad.t); const net = fromBends(points);
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [0, 2.5, 5, 7.5, 10], yTicks: [0, 5, 10], xLabel: 'Input x', yLabel: 'Output' }), s('path', { class: 'line-truth', d: GRID.map((x, i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)} ${sy(goal()(x)).toFixed(1)}`).join('') }),
      GRID.filter((_, i) => i % 3 === 0).map((x) => s('line', { class: 'residual', x1: sx(x), x2: sx(x), y1: sy(goal()(x)), y2: sy(bent(net, x)) })), s('path', { class: 'line-a', d: points.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)} ${sy(p[1]).toFixed(1)}`).join('') })]);
    grips.forEach((g, i) => { const p = points[i]; g.node.style.display = p ? '' : 'none'; if (p) { const end = i === 0 || i === points.length - 1; g.node.classList.toggle('v-b', !end); g.put(sx(p[0]), sy(p[1]), end ? `${i ? 'Right' : 'Left'} end, height ${num(p[1], 1)}` : `Neuron ${i} bends the line at ${num(p[0], 1)}, height ${num(p[1], 1)}. Arrow keys move it.`); } });
  } });
  grips.forEach((g) => g.wire(main.box));
  const parts = board(sc, { label: 'What each neuron adds', height: 210, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 34, r: 14, t: 26, b: 42 }, net = fromBends(points), x = linear(0, 10, pad.l, w - pad.r), lines = net.neurons.map((n) => (straight ? [[0, 0], [10, 0]] : [[0, 0], [n.at, 0], [10, n.bend * (10 - n.at)]])), top = Math.max(5, ...lines.flat().map((p) => Math.abs(p[1])), Math.abs(net.slope * 10)) * 1.08, y = linear(-top, top, hgt - pad.b, pad.t), path = (l) => l.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join('');
    add(layer, [axes({ x, y, w, hgt, pad, xTicks: [0, 2.5, 5, 7.5, 10], yTicks: ticks(-top, top, 3), xLabel: 'Input x', yLabel: 'Added to the output' }), s('path', { class: 'line-truth', d: path([[0, 0], [10, net.slope * 10]]) }), lines.map((l, i) => [s('path', { class: 'line-b', d: path(l) }), !straight && s('circle', { class: 'mark g5', cx: x(net.neurons[i].at), cy: y(0), r: 4.5 })])]);
  } });
  const reads = readouts({ gap: ['Typical gap to the target', 'lead'], n: ['Neurons'], size: ['Numbers to learn'] }), say = h('p', { class: 'status', role: 'status' }), list = h('p', { class: 'formula-line wrap mono' });
  function draw(byHand) {
    const net = fromBends(points), gap = gapOf(points, goal()), n = net.neurons.length; main.redraw(); parts.redraw(); reads.set({ gap: num(gap), n: String(n), size: String(2 + 2 * n) });
    list.textContent = `y = ${num(net.start, 1)} ${net.slope < 0 ? '−' : '+'} ${num(Math.abs(net.slope), 1)}·x${straight ? '' : net.neurons.map((q) => ` ${q.bend < 0 ? '−' : '+'} ${num(Math.abs(q.bend), 1)}·ReLU(x − ${num(q.at, 1)})`).join('')}`;
    if (runner.running) return;
    say.textContent = straight ? 'Without an activation function every neuron adds a straight line, and straight lines add up to a straight line. More neurons change nothing.' : gap < 0.3 ? `Close enough: ${plural(n, 'bend')}, and the line follows the target.` : byHand ? 'Each orange handle is one neuron. Where it sits decides where the line bends; the change of slope is its weight.' : 'Drag the orange handles, or let it learn.';
    if (byHand && !taught && !straight && gap < 0.35 && n <= 5 && labMilestone('bends:fit')) toast('Bent into shape', 'You set the weights of a small neural network by hand.');
  }
  function tick() {
    let net; for (let k = 0; k < (count > 60 ? 3 : 1); k += 1) { net = learn(); count += 1; }
    points = [0, ...net.neurons.map((q) => q.at), 10].map((x) => [x, bent(net, x)]);
    if (count > 1200) { stop(); draw(); return false; } draw(); return true;
  }
  const run = button('Let it learn', () => (runner.running ? (stop(), draw()) : go()), 'primary'), runner = sc.loop(main.box, tick);
  function go() { taught = true; count = 0; if (points.every((p) => p[1] === points[0][1])) points = points.map(([x], i) => [x, 5 + (i % 2 ? 0.6 : -0.6)]); learn = bendLearner(points, goal(), GRID, { straight }); run.textContent = 'Pause'; say.textContent = 'Learning: every step moves the bends a little towards a smaller gap.'; if (!rush(tick, 1000)) runner.start(); }
  function stop() { runner.stop(); run.textContent = 'Let it learn'; }
  const resize = (d) => { const n = clamp(points.length - 2 + d, 1, 8); stop(); points = START(n); draw(); };
  const curves = segmented({ label: 'Target', show: true, options: Object.entries(TARGETS).map(([k, v]) => [k, v[0]]), value: kind, onchange: (v) => { stop(); kind = v; draw(); } });
  const act = segmented({ label: 'Activation function', show: true, options: [['relu', 'ReLU'], ['none', 'None']], value: 'relu', onchange: (v) => { stop(); straight = v === 'none'; if (straight) { const a = points[0][1], b = points.at(-1)[1]; points = points.map(([x]) => [x, a + ((b - a) * x) / 10]); } draw(); } });
  draw();
  return { el: layout([main.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— the network'), h('span', {}, '- - the target')), parts.box, h('p', { class: 'key' }, h('span', { class: 'k1' }, '— what one neuron adds: nothing, until its bend'), h('span', {}, '- - the straight part'))], reads.el, say, curves.el, act.el, h('div', { class: 'btn-row' }, run, button('More neurons', () => resize(1)), button('Fewer', () => resize(-1))), list), destroy: sc.destroy };
}
