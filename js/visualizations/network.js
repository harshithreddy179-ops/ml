// The neural network laboratory. Every neuron shows the picture it has learned; everything is trained here, in the page.
import { h, s, add, swap, plural, toast, announce } from '../dom.js';
import { labMilestone } from '../progress.js';
import { shapePoints, spiralPoints } from '../algorithms/datasets.js';
import { network, forward, step, score, size, ACTIVATIONS } from '../algorithms/network.js';
import { scope, slider, segmented, checkbox, readouts, board, button, linear, axes, css, num, rush } from './kit.js';
import { plane, glyph, twoSided } from './plane.js';
import { wire } from './wires.js';

const DATA = { moons: 'Crescents', rings: 'Rings', corners: 'Corners', spiral: 'Spiral' }, GRID = 22, CELL = 44, inward = (v) => (v - 5) / 2.5;
export const examples = (kind, seed, count) => (kind === 'spiral' ? spiralPoints(seed, count) : shapePoints(kind, seed, count));
export const asRows = (points) => points.map((p) => [[inward(p.x), inward(p.y)], p.label]);
const SPOTS = Array.from({ length: GRID * GRID }, (_, i) => [inward(((i % GRID) + 0.5) / GRID * 10), inward(10 - ((Math.floor(i / GRID) + 0.5) / GRID) * 10)]);

export default function lab({ data = 'moons', layers = 2, neurons = 4, act = 'tanh', compact = false } = {}) {
  const sc = scope(); let kind = data, deep = layers, wide = neurons, bend = act, rate = 0.03, seed = 3, net, points, train, test, chosen = null, off = null, history = [], cells = [], wires = [], every = 1;
  const map = h('div', { class: 'net-map' }), lines = s('svg', { class: 'net-wires', 'aria-hidden': 'true' }), title = h('p', { class: 'lab-name' });
  map.append(lines);

  /* ---- the network as a picture ---- */
  function build() {
    lines.replaceChildren(); map.querySelectorAll('button').forEach((b) => b.remove()); cells = []; wires = [];
    const tall = Math.max(...net.sizes, 2) * 50 + 16; map.style.height = `${tall}px`;
    net.sizes.forEach((n, l) => cells.push(Array.from({ length: n }, (_, j) => {
      const last = l === net.sizes.length - 1, name = l === 0 ? `Input ${j + 1}` : last ? 'Output' : `Layer ${l}, neuron ${j + 1}`, canvas = h('canvas', { width: GRID, height: GRID });
      const node = h('button', { type: 'button', class: 'net-cell', 'aria-label': `${name}. Look inside`, title: name, onclick: () => { chosen = last ? null : [l, j]; off = null; show(); } }, canvas); map.append(node); return { node, canvas, ink: canvas.getContext('2d'), name };
    })));
    place();
  }
  function place() {
    const w = map.clientWidth, tall = map.clientHeight; if (!w || !cells.length) return;
    lines.setAttribute('viewBox', `0 0 ${w} ${tall}`); lines.replaceChildren(); const X = (l) => 24 + (l * (w - 48)) / (cells.length - 1), Y = (l, j) => tall / 2 + (j - (cells[l].length - 1) / 2) * 50;
    cells.forEach((col, l) => col.forEach((c, j) => { c.node.style.left = `${X(l) - CELL / 2}px`; c.node.style.top = `${Y(l, j) - CELL / 2}px`; }));
    wires = net.W.map((W, l) => Array.from(W, (v, i) => { const from = i % net.sizes[l], to = Math.floor(i / net.sizes[l]), p = wire(X(l) + CELL / 2, Y(l, from), X(l + 1) - CELL / 2, Y(l + 1, to), v, 1.5, '', false); lines.append(p); return p; }));
  }
  sc.sized(map, place); sc.on(document, 'themechange', () => show());
  function paintCells() {
    const seen = net.sizes.map((n) => Array.from({ length: n }, () => new Float32Array(GRID * GRID)));
    SPOTS.forEach((x, g) => { forward(net, x, off); net.A.forEach((a, l) => { for (let j = 0; j < a.length; j += 1) seen[l][j][g] = l === net.A.length - 1 ? 2 * a[j] - 1 : a[j]; }); });
    const rgb = (name) => { const v = parseInt(css(map, name).slice(1), 16); return [v >> 16, (v >> 8) & 255, v & 255]; }, no = rgb('--cobalt'), yes = rgb('--amber');
    cells.forEach((col, l) => col.forEach((c, j) => {
      const v = seen[l][j], top = l === net.A.length - 1 ? 1 : v.reduce((a, b) => Math.max(a, Math.abs(b)), 1e-6), image = c.ink.createImageData(GRID, GRID);
      for (let g = 0; g < v.length; g += 1) image.data.set([...(v[g] > 0 ? yes : no), Math.min(255, (Math.abs(v[g]) / top) * 235)], g * 4);
      c.ink.putImageData(image, 0, 0); const mine = chosen ? chosen[0] === l && chosen[1] === j : l === cells.length - 1;
      c.node.setAttribute('aria-pressed', String(mine)); c.node.classList.toggle('silent', Boolean(off && off[0] === l && off[1] === j));
    }));
    wires.forEach((group, l) => group.forEach((p, i) => { const v = net.W[l][i], from = i % net.sizes[l]; p.setAttribute('stroke-width', Math.min(7, Math.max(0.5, Math.abs(v) * 1.5)).toFixed(2)); p.setAttribute('class', `wire ${v > 0 ? 'pos' : 'neg'} ${off && off[0] === l && off[1] === from ? 'idle' : ''}`); }));
  }

  /* ---- the large view ---- */
  const field = plane(sc, { label: 'The data, and what the network or the chosen neuron says at every place', height: compact ? 320 : 400, names: ['First input', 'Second input'], cell: 8, ground: () => {
    if (!chosen || off) { const quiet = off; return twoSided((x, y) => forward(net, [inward(x), inward(y)], quiet)); }
    const [l, j] = chosen; let top = 1e-6; for (const x of SPOTS) { forward(net, x); top = Math.max(top, Math.abs(net.A[l][j])); }
    return (x, y) => { forward(net, [inward(x), inward(y)]); const v = net.A[l][j]; return [v > 0 ? 1 : 0, Math.abs(v) / top]; };
  }, draw: (sx, sy) => points.map((p) => glyph(p.label, sx(p.x), sy(p.y), 3.6)) });
  const curve = board(sc, { label: 'Loss while training, on the training points and on new points', height: 170, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 40, r: 10, t: 26, b: 40 }, last = Math.max(20, history.at(-1)?.[0] || 0), top = Math.max(0.8, ...history.slice(0, 3).map((q) => q[1])), sx = linear(0, last, pad.l, w - pad.r), sy = linear(0, top, hgt - pad.b, pad.t), path = (k) => history.map((q, i) => `${i ? 'L' : 'M'}${sx(q[0]).toFixed(1)} ${sy(Math.min(top, q[k])).toFixed(1)}`).join('');
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [0, last / 2, last].map(Math.round), yTicks: [0, 0.4, 0.8], xLabel: 'Steps', yLabel: 'Loss' }), history.length > 1 && [s('path', { class: 'line-b', d: path(2) }), s('path', { class: 'line-a', d: path(1) })]]);
  } });
  const reads = readouts({ new: ['Right on new points', 'lead'], loss: ['Loss'], steps: ['Steps'], size: ['Numbers to learn'], cells: ['Hidden neurons'] }), say = h('p', { class: 'status', role: 'status' }), inside = h('div', { class: 'stack' });

  function record() { const a = score(net, train), b = score(net, test); history.push([net.steps, a.loss, b.loss]); if (history.length > 300) history = history.filter((_, i) => i % 2 === 0 || i === history.length - 1); return [a, b]; }
  function show(result) { paint(result); look(); }
  function paint(result) {
    const a = result?.[0] || score(net, train, off), b = result?.[1] || score(net, test, off); paintCells(); field.redraw(); curve.redraw();
    reads.set({ new: `${Math.round(100 * b.right)}%`, loss: num(a.loss, 3), steps: String(net.steps), size: String(size(net)), cells: String(deep * wide) });
    title.textContent = off ? 'The whole network, without this neuron' : chosen ? `${cells[chosen[0]][chosen[1]].name}: where it is switched on (amber) and off or negative (blue)` : 'The whole network: which class it would answer at each place';
    if (runner.running) return;
    say.textContent = off ? `Without this neuron the network is right on ${Math.round(100 * b.right)}% of the new points.` : chosen ? (chosen[0] === 0 ? 'An input. It simply grows from one side to the other.' : chosen[0] === 1 ? 'Neurons in the first layer can only make one straight cut each.' : 'Deeper neurons combine the cuts of the layer before, so their shapes can bend.')
      : bend === 'none' ? 'Without an activation function, all layers together are still one straight cut.' : !net.steps ? 'The weights are random, so the answers are, too. Press Train.' : b.right > 0.96 ? 'Solved. Now press a neuron in the picture to see which part of the work it does.' : b.right > 0.8 ? 'Getting there. Train on, or give it more neurons.' : 'Not solved yet. Train on, or press “New start”: some starting points are unlucky.';
  }
  function look() {
    if (!chosen || chosen[0] === 0) { swap(inside); return; }
    const box = checkbox('Switch this neuron off', Boolean(off), (v) => { off = v ? [...chosen] : null; paint(); if (v && labMilestone('network:off')) toast('Looked inside', 'You silenced a neuron and saw what it was good for.'); }); swap(inside, box.el);
  }

  /* ---- training ---- */
  function tick() {
    const pace = rushing ? 8 : 1 + Math.min(9, Math.floor(net.steps / 40)); // slow at first, so that the start can be followed
    for (let k = 0; k < pace; k += 1) step(net, train, { rate });
    const [a, b] = record(); every = (every + 1) % 2; if (every || rushing) show([a, b]);
    if (!Number.isFinite(a.loss)) { stop('The steps were too large and the numbers exploded. Choose a smaller learning rate.'); return false; }
    if (b.right >= 0.97 && a.loss < 0.06) { finish(b); return false; }
    if (net.steps >= 6000) { stop(); return false; }
    return true;
  }
  let rushing = false;
  function finish(b) {
    stop(); announce(`Solved: ${Math.round(100 * b.right)}% of new points are right.`);
    if (kind === 'spiral' && labMilestone('network:spiral')) toast('Unwound', 'Your network separated the two arms of the spiral.');
    else if (kind === 'moons' && deep * wide <= 3 && labMilestone('network:few')) toast('Small and sufficient', 'Three neurons or fewer were enough for the crescents.');
  }
  const run = button('Train', () => (runner.running ? stop() : start()), 'primary'), runner = sc.loop(map, tick);
  function start() { off = null; run.textContent = 'Pause'; say.textContent = 'Training. The wires grow and shrink, and each neuron finds its own picture.'; rushing = true; if (!rush(tick, 800)) { rushing = false; runner.start(); } else { rushing = false; stop(); } }
  function stop(text) { runner.stop(); run.textContent = net.steps ? 'Train on' : 'Train'; show(); if (text) say.textContent = text; }
  function reset(fresh) { runner.stop(); if (fresh !== false) { points = examples(kind, 5, 160); train = asRows(points); test = asRows(examples(kind, 77, 300)); } net = network([2, ...Array(deep).fill(wide), 1], { act: bend, seed }); chosen = off = null; history = []; record(); run.textContent = 'Train'; build(); show(); }

  const pickData = segmented({ label: 'Data', show: true, options: Object.entries(DATA), value: kind, onchange: (v) => { kind = v; reset(); } });
  const pickAct = segmented({ label: 'Activation function', show: true, options: ['tanh', 'relu', 'sigmoid', 'none'].map((k) => [k, ACTIVATIONS[k][0]]), value: bend, onchange: (v) => { bend = v; reset(false); } });
  const layerDial = slider({ label: 'Hidden layers', min: 1, max: 3, step: 1, value: deep, format: (v) => plural(v, 'layer'), oninput: (v) => { deep = v; reset(false); } }), wideDial = slider({ label: 'Neurons in each layer', min: 1, max: 8, step: 1, value: wide, format: (v) => plural(v, 'neuron'), oninput: (v) => { wide = v; reset(false); } });
  const rateDial = slider({ label: 'Learning rate', min: 0.001, max: 1, log: true, value: rate, format: (v) => num(v, 3), oninput: (v) => { rate = v; } });
  reset();
  return { el: h('div', { class: `net-lab ${compact ? 'compact' : ''}` },
    h('div', { class: 'net-top' }, h('div', { class: 'cell' }, h('p', { class: 'lab-name' }, 'Inside the network'), map, h('p', { class: 'key' }, h('span', { class: 'k1' }, '— pushes towards ✕'), h('span', { class: 'k0' }, '— pushes towards ●'), h('span', {}, 'Thicker: larger weight'))), h('div', { class: 'net-run' }, h('div', { class: 'btn-row' }, run, button('New start', () => { seed += 1; reset(false); })), say, inside)),
    h('div', { class: 'net-main' }, h('div', { class: 'cell' }, title, field.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● one class'), h('span', { class: 'k1' }, '✕ the other')), curve.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— on the training points'), h('span', { class: 'k1' }, '— on 300 new points'))), h('div', { class: 'side' }, reads.el, pickData.el, layerDial.el, wideDial.el, pickAct.el, rateDial.el))), destroy: sc.destroy };
}
