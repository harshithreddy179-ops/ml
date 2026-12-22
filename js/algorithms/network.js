// Small neural networks with plain loops: forward pass, backpropagation and Adam. They train in the page.
import { rng, gaussian } from './random.js';

/** Name, the function, and its slope written with the output of the function. */
export const ACTIVATIONS = {
  relu: ['ReLU', (z) => (z > 0 ? z : 0), (a) => (a > 0 ? 1 : 0)],
  tanh: ['Tanh', (z) => Math.tanh(z), (a) => 1 - a * a],
  sigmoid: ['Sigmoid', (z) => 1 / (1 + Math.exp(-z)), (a) => a * (1 - a)],
  none: ['None', (z) => z, () => 1],
};

/** sizes: [inputs, hidden, ..., 1]. The last neuron always answers with a probability. */
export function network(sizes, { act = 'tanh', seed = 1 } = {}) {
  const random = rng(seed), depth = sizes.length - 1;
  const table = (n) => new Float64Array(n);
  const net = { sizes, act, steps: 0, W: [], B: [], A: sizes.map(table) };
  for (let l = 0; l < depth; l += 1) {
    const spread = Math.sqrt((act === 'relu' ? 2 : 1) / sizes[l]);
    net.W.push(table(sizes[l] * sizes[l + 1]).map(() => gaussian(random) * spread)); net.B.push(table(sizes[l + 1]));
  }
  const like = (list) => list.map((t) => table(t.length));
  net.gW = like(net.W); net.gB = like(net.B); net.mW = like(net.W); net.vW = like(net.W); net.mB = like(net.B); net.vB = like(net.B); net.D = sizes.map(table);
  return net;
}

/** Fills net.A layer by layer and returns the probability. `off` = [layer, neuron] silences one neuron. */
export function forward(net, x, off = null) {
  const { sizes, W, B, A } = net, f = ACTIVATIONS[net.act][1], last = sizes.length - 1;
  for (let i = 0; i < x.length; i += 1) A[0][i] = x[i];
  if (off && off[0] === 0) A[0][off[1]] = 0;
  for (let l = 1; l <= last; l += 1) {
    const from = A[l - 1], n = sizes[l - 1], w = W[l - 1];
    for (let j = 0; j < sizes[l]; j += 1) { let z = B[l - 1][j]; for (let i = 0; i < n; i += 1) z += w[j * n + i] * from[i]; A[l][j] = l === last ? 1 / (1 + Math.exp(-z)) : f(z); }
    if (off && off[0] === l && l < last) A[l][off[1]] = 0;
  }
  return A[last][0];
}

export const lossAt = (p, y) => -Math.log(Math.max(1e-12, y ? p : 1 - p));

/** Adds the gradient of one example to gW and gB, and returns its loss. */
export function backward(net, x, y) {
  const { sizes, W, A, D, gW, gB } = net, slope = ACTIVATIONS[net.act][2], last = sizes.length - 1, p = forward(net, x);
  D[last][0] = p - y; // cross-entropy after a sigmoid: the slope is simply the error
  for (let l = last; l >= 1; l -= 1) {
    const n = sizes[l - 1], w = W[l - 1], g = gW[l - 1], from = A[l - 1], back = D[l - 1]; back.fill(0);
    for (let j = 0; j < sizes[l]; j += 1) { const d = D[l][j]; gB[l - 1][j] += d; for (let i = 0; i < n; i += 1) { g[j * n + i] += d * from[i]; back[i] += d * w[j * n + i]; } }
    if (l > 1) for (let i = 0; i < n; i += 1) back[i] *= slope(from[i]);
  }
  return lossAt(p, y);
}

/** One step of Adam on all examples [[inputs], answer]. Returns the average loss before the step. */
export function step(net, data, { rate = 0.03, decay = 0 } = {}) {
  net.gW.forEach((g) => g.fill(0)); net.gB.forEach((g) => g.fill(0));
  let loss = 0; for (const [x, y] of data) loss += backward(net, x, y);
  net.steps += 1;
  const n = data.length, a = 1 - 0.9 ** net.steps, b = 1 - 0.999 ** net.steps;
  const move = (P, G, M, V, shrink) => P.forEach((p, l) => { for (let i = 0; i < p.length; i += 1) { const g = G[l][i] / n; M[l][i] = 0.9 * M[l][i] + 0.1 * g; V[l][i] = 0.999 * V[l][i] + 0.001 * g * g; p[i] -= rate * (M[l][i] / a / (Math.sqrt(V[l][i] / b) + 1e-8) + shrink * p[i]); } });
  move(net.W, net.gW, net.mW, net.vW, decay); move(net.B, net.gB, net.mB, net.vB, 0);
  return loss / n;
}

export function score(net, data, off = null) {
  let loss = 0, right = 0;
  for (const [x, y] of data) { const p = forward(net, x, off); loss += lossAt(p, y); right += (p > 0.5 ? 1 : 0) === y; }
  return { loss: loss / data.length, right: right / data.length };
}
export const size = (net) => net.W.reduce((t, w) => t + w.length, 0) + net.B.reduce((t, b) => t + b.length, 0);

/** The perceptron rule (Rosenblatt, 1958): change nothing when right, otherwise add or take away the inputs. */
export const fires = (n, x) => (n.w[0] * x[0] + n.w[1] * x[1] + n.b > 0 ? 1 : 0);
export function correct(n, x, y) { const e = y - fires(n, x); return e ? { w: [n.w[0] + e * x[0], n.w[1] + e * x[1]], b: n.b + e } : n; }

/** A network with one input and ReLU neurons is a line with bends. Bends: [[place, height], ...] in order. */
export function fromBends(points) {
  const slopes = points.slice(1).map(([x, y], i) => (y - points[i][1]) / Math.max(1e-6, x - points[i][0]));
  return { start: points[0][1], slope: slopes[0], neurons: slopes.slice(1).map((m, i) => ({ at: points[i + 1][0], bend: m - slopes[i] })) };
}
export const bent = (n, x) => n.start + n.slope * x + n.neurons.reduce((t, { at, bend }) => t + bend * Math.max(0, x - at), 0);

/** Gradient descent (Adam) on the start, the slope, and the place and strength of every bend. Returns a function that takes one step. */
export function bendLearner(points, goal, grid, { straight = false, rate = 0.06, places = 0.01 } = {}) {
  let net = fromBends(points), t = 0; const m = [], q = [];
  if (straight) net.neurons.forEach((k) => { k.bend = 0; });
  return () => {
    const v = [net.start, net.slope, ...net.neurons.flatMap((k) => [k.at, k.bend])], g = v.map(() => 0); t += 1;
    for (const x of grid) {
      const e = (2 * (bent(net, x) - goal(x))) / grid.length; g[0] += e; g[1] += e * x;
      if (!straight) net.neurons.forEach((k, i) => { if (x > k.at) { g[2 + 2 * i] -= e * k.bend; g[3 + 2 * i] += e * (x - k.at); } });
    }
    const next = v.map((p, i) => { m[i] = 0.9 * (m[i] || 0) + 0.1 * g[i]; q[i] = 0.99 * (q[i] || 0) + 0.01 * g[i] ** 2; return p - ((i > 1 && i % 2 === 0 ? places : rate) * m[i]) / (1 - 0.9 ** t) / (Math.sqrt(q[i] / (1 - 0.99 ** t)) + 1e-6); });
    const neurons = net.neurons.map((_, i) => ({ at: Math.min(9.85, Math.max(0.15, next[2 + 2 * i])), bend: next[3 + 2 * i] })).sort((a, b) => a.at - b.at);
    neurons.forEach((k, i) => { if (i && k.at < neurons[i - 1].at + 0.05) k.at = neurons[i - 1].at + 0.05; });
    net = { start: next[0], slope: next[1], neurons };
    return net;
  };
}

/** Sends random signals through a deep network and measures how spread out they are at every layer, and how strong the slopes are on the way back. */
export function signals({ depth = 12, width = 48, act = 'tanh', scale = 1, norm = false, skip = false, seed = 3, count = 40 }) {
  const random = rng(seed), [, f, slope] = ACTIVATIONS[act], root = scale / Math.sqrt(width), layers = [];
  const spread = (rows) => { let s = 0, q = 0, n = 0; for (const r of rows) for (const v of r) { s += v; q += v * v; n += 1; } const m = s / n; return Math.sqrt(Math.max(0, q / n - m * m)); };
  let x = Array.from({ length: count }, () => Float64Array.from({ length: width }, () => gaussian(random)));
  const forwards = [spread(x)], shapes = [x];
  for (let l = 0; l < depth; l += 1) {
    const w = Float64Array.from({ length: width * width }, () => gaussian(random) * root), kept = [];
    x = x.map((row) => {
      let z = new Float64Array(width), ratio = 1;
      for (let j = 0; j < width; j += 1) { let t = 0; for (let i = 0; i < width; i += 1) t += w[j * width + i] * row[i]; z[j] = t; }
      if (norm) { const m = z.reduce((a, b) => a + b, 0) / width; ratio = 1 / Math.sqrt(z.reduce((a, b) => a + (b - m) ** 2, 0) / width + 1e-9); z = z.map((v) => (v - m) * ratio); }
      const a = z.map(f); kept.push([a, ratio]);
      return skip ? a.map((v, j) => v + row[j]) : a;
    });
    layers.push([w, kept]); forwards.push(spread(x)); shapes.push(x);
  }
  let g = x.map(() => Float64Array.from({ length: width }, () => gaussian(random)));
  const backwards = [spread(g)];
  for (let l = depth - 1; l >= 0; l -= 1) {
    const [w, kept] = layers[l];
    g = g.map((d, r) => { const [a, ratio] = kept[r], out = new Float64Array(width); for (let j = 0; j < width; j += 1) { const e = d[j] * slope(a[j]) * ratio; for (let i = 0; i < width; i += 1) out[i] += e * w[j * width + i]; } return skip ? out.map((v, i) => v + d[i]) : out; });
    backwards.unshift(spread(g));
  }
  return { forwards, backwards, shapes };
}
