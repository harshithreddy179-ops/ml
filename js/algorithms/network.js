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
