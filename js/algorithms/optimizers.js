// Landscapes with two parameters, and four ways to walk down them.
import { gaussian } from './random.js';

export const HILLS = {
  bowl: { name: 'Round bowl', start: [-3.2, 2.4], levels: [0.1, 0.5, 1.2, 2.5, 4.5, 7, 10, 14], f: (x, y) => 0.5 * (x * x + y * y), g: (x, y) => [x, y], end: [[0, 0]] },
  valley: { name: 'Long valley', start: [-3.6, 1.6], levels: [0.05, 0.3, 1, 2.5, 5, 9, 15, 24, 36, 52], f: (x, y) => 0.5 * (0.6 * x * x + 9 * y * y), g: (x, y) => [0.6 * x, 9 * y], end: [[0, 0]] },
  saddle: { name: 'Saddle', start: [-2.6, 0.02], levels: [-3.8, -3, -2, -1, 0, 1, 2, 4, 7, 12, 20], f: (x, y) => 0.5 * x * x - y * y + 0.0625 * y ** 4, g: (x, y) => [x, -2 * y + 0.25 * y ** 3], end: [[0, Math.sqrt(8)], [0, -Math.sqrt(8)]] },
};
export const METHODS = {
  plain: { name: 'Plain', step: (s, g, rate) => ({ ...s, at: [s.at[0] - rate * g[0], s.at[1] - rate * g[1]] }) },
  noisy: { name: 'Stochastic', step: (s, g, rate, random) => ({ ...s, at: s.at.map((v, i) => v - rate * (g[i] + 1.1 * gaussian(random))) }) },
  momentum: { name: 'Momentum', step: (s, g, rate) => { const v = s.v.map((q, i) => 0.85 * q + g[i]); return { ...s, v, at: s.at.map((p, i) => p - rate * v[i]) }; } },
  adam: { name: 'Adam', step: (s, g, rate) => {
    const t = s.t + 1, v = s.v.map((q, i) => 0.9 * q + 0.1 * g[i]), w = s.w.map((q, i) => 0.999 * q + 0.001 * g[i] * g[i]);
    return { ...s, t, v, w, at: s.at.map((p, i) => p - (rate * (v[i] / (1 - 0.9 ** t))) / (Math.sqrt(w[i] / (1 - 0.999 ** t)) + 1e-8)) };
  } },
};
export const begin = (at) => ({ at: [...at], v: [0, 0], w: [0, 0], t: 0 });
