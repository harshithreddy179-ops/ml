// What happens to a signal on its way through many layers, and to the blame on its way back.
import { rng, gaussian } from './random.js';
import { ACTIVATIONS } from './network.js';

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
