// Diffusion in two forms: points in the plane, where the best guess can be calculated exactly, and a small trained network that paints digits.
import { rng, gaussian } from './random.js';

/** How much of the picture is left at time t (0: clean, 1: only noise), and how much noise there is. */
export const keep = (t) => { const a = (((t + 0.008) / 1.008) * Math.PI) / 2; return [Math.cos(a), Math.sin(a)]; };

/* ---- points ---- */
const large = (list) => list.map(([x, y]) => [1.6 * x, 1.6 * y]);
/** Shapes to paint: lists of points that spread about as far as pure noise does. */
export const SHAPES = {
  heart: (n) => large(Array.from({ length: n }, (_, i) => { const a = (2 * Math.PI * i) / n; return [Math.sin(a) ** 3 * 0.95, (13 * Math.cos(a) - 5 * Math.cos(2 * a) - 2 * Math.cos(3 * a) - Math.cos(4 * a)) / 17 + 0.08]; })),
  moons: (n) => large(Array.from({ length: n }, (_, i) => { const up = i % 2, a = (Math.PI * i) / n; return up ? [0.55 * Math.cos(a) - 0.3, 0.7 * Math.sin(a) - 0.1] : [0.3 - 0.55 * Math.cos(a), 0.15 - 0.7 * Math.sin(a)]; })),
  letter: (n) => large(Array.from({ length: n }, (_, i) => { const u = (4 * i) / n, k = Math.floor(u), f = u - k; return [[-0.8, -0.8 + 1.6 * f], [-0.8 + 0.8 * f, 0.8 - 1.1 * f], [0.8 * f, -0.3 + 1.1 * f], [0.8, 0.8 - 1.6 * f]][k]; })),
};
/** The best possible guess of the clean point behind a noisy one: a mean of all examples, weighted by how well each explains what we see. `blur` lets every example stand for its neighbourhood. */
export function bestGuess(p, examples, t, blur = 0) {
  const [a, b] = keep(t), v = b * b + a * a * blur * blur, w = []; let most = -Infinity;
  for (const m of examples) { const d = -((p[0] - a * m[0]) ** 2 + (p[1] - a * m[1]) ** 2) / (2 * v); w.push(d); if (d > most) most = d; }
  let all = 0, x = 0, y = 0; w.forEach((d, i) => { const e = Math.exp(d - most); all += e; x += e * examples[i][0]; y += e * examples[i][1]; });
  const pull = (a * blur * blur) / v; return [x / all + pull * (p[0] - (a * x) / all), y / all + pull * (p[1] - (a * y) / all)];
}
/** One step from time `now` back to time `then`: guess the clean point, work out the noise, and put a little less of it back. */
export function stepBack(p, guess, now, then) { const [a, b] = keep(now), [c, d] = keep(then); return p.map((v, i) => c * guess[i] + (d * (v - a * guess[i])) / b); }
export const cloud = (n, seed) => { const r = rng(seed); return Array.from({ length: n }, () => [gaussian(r), gaussian(r)]); };

/* ---- the network ---- */
const silu = (x) => { for (let i = 0; i < x.length; i += 1) x[i] /= 1 + Math.exp(-x[i]); return x; };
/** A convolution over `cin` square maps. The inner loop runs over whole lines, which processors like. */
function conv(x, cin, side, W, bias, cout, size) {
  const area = side * side, out = new Float32Array(cout * area), edge = (size - 1) / 2;
  for (let o = 0; o < cout; o += 1) {
    const at = o * area; for (let i = 0; i < area; i += 1) out[at + i] = bias[o];
    for (let c = 0; c < cin; c += 1) for (let ky = 0; ky < size; ky += 1) for (let kx = 0; kx < size; kx += 1) {
      const w = W[((o * cin + c) * size + ky) * size + kx], dy = ky - edge, dx = kx - edge, y0 = Math.max(0, -dy), y1 = Math.min(side, side - dy), x0 = Math.max(0, -dx), x1 = Math.min(side, side - dx);
      for (let y = y0; y < y1; y += 1) { const to = at + y * side, from = c * area + (y + dy) * side + dx; for (let k = x0; k < x1; k += 1) out[to + k] += w * x[from + k]; }
    }
  }
  return out;
}
function groupNorm(x, maps, area, w, b, groups = 8) {
  const out = new Float32Array(x.length), each = maps / groups;
  for (let g = 0; g < groups; g += 1) { const from = g * each * area, to = from + each * area; let m = 0, v = 0; for (let i = from; i < to; i += 1) m += x[i]; m /= to - from; for (let i = from; i < to; i += 1) v += (x[i] - m) ** 2; const s = 1 / Math.sqrt(v / (to - from) + 1e-5); for (let i = from; i < to; i += 1) { const k = Math.floor(i / area); out[i] = (x[i] - m) * s * w[k] + b[k]; } }
  return out;
}
const linear = (x, W, b) => { const n = x.length, out = new Float32Array(b.length); for (let r = 0; r < out.length; r += 1) { let t = b[r]; for (let i = 0; i < n; i += 1) t += W[r * n + i] * x[i]; out[r] = t; } return out; };
const halve = (x, maps, side) => { const h = side / 2, out = new Float32Array(maps * h * h); for (let m = 0; m < maps; m += 1) for (let y = 0; y < h; y += 1) for (let c = 0; c < h; c += 1) { const i = m * side * side + 2 * y * side + 2 * c; out[(m * h + y) * h + c] = (x[i] + x[i + 1] + x[i + side] + x[i + side + 1]) / 4; } return out; };
const twice = (x, maps, side) => { const b = side * 2, out = new Float32Array(maps * b * b); for (let m = 0; m < maps; m += 1) for (let y = 0; y < b; y += 1) for (let c = 0; c < b; c += 1) out[(m * b + y) * b + c] = x[(m * side + (y >> 1)) * side + (c >> 1)]; return out; };
const join = (a, b) => { const out = new Float32Array(a.length + b.length); out.set(a); out.set(b, a.length); return out; };

/** The U-Net of training/train_noise.py. `p` holds the tables by name. Returns (picture, time, digit) => how to change the picture. */
export function painter(p, { side, widths: [a, b, c] }) {
  const res = (name, x, from, to, s, dial) => {
    const area = s * s, g = (k) => p[`${name}.${k}`]; let h = conv(silu(groupNorm(x, from, area, g('norm1.weight'), g('norm1.bias'))), from, s, g('conv1.weight'), g('conv1.bias'), to, 3);
    const d = linear(dial, g('dial.weight'), g('dial.bias')); h = groupNorm(h, to, area, g('norm2.weight'), g('norm2.bias')); for (let i = 0; i < h.length; i += 1) { const k = Math.floor(i / area); h[i] = h[i] * (1 + d[k]) + d[to + k]; }
    h = conv(silu(h), to, s, g('conv2.weight'), g('conv2.bias'), to, 3); const short = from === to ? x : conv(x, from, s, g('short.weight'), g('short.bias'), to, 1); for (let i = 0; i < h.length; i += 1) h[i] += short[i]; return h;
  };
  const WAVES = 16;
  return (x, t, digit) => {
    const waves = new Float32Array(2 * WAVES); for (let i = 0; i < WAVES; i += 1) { const w = (t * 2 ** ((8 * i) / (WAVES - 1)) * Math.PI) / 2; waves[i] = Math.sin(w); waves[WAVES + i] = Math.cos(w); }
    const dial = linear(waves, p['time.weight'], p['time.bias']); for (let i = 0; i < dial.length; i += 1) dial[i] += p['digit.weight'][digit * dial.length + i];
    const how = silu(linear(silu(dial), p['mix.weight'], p['mix.bias'])), half = side / 2;
    const one = res('down1', conv(x, 1, side, p['start.weight'], p['start.bias'], a, 3), a, a, side, how), two = res('down2', halve(one, a, side), a, b, half, how), low = res('deep', halve(two, b, half), b, c, half / 2, how);
    const up = res('up2', join(twice(low, c, half / 2), two), c + b, b, half, how), top = res('up1', join(twice(up, b, half), one), b + a, a, side, how);
    return conv(silu(groupNorm(top, a, side * side, p['norm.weight'], p['norm.bias'])), a, side, p['end.weight'], p['end.bias'], 1, 3);
  };
}
/** One step of painting. guide 0: do not listen to the wanted digit, 1: listen as learned, more: exaggerate the difference. Returns the next noisy picture and the guess of the finished one. */
export function paintStep(net, x, digit, now, then, guide, nobody = 10) {
  let v = guide === 0 ? net(x, now, nobody) : net(x, now, digit); if (guide !== 0 && guide !== 1) { const plain = net(x, now, nobody); v = v.map((k, i) => plain[i] + guide * (k - plain[i])); }
  const [a, b] = keep(now), [c, d] = keep(then), clean = x.map((k, i) => Math.max(-1, Math.min(1, a * k - b * v[i])));
  return { clean, x: x.map((k, i) => c * clean[i] + (d * (k - a * clean[i])) / b) };
}
export const noiseOf = (count, seed) => { const r = rng(seed); return Float32Array.from({ length: count }, () => gaussian(r)); };
