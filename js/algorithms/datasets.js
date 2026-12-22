// Small synthetic datasets. Each is generated from a seed, so it is identical on every visit.
import { rng, gaussian } from './random.js';

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const tidy = (v) => Math.round(v * 10) / 10;

export const REGRESSION_SETS = {
  trend: { name: 'Clear trend', make: () => line(7, 14, 7.2, 18, 5) },
  noisy: { name: 'Noisy', make: () => line(21, 18, 5.2, 30, 15) },
  outlier: { name: 'One outlier', make: () => [...line(7, 13, 7.2, 18, 3.5), [9.3, 12]] },
  curve: { name: 'Curved', make: () => {
    const random = rng(5);
    return Array.from({ length: 16 }, (_, i) => { const x = 0.4 + i * 0.6; return [tidy(x), tidy(clamp(92 - 2.9 * (x - 5.4) ** 2 + 4 * gaussian(random), 2, 98))]; });
  } },
};
function line(seed, n, w, b, noise) {
  const random = rng(seed);
  return Array.from({ length: n }, (_, i) => {
    const x = clamp(0.5 + (i * 9) / (n - 1) + (random() - 0.5) * 0.7, 0.2, 9.8);
    return [tidy(x), tidy(clamp(w * x + b + noise * gaussian(random), 2, 98))];
  });
}

/** Two classes in a field `aspect` units wide and 2 units tall, centred on 0. */
export const CLASS_SETS = {
  clouds: { name: 'Two clouds', make: (a, random, i, label) => {
    const side = label ? 1 : -1;
    return { x: side * 0.4 * a + 0.27 * a * gaussian(random), y: side * -0.3 + 0.33 * gaussian(random) };
  } },
  mixed: { name: 'Overlapping', make: (a, random, i, label) => {
    const side = label ? 1 : -1;
    return { x: side * 0.24 * a + 0.32 * a * gaussian(random), y: side * -0.18 + 0.4 * gaussian(random) };
  } },
  moons: { name: 'Crescents', make: (a, random, i, label) => {
    const t = Math.PI * random();
    const wobble = () => 0.075 * gaussian(random);
    return label
      ? { x: a * (0.27 - 0.52 * Math.cos(t) + wobble()), y: 0.28 - 0.95 * Math.sin(t) + wobble() }
      : { x: a * (-0.27 + 0.52 * Math.cos(t) + wobble()), y: -0.28 + 0.95 * Math.sin(t) + wobble() };
  } },
};
export function classPoints(kind, seed, count, aspect) {
  const random = rng(seed);
  const a = aspect / 2;
  return Array.from({ length: count }, (_, i) => {
    const label = i % 2;
    const p = CLASS_SETS[kind].make(a, random, i, label);
    return { x: clamp(p.x, -a * 0.965, a * 0.965), y: clamp(p.y, -0.93, 0.93), label };
  });
}

export function mangoes(seed, count) {
  const random = rng(seed);
  return Array.from({ length: count }, () => {
    const x = tidy(0.4 + 9.2 * random());
    return { x, label: x + 1.15 * gaussian(random) > 5.6 ? 1 : 0 };
  });
}

/** Two classes in a square from 0 to 10, for the laboratories that compare whole algorithms. */
export const SHAPES = {
  clouds: { name: 'Two clouds', at: (r, k) => [k ? 6.7 : 3.3, k ? 4 : 6].map((c) => c + 1.25 * gaussian(r)) },
  moons: { name: 'Crescents', at: (r, k) => { const t = Math.PI * r(); return [k ? 6.4 - 2.9 * Math.cos(t) : 3.6 + 2.9 * Math.cos(t), k ? 5.9 - 3.1 * Math.sin(t) : 4.1 + 3.1 * Math.sin(t)].map((c) => c + 0.42 * gaussian(r)); } },
  rings: { name: 'Rings', at: (r, k) => { const t = 2 * Math.PI * r(), d = (k ? 3.7 : 1.3) + 0.45 * gaussian(r); return [5 + d * Math.cos(t), 5 + d * Math.sin(t)]; } },
  corners: { name: 'Opposite corners', at: (r, k) => { const a = r() < 0.5 ? 1 : -1; return [5 + 2.3 * a, 5 + 2.3 * a * (k ? 1 : -1)].map((c) => c + 0.95 * gaussian(r)); } },
  mixed: { name: 'Heavy overlap', at: (r, k) => [k ? 5.9 : 4.1, k ? 4.4 : 5.6].map((c) => c + 1.7 * gaussian(r)) },
};
export function shapePoints(kind, seed, count) {
  const random = rng(seed);
  return Array.from({ length: count }, (_, i) => { const [x, y] = SHAPES[kind].at(random, i % 2); return { x: clamp(x, 0.2, 9.8), y: clamp(y, 0.2, 9.8), label: i % 2 }; });
}

/** Two arms wound around each other: easy to see, hard to separate. */
export function spiralPoints(seed, count) {
  const random = rng(seed);
  return Array.from({ length: count }, (_, i) => { const k = i % 2, d = 0.5 + 4 * Math.sqrt(random()), a = d * 1.15 + k * Math.PI; return { x: 5 + d * Math.cos(a) + 0.13 * gaussian(random), y: 5 + d * Math.sin(a) + 0.13 * gaussian(random), label: k }; });
}

/** Unlabelled groups in the same square. `true` is kept so that results can be checked, never shown to the algorithms. */
export const GROUPS = {
  three: { name: 'Three groups', k: 3, make: (r, i) => cloud(r, i % 3, [[2.6, 7.1], [7.3, 7.4], [5, 2.6]], [0.75, 0.75, 0.75]) },
  uneven: { name: 'Uneven sizes', k: 3, make: (r, i) => (i % 10 < 8 ? cloud(r, 0, [[3.7, 5.5]], [1.55]) : cloud(r, 0, [i % 10 === 8 ? [8.4, 8] : [8.6, 2.6]], [0.35], i % 10 - 7)) },
  long: { name: 'Stretched', k: 2, make: (r, i) => { const k = i % 2, t = 2.1 * gaussian(r); return { x: 5 + t, y: (k ? 6.3 : 3.7) + 0.38 * t + 0.33 * gaussian(r), true: k }; } },
  moons: { name: 'Crescents', k: 2, make: (r, i) => { const [x, y] = SHAPES.moons.at(r, i % 2); return { x, y: y + (i % 2 ? -0.35 : 0.35), true: i % 2 }; } },
  rings: { name: 'Rings', k: 2, make: (r, i) => { const [x, y] = SHAPES.rings.at(r, i % 2); return { x, y, true: i % 2 }; } },
  none: { name: 'No groups at all', k: 1, make: (r) => ({ x: 0.6 + 8.8 * r(), y: 0.6 + 8.8 * r(), true: 0 }) },
};
function cloud(r, k, at, spread, truth = k) { return { x: at[k][0] + spread[k] * gaussian(r), y: at[k][1] + spread[k] * gaussian(r), true: truth }; }
export function groupPoints(kind, seed, count, strays = 0) {
  const random = rng(seed), out = Array.from({ length: count }, (_, i) => GROUPS[kind].make(random, i));
  for (let i = 0; i < strays; i += 1) out.push({ x: 0.4 + 9.2 * random(), y: 0.4 + 9.2 * random(), true: -1 });
  return out.map((p) => ({ ...p, x: clamp(p.x, 0.2, 9.8), y: clamp(p.y, 0.2, 9.8) }));
}
