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
