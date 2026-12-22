// Distributions, sampling and estimates.
import { gaussian } from './random.js';

export const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
/** ddof 0 divides by n, ddof 1 by n - 1. */
export const variance = (x, ddof = 0) => { const m = mean(x); return x.reduce((a, v) => a + (v - m) ** 2, 0) / (x.length - ddof); };
export const sd = (x, ddof = 0) => Math.sqrt(variance(x, ddof));

const choose = (n, k) => { let out = 1; for (let i = 1; i <= k; i += 1) out *= (n - k + i) / i; return out; };
const poisson = (l, random) => { const stop = Math.exp(-l); let k = 0, p = random(); while (p > stop) { k += 1; p *= random(); } return k; };

/** Each has two dials, a density or probability, its mean and sd, and a sampler. */
export const DISTRIBUTIONS = {
  normal: { name: 'Normal', dials: [['Mean μ', -3, 3, 0.1, 0], ['Standard deviation σ', 0.3, 3, 0.1, 1]], range: [-8, 8],
    p: (x, m, sg) => Math.exp(-0.5 * ((x - m) / sg) ** 2) / (sg * Math.sqrt(2 * Math.PI)), mean: (m) => m, sd: (m, sg) => sg, draw: (r, m, sg) => m + sg * gaussian(r),
    about: 'Many small independent effects added together. Heights, measurement errors, and averages of almost anything.' },
  uniform: { name: 'Uniform', dials: [['From', -5, 0, 0.5, -3], ['To', 1, 6, 0.5, 3]], range: [-8, 8],
    p: (x, a, b) => (x >= a && x <= b ? 1 / (b - a) : 0), mean: (a, b) => (a + b) / 2, sd: (a, b) => (b - a) / Math.sqrt(12), draw: (r, a, b) => a + (b - a) * r(),
    about: 'Every value in a range is equally likely. The usual starting point for random numbers.' },
  exponential: { name: 'Exponential', dials: [['Rate λ', 0.2, 2, 0.1, 0.5]], range: [0, 16],
    p: (x, l) => (x < 0 ? 0 : l * Math.exp(-l * x)), mean: (l) => 1 / l, sd: (l) => 1 / l, draw: (r, l) => -Math.log(1 - r()) / l,
    about: 'Waiting time until the next event, when events come at a steady rate. Short waits are common, long ones possible.' },
  binomial: { name: 'Binomial', whole: true, dials: [['Tries n', 1, 30, 1, 10], ['Chance p', 0.05, 0.95, 0.05, 0.5]], range: [0, 30],
    p: (k, n, p) => (k < 0 || k > n ? 0 : choose(n, k) * p ** k * (1 - p) ** (n - k)), mean: (n, p) => n * p, sd: (n, p) => Math.sqrt(n * p * (1 - p)), draw: (r, n, p) => { let k = 0; for (let i = 0; i < n; i += 1) k += r() < p; return k; },
    about: 'How many successes in n tries. Clicks out of 30 visitors, for example.' },
  poisson: { name: 'Poisson', whole: true, dials: [['Average λ', 0.5, 12, 0.5, 3]], range: [0, 30],
    p: (k, l) => { let out = Math.exp(-l); for (let i = 1; i <= k; i += 1) out *= l / i; return out; }, mean: (l) => l, sd: (l) => Math.sqrt(l), draw: (r, l) => poisson(l, r),
    about: 'How many events in a fixed time. Messages per hour, or typing mistakes per page.' },
};

/** Two-sided 95% points of Student's t, for small samples. */
const T95 = { 2: 12.706, 3: 4.303, 5: 2.776, 10: 2.262, 20: 2.093, 30: 2.045, 50: 2.01, 100: 1.984 };
export const SIZES = Object.keys(T95).map(Number);
/** A 95% confidence interval for the mean. `known` pretends the normal 1.96 is always right. */
export function interval(x, known = false) {
  const m = mean(x), half = (known ? 1.96 : T95[x.length]) * (sd(x, 1) / Math.sqrt(x.length));
  return { mean: m, low: m - half, high: m + half };
}
/** Of n people: how many fall in each corner of a test's results. */
export function screening({ base, sensitivity, specificity }, n = 1000) {
  const ill = Math.round(n * base), found = Math.round(ill * sensitivity), alarm = Math.round((n - ill) * (1 - specificity));
  const top = base * sensitivity, all = top + (1 - base) * (1 - specificity);
  return { ill, found, missed: ill - found, alarm, clear: n - ill - alarm, given: all ? top / all : 0 };
}
