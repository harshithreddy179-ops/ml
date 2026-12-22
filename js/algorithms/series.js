// Time series: taking a series apart, correlation with its own past, and forecasting without seeing the future.
import { solve } from './classifiers.js';

export const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
/** Centred moving average over one full season. The ends stay null. */
export function smooth(v, m) {
  const half = Math.floor(m / 2);
  return v.map((_, i) => {
    if (i < half || i >= v.length - half) return null;
    let t = 0;
    for (let k = -half; k <= half; k += 1) t += v[i + k] * (m % 2 === 0 && Math.abs(k) === half ? 0.5 : 1);
    return t / m;
  });
}
/** Classical additive decomposition: series = trend + season + rest. */
export function decompose(v, m) {
  const trend = smooth(v, m), sums = Array(m).fill(0), counts = Array(m).fill(0);
  v.forEach((x, i) => { if (trend[i] !== null) { sums[i % m] += x - trend[i]; counts[i % m] += 1; } });
  const raw = sums.map((s, k) => s / counts[k]), base = mean(raw), season = v.map((_, i) => raw[i % m] - base);
  return { trend, season, rest: v.map((x, i) => (trend[i] === null ? null : x - trend[i] - season[i])) };
}
export const difference = (v, lag = 1) => v.slice(lag).map((x, i) => x - v[i]);
/** Correlation of a series with itself, `k` steps earlier. */
export function acf(v, upTo) {
  const mu = mean(v), c0 = v.reduce((t, x) => t + (x - mu) ** 2, 0);
  return Array.from({ length: upTo + 1 }, (_, k) => { let t = 0; for (let i = k; i < v.length; i += 1) t += (v[i] - mu) * (v[i - k] - mu); return c0 ? t / c0 : 0; });
}
/** Autoregression by least squares: x[t] = c + a1 x[t-1] + … + ap x[t-p]. */
export function fitAR(v, p) {
  const n = p + 1, A = Array.from({ length: n }, () => Array(n).fill(0)), b = Array(n).fill(0);
  for (let t = p; t < v.length; t += 1) { const row = [1]; for (let k = 1; k <= p; k += 1) row.push(v[t - k]); for (let i = 0; i < n; i += 1) { b[i] += row[i] * v[t]; for (let j = 0; j < n; j += 1) A[i][j] += row[i] * row[j]; } }
  for (let i = 1; i < n; i += 1) A[i][i] += 1e-8 * (A[i][i] + 1);
  return solve(A, b);
}
function runAR(w, v, steps) { const all = [...v], p = w.length - 1; for (let h = 0; h < steps; h += 1) { let x = w[0]; for (let k = 1; k <= p; k += 1) x += w[k] * all[all.length - k]; all.push(x); } return all.slice(v.length); }

/** Holt and Winters: level, slope and season, each a running average that forgets. */
export function holtWinters(v, m, [alpha, beta, gamma], steps) {
  let level = mean(v.slice(0, m)), slope = (mean(v.slice(m, 2 * m)) - level) / m, sse = 0; const season = v.slice(0, m).map((x) => x - level);
  for (let t = m; t < v.length; t += 1) {
    const s = season[t % m], guess = level + slope + s, before = level; sse += (v[t] - guess) ** 2;
    level = alpha * (v[t] - s) + (1 - alpha) * (level + slope); slope = beta * (level - before) + (1 - beta) * slope; season[t % m] = gamma * (v[t] - level) + (1 - gamma) * s;
  }
  return { sse, ahead: Array.from({ length: steps }, (_, h) => level + (h + 1) * slope + season[(v.length + h) % m]) };
}
const DIALS = [0.1, 0.3, 0.6].flatMap((a) => [0.01, 0.1].flatMap((b) => [0.05, 0.2, 0.5].map((g) => [a, b, g])));
/** Each forecaster sees only `v` and returns the next `steps` values. */
export const FORECASTERS = {
  last: { name: 'Last value', run: (v, m, steps) => Array(steps).fill(v[v.length - 1]) },
  average: { name: 'Average of everything', run: (v, m, steps) => Array(steps).fill(mean(v)) },
  season: { name: 'Same time last season', run: (v, m, steps) => Array.from({ length: steps }, (_, h) => v[v.length - m + (h % m)]) },
  smoothing: { name: 'Level, slope and season', run: (v, m, steps) => holtWinters(v, m, DIALS.reduce((best, d) => { const { sse } = holtWinters(v, m, d, 0); return sse < best[0] ? [sse, d] : best; }, [Infinity, DIALS[0]])[1], steps).ahead },
  auto: { name: 'Seasonal autoregression', run(v, m, steps) { const d = difference(v, m), ahead = runAR(fitAR(d, 3), d, steps), all = [...v]; ahead.forEach((x) => all.push(all[all.length - m] + x)); return all.slice(v.length); } },
};
/** Rolling origin: train on the past, forecast, move forward. Returns every fold and the mean absolute error. */
export function backtest(v, m, id, { folds = 5, steps = m, first = v.length - folds * steps } = {}) {
  const out = Array.from({ length: folds }, (_, k) => { const at = first + k * steps, guess = FORECASTERS[id].run(v.slice(0, at), m, steps); return { at, guess, error: mean(guess.map((g, h) => Math.abs(g - v[at + h]))) }; });
  return { folds: out, error: mean(out.map((f) => f.error)) };
}
