// The bike rentals of Washington: a small regression that is trained again and again, and a measure for drift.

/** Reads the simple table: no quotes, numbers where possible. */
export function readTable(text) {
  const [head, ...lines] = text.trim().split('\n').map((l) => l.split(','));
  return lines.map((l) => Object.fromEntries(head.map((name, i) => [name, l[i] !== '' && Number.isFinite(Number(l[i])) ? Number(l[i]) : l[i]])));
}
export const PARTS = {
  warmth: (d) => [d.temp / 10], curve: (d) => [(d.temp / 10) ** 2, (d.temp / 10) ** 3],
  rain: (d) => [Number(d.sky === 'cloudy'), Number(d.sky === 'wet'), d.humidity / 100], workday: (d) => [d.workday],
};
export const ALL = Object.keys(PARTS);
export const describe = (day, parts = ALL) => [1, ...ALL.filter((p) => parts.includes(p)).flatMap((p) => PARTS[p](day))];

/** Solves A w = b by elimination with pivoting. */
export function solve(A, b) {
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c += 1) {
    let top = c; for (let r = c + 1; r < n; r += 1) if (Math.abs(M[r][c]) > Math.abs(M[top][c])) top = r;
    [M[c], M[top]] = [M[top], M[c]];
    for (let r = c + 1; r < n; r += 1) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k += 1) M[r][k] -= f * M[c][k]; }
  }
  const w = Array(n).fill(0);
  for (let r = n - 1; r >= 0; r -= 1) { let t = M[r][n]; for (let k = r + 1; k < n; k += 1) t -= M[r][k] * w[k]; w[r] = t / M[r][r]; }
  return w;
}
/** Linear regression with a small penalty. */
export function fit(X, y, penalty = 0.1) {
  const n = X[0].length, A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? penalty : 0))), b = Array(n).fill(0);
  X.forEach((x, r) => { for (let i = 0; i < n; i += 1) { b[i] += x[i] * y[r]; for (let j = 0; j < n; j += 1) A[i][j] += x[i] * x[j]; } });
  return solve(A, b);
}
export const guess = (w, x) => x.reduce((t, v, i) => t + v * w[i], 0);

/** Goes through the days from `start`, trains again every `every` days (0: only once) on the last `window` days. */
export function live(X, y, { start, every, window }) {
  const guesses = [], trained = []; let w;
  for (let today = start; today < y.length; today += 1) {
    if (today === start || (every && (today - start) % every === 0)) { const first = Math.max(0, today - window); w = fit(X.slice(first, today), y.slice(first, today)); trained.push(today); }
    guesses.push(guess(w, X[today]));
  }
  const errors = guesses.map((g, i) => Math.abs(g - y[start + i]));
  return { guesses, errors, trained, error: errors.reduce((a, b) => a + b, 0) / errors.length };
}
/** Population stability index: how differently two crowds spread over the same boxes. */
export function psi(before, now, boxes = 5) {
  const sorted = [...before].sort((a, b) => a - b), at = (q) => { const p = q * (sorted.length - 1), k = Math.floor(p); return sorted[k] + (p - k) * ((sorted[k + 1] ?? sorted[k]) - sorted[k]); };
  const edges = Array.from({ length: boxes - 1 }, (_, i) => at((i + 1) / boxes)), shares = (v) => { const c = Array(boxes).fill(0); v.forEach((x) => { c[edges.filter((e) => x > e).length] += 1; }); return c.map((k) => Math.max(k / v.length, 0.001)); };
  const p = shares(before), q = shares(now); return p.reduce((t, v, i) => t + (q[i] - v) * Math.log(q[i] / v), 0);
}
