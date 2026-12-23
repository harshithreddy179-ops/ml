// A curve from few measurements, with and without a law of nature as an extra demand.
import { solve } from './bikes.js';
export const END = 6, BUMPS = 40, WIDTH = 0.35;
export const truth = (t, friction, stiffness) => { const w = Math.sqrt(stiffness - (friction * friction) / 4); return Math.exp((-friction * t) / 2) * (Math.cos(w * t) + (friction / (2 * w)) * Math.sin(w * t)); };
const centre = (i) => -0.5 + ((END + 1) * i) / (BUMPS - 1);
/** Height, slope and curvature of all bumps at a time t. */
function bumps(t) { const b = [], d = [], c = []; for (let i = 0; i < BUMPS; i += 1) { const z = (t - centre(i)) / WIDTH, e = Math.exp((-z * z) / 2); b.push(e); d.push((-z / WIDTH) * e); c.push(((z * z - 1) / (WIDTH * WIDTH)) * e); } return [b, d, c]; }
/** `points` are [t, height]. `trust` weighs the law: curvature + friction · slope + stiffness · height = 0. */
export function bend(points, { trust = 0, friction, stiffness, calm = 0.01 }) {
  const A = Array.from({ length: BUMPS }, (_, i) => Array.from({ length: BUMPS }, (_, j) => (i === j ? calm * calm : 0))), g = Array(BUMPS).fill(0);
  const demand = (row, goal) => { for (let i = 0; i < BUMPS; i += 1) { g[i] += row[i] * goal; for (let j = 0; j < BUMPS; j += 1) A[i][j] += row[i] * row[j]; } };
  points.forEach(([t, y]) => demand(bumps(t)[0], y));
  if (trust) for (let k = 0; k <= 120; k += 1) { const [b, d, c] = bumps((END * k) / 120); demand(b.map((v, i) => trust * (c[i] + friction * d[i] + stiffness * v)), 0); }
  const w = solve(A, g); return (t) => bumps(t)[0].reduce((s, v, i) => s + v * w[i], 0);
}
/** Mean distance from the truth between two times. */
export const miss = (f, friction, stiffness, from, to, n = 80) => { let s = 0; for (let k = 0; k <= n; k += 1) { const t = from + ((to - from) * k) / n; s += Math.abs(f(t) - truth(t, friction, stiffness)); } return s / (n + 1); };
