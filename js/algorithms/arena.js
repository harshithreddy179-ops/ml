// Rankings from votes on pairs, and how sure they are.
import { rng } from './random.js';

/** Bradley and Terry (1952): everybody has a strength, and the chance that a beats b is a / (a + b). votes: [[winner, loser], ...], or [a, b, true] for a tie, which counts half for both.
 * Everybody also gets one win and one defeat of weight `prior` against an average opponent, so that a single vote cannot make somebody infinitely good. Returns points: 400 points mean 10 to 1. */
export function points(n, votes, { prior = 0.5, rounds = 120 } = {}) {
  const wins = Array(n).fill(prior), met = Array.from({ length: n }, () => Array(n).fill(0)); let s = Array(n).fill(1);
  for (const [a, b, tie] of votes) { wins[a] += tie ? 0.5 : 1; if (tie) wins[b] += 0.5; met[a][b] += 1; met[b][a] += 1; }
  for (let k = 0; k < rounds; k += 1) s = s.map((me, i) => wins[i] / (met[i].reduce((t, m, j) => t + (m ? m / (me + s[j]) : 0), 0) + (2 * prior) / (me + 1)));
  return s.map((v) => 400 * Math.log10(v));
}
/** The chance that a beats b, from the difference of their points. */
export const chance = (a, b) => 1 / (1 + 10 ** ((b - a) / 400));
/** How far the points could move by luck: draw the same number of votes again and again from the votes we have, and keep the middle 90 of 100 results. */
export function spread(n, votes, again = 200, seed = 1) {
  const r = rng(seed), all = Array.from({ length: again }, () => points(n, votes.map(() => votes[Math.floor(r() * votes.length)]), { rounds: 40 }));
  return Array.from({ length: n }, (_, i) => { const v = all.map((p) => p[i]).sort((a, b) => a - b); return [v[Math.floor(0.05 * again)], v[Math.ceil(0.95 * again) - 1]]; });
}
/** Every pair once, in a random order and with random sides. */
export function round(n, r) { const all = []; for (let i = 0; i < n; i += 1) for (let j = i + 1; j < n; j += 1) all.push(r() < 0.5 ? [i, j] : [j, i]); for (let i = all.length - 1; i > 0; i -= 1) { const k = Math.floor(r() * (i + 1)); [all[i], all[k]] = [all[k], all[i]]; } return all; }

/** Chances of 0, 1, ... n wins in n votes, if each vote is won with chance p. */
export function counts(n, p) { const out = Array(n + 1); let l = 0; for (let k = 0; k <= n; k += 1) { if (k) l += Math.log((n - k + 1) / k); out[k] = Math.exp(l + (k ? k * Math.log(p) : 0) + (n - k ? (n - k) * Math.log(1 - p) : 0)); } return out; }
/** The chance that the better one is really ahead after n votes. A draw counts half. */
export const onTop = (n, p) => counts(n, p).reduce((t, c, k) => t + (2 * k > n ? c : 2 * k === n ? c / 2 : 0), 0);
/** The smallest number of votes that puts the better one on top with the wanted certainty. */
export function votesNeeded(p, sure = 0.95, most = 100000) { let low = 1, high = 2; while (high < most && onTop(high, p) < sure) { low = high; high *= 2; } while (high - low > 1) { const mid = (low + high) >> 1; if (onTop(mid, p) < sure) low = mid; else high = mid; } return high; }
