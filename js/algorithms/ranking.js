// Judging a ranked list. `grades` are the true values of the items, in the order in which they are shown.
export { ndcg } from './factors.js';

const good = (g) => g > 0;
export const precisionAt = (grades, k) => grades.slice(0, k).filter(good).length / k;
export const recallAt = (grades, k) => { const all = grades.filter(good).length; return all ? grades.slice(0, k).filter(good).length / all : 0; };
/** One divided by the place of the first good item. */
export const reciprocalRank = (grades) => { const at = grades.findIndex(good); return at < 0 ? 0 : 1 / (at + 1); };
/** Average of the precision at the place of every good item. */
export function averagePrecision(grades) {
  let found = 0, sum = 0;
  grades.forEach((g, i) => { if (good(g)) { found += 1; sum += found / (i + 1); } });
  return found ? sum / found : 0;
}

const shared = (a, b) => a.map((v, i) => [v, b[i]]).filter(([p, q]) => p !== null && q !== null);
const mean = (v) => v.reduce((t, x) => t + x, 0) / v.length;
/** How alike two people are, judged by the films that both have rated. null marks a blank. */
export const ALIKE = {
  centred: (a, b) => { const both = shared(a, b); if (both.length < 2) return 0; const ma = mean(a.filter((v) => v !== null)), mb = mean(b.filter((v) => v !== null)); let ab = 0, aa = 0, bb = 0; for (const [p, q] of both) { ab += (p - ma) * (q - mb); aa += (p - ma) ** 2; bb += (q - mb) ** 2; } return aa && bb ? ab / Math.sqrt(aa * bb) : 0; },
  cosine: (a, b) => { const both = shared(a, b); let ab = 0, aa = 0, bb = 0; for (const [p, q] of both) { ab += p * q; aa += p * p; bb += q * q; } return aa && bb ? ab / Math.sqrt(aa * bb) : 0; },
};
/** Predicts one blank from the `k` most similar people who have seen the film: own average plus weighted differences from theirs. */
export function fromNeighbours(rows, me, film, k, alike) {
  const own = mean(rows[me].filter((v) => v !== null));
  const near = rows.map((row, i) => ({ i, like: i === me ? 0 : alike(rows[me], row), stars: row[film], usual: mean(row.filter((v) => v !== null)) }))
    .filter((q) => q.i !== me && q.stars !== null && q.like > 0).sort((a, b) => b.like - a.like).slice(0, k);
  const weight = near.reduce((t, q) => t + q.like, 0);
  return { own, near, guess: weight ? own + near.reduce((t, q) => t + q.like * (q.stars - q.usual), 0) / weight : own };
}
