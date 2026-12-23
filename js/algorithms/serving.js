// Many people ask one model at the same time. Two ways to fill the places of a batch, simulated token by token.
import { rng } from './random.js';

/** Requests arrive one after another. `spread` 0: all answers equally long, 1: from very short to very long. */
export function workload(count = 14, spread = 0.8, seed = 5, pace = 4) {
  const r = rng(seed); return Array.from({ length: count }, (_, id) => ({ id, arrive: id * pace, tokens: Math.max(3, Math.round(24 * (1 + spread * (2.6 * r() ** 2.2 - 0.95)))) }));
}
const report = (blocks, jobs, slots) => {
  const end = Math.max(...blocks.map((b) => b.to)), busy = blocks.reduce((t, b) => t + b.to - b.from, 0);
  return { blocks, end, use: busy / (end * slots), wait: blocks.reduce((t, b) => t + b.from - jobs[b.id].arrive, 0) / jobs.length };
};
/** Collects requests, starts them together, and waits until the longest answer is finished. */
export function together(jobs, slots) {
  const queue = [...jobs], blocks = []; let now = 0;
  while (queue.length) { now = Math.max(now, queue[0].arrive); const batch = []; while (batch.length < slots && queue.length && queue[0].arrive <= now) batch.push(queue.shift()); batch.forEach((j, row) => blocks.push({ id: j.id, row, from: now, to: now + j.tokens })); now += Math.max(...batch.map((j) => j.tokens)); }
  return report(blocks, jobs, slots);
}
/** Gives a place to the next request as soon as it is free ("continuous batching"). */
export function rolling(jobs, slots) {
  const free = Array(slots).fill(0), blocks = [];
  for (const j of jobs) { const row = free.reduce((b, t, i) => (Math.max(t, j.arrive) < Math.max(free[b], j.arrive) ? i : b), 0), from = Math.max(free[row], j.arrive); blocks.push({ id: j.id, row, from, to: from + j.tokens }); free[row] = from + j.tokens; }
  return report(blocks, jobs, slots);
}
