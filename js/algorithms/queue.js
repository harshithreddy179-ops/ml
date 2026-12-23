// One line of people, several servers: how long does everybody wait?
/** `rate` people a second arrive at random, each needs `seconds`. Returns one entry for each person. */
export function serve({ rate, seconds, servers = 1, people }, random) {
  const free = Array(servers).fill(0), out = []; let clock = 0;
  for (let i = 0; i < people; i += 1) {
    clock += -Math.log(1 - random()) / rate; let who = 0; for (let k = 1; k < servers; k += 1) if (free[k] < free[who]) who = k;
    const start = Math.max(clock, free[who]); free[who] = start + seconds; out.push({ came: clock, start, end: free[who], who });
  }
  return out;
}
export const waits = (log) => log.map((p) => p.end - p.came).sort((a, b) => a - b);
export const percentile = (sorted, p) => sorted[Math.min(sorted.length - 1, Math.floor((sorted.length * p) / 100))];
/** The mean time in the system if work of fixed length meets random arrivals (one server). */
export const expected = (rate, seconds) => { const busy = rate * seconds; return busy >= 1 ? Infinity : seconds + (busy * seconds) / (2 * (1 - busy)); };
