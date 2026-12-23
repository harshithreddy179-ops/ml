// Is one model really better? Tests for two models that answered the same questions, and for lucky seeds.
export function table(a, b) { let both = 0, onlyA = 0, onlyB = 0, none = 0; for (let i = 0; i < a.length; i += 1) { if (a[i] && b[i]) both += 1; else if (a[i]) onlyA += 1; else if (b[i]) onlyB += 1; else none += 1; } return { both, onlyA, onlyB, none }; }
/** How often would a fair coin give a split at least this uneven? */
export function coin(x, y) { const n = x + y, k = Math.max(x, y); if (!n) return 1; let log = -n * Math.LN2, sum = 0; const rows = []; for (let i = 0; i <= n; i += 1) { rows.push(log); log += Math.log(n - i) - Math.log(i + 1); } for (let i = k; i <= n; i += 1) sum += Math.exp(rows[i]); return Math.min(1, 2 * sum); }
/** Draws the same number of questions again and again, and returns the differences in percent, sorted. */
export function redraw(a, b, times, random) { const n = a.length, gap = a.map((v, i) => b[i] - v), out = []; for (let t = 0; t < times; t += 1) { let s = 0; for (let i = 0; i < n; i += 1) s += gap[Math.floor(random() * n)]; out.push((100 * s) / n); } return out.sort((p, q) => p - q); }
/** With this many runs of each, how often does the mean of `a` come out ahead of the mean of `b`? */
export function upsets(a, b, runs, times, random) { let wins = 0; const mean = (v) => { let s = 0; for (let i = 0; i < runs; i += 1) s += v[Math.floor(random() * v.length)]; return s / runs; }; for (let t = 0; t < times; t += 1) { const p = mean(a), q = mean(b); wins += p > q ? 1 : p === q ? 0.5 : 0; } return wins / times; }
