// The next token as a weighted draw. The first 300 candidates are kept with their words, the other 49,957 only as a list of [score, how many].

/** Returns the chances under a temperature, with everything outside top-k and top-p set to zero. */
export function draws({ scores, tail }, { heat = 1, topK = Infinity, topP = 1 } = {}) {
  const e = scores.map((v) => Math.exp(v / heat)), bins = [...tail].sort((a, b) => b[0] - a[0]).map(([v, n]) => [Math.exp(v / heat), n]), all = e.reduce((a, b) => a + b, 0) + bins.reduce((t, [v, n]) => t + v * n, 0);
  const plain = e.map((v) => v / all), rest = 1 - plain.reduce((a, b) => a + b, 0); let sum = 0, count = 0;
  const kept = plain.map((p) => { const ok = count < topK && sum < topP - 1e-9; if (ok) { sum += p; count += 1; } return ok; });
  let tailSum = 0; for (const [v, n] of bins) { if (count >= topK || sum + tailSum >= topP - 1e-9) break; const p = v / all, take = Math.min(n, topK - count, Math.ceil((topP - sum - tailSum) / p - 1e-9)); tailSum += p * take; count += take; }
  const whole = sum + tailSum;
  return { chance: plain.map((p, i) => (kept[i] ? p / whole : 0)), kept, plain, rest, tail: tailSum / whole, count, hesitation: Math.exp(-plain.reduce((t, p) => t + (p > 0 ? p * Math.log(p) : 0), 0) - bins.reduce((t, [v, n]) => t + n * (v / all > 0 ? (v / all) * Math.log(v / all) : 0), 0)) };
}
/** Draws one candidate: its place in the list, or -1 for one of the rare words. */
export function roll({ chance }, random) { let r = random(); for (let i = 0; i < chance.length; i += 1) { r -= chance[i]; if (r < 0) return i; } return -1; }
