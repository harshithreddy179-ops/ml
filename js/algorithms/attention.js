// Attention: compare a query with every key, turn the scores into shares, and mix the values.

export function softmax(scores, heat = 1) {
  const top = Math.max(...scores), e = scores.map((s) => (s === -Infinity ? 0 : Math.exp((s - top) / heat))), sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}
export const dot = (a, b) => { let t = 0; for (let i = 0; i < a.length; i += 1) t += a[i] * b[i]; return t; };

/** Scores, shares and the mixture for one query. `open` says which keys may be looked at. */
export function attend(query, keys, values, { scaled = true, heat = 1, open = () => true } = {}) {
  const root = scaled ? Math.sqrt(query.length) : 1, raw = keys.map((k) => dot(query, k)), scores = raw.map((v, i) => (open(i) ? v / root : -Infinity)), shares = softmax(scores, heat);
  return { raw, scores, shares, mixed: Array.from(values[0], (_, d) => values.reduce((t, v, i) => t + shares[i] * v[d], 0)) };
}
