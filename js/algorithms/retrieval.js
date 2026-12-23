// Searching texts: the keyword score BM25, the mean of word arrows, and how two rankings are combined.
export const words = (text) => text.toLowerCase().match(/[a-z0-9]+/g) || [];
const count = (list) => { const m = new Map(); for (const w of list) m.set(w, (m.get(w) || 0) + 1); return m; };

/** BM25 (S. Robertson and others, 1994). A rare word counts more, repetitions count less and less, and long texts get a small penalty. */
export function keywords(texts, { k = 1.2, b = 0.75 } = {}) {
  const docs = texts.map((t) => count(words(t))), long = docs.map((d) => [...d.values()].reduce((a, c) => a + c, 0)), mean = long.reduce((a, c) => a + c, 0) / texts.length, holds = new Map();
  for (const d of docs) for (const w of d.keys()) holds.set(w, (holds.get(w) || 0) + 1);
  const rare = (w) => (holds.has(w) ? Math.log(1 + (texts.length - holds.get(w) + 0.5) / (holds.get(w) + 0.5)) : 0);
  const part = (w, i) => { const f = docs[i].get(w) || 0; return f ? (rare(w) * f * (k + 1)) / (f + k * (1 - b + (b * long[i]) / mean)) : 0; };
  return { rare, holds: (w) => holds.get(w) || 0, part, scores: (query) => { const q = [...new Set(words(query))]; return texts.map((_, i) => q.reduce((t, w) => t + part(w, i), 0)); } };
}
/** Places ordered by score, best first. Equal scores keep their order. */
export const ranked = (scores) => scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
/** Reciprocal rank fusion (G. Cormack and others, 2009): every ranking gives 1 / (60 + place). Texts with score 0 get nothing. */
export function fuse(lists, steady = 60) {
  const n = lists[0].length, out = Array(n).fill(0); for (const scores of lists) ranked(scores).forEach((i, place) => { if (scores[i] !== 0) out[i] += 1 / (steady + place + 1); }); return out;
}
/** The best place that one of the right texts reaches (0 is the top). */
export const place = (scores, right) => { const order = ranked(scores); return Math.min(...right.map((r) => order.indexOf(r))); };

/** The word arrows of meaning.bin: two numbers in every byte, each from -7 to 7. Returns word => arrow or null. */
export function wordArrows(buffer, list, size) {
  const bytes = new Uint8Array(buffer), at = new Map(list.map((w, i) => [w, i])), half = size / 2;
  return (word) => { const i = at.get(word); if (i === undefined) return null; const v = new Float32Array(size); for (let k = 0; k < half; k += 1) { const b = bytes[i * half + k]; v[2 * k] = (b >> 4) - 8; v[2 * k + 1] = (b & 15) - 8; } const n = Math.hypot(...v) || 1; return v.map((x) => x / n); };
}
/** Mean arrow of the words of a text; rare words weigh more. `look(word)` gives an arrow or null. */
export function meanArrow(text, look, weigh = () => 1) { let out = null, n = 0; for (const w of words(text)) { const v = look(w); if (!v) continue; const g = weigh(w); out ??= new Float32Array(v.length); for (let i = 0; i < v.length; i += 1) out[i] += g * v[i]; n += 1; } if (!out) return null; const len = Math.hypot(...out) || 1; return { arrow: out.map((x) => x / len), n }; }
export const cosine = (a, b) => { let t = 0; for (let i = 0; i < a.length; i += 1) t += a[i] * b[i]; return t; };

/** Cuts a book into pieces of `size` words. Each piece begins `lap` percent of its length before the last one ended. Size 0: one piece for each section. */
export function cut(sections, size, lap = 0) {
  const texts = sections.map(([title, text]) => `${title}. ${text}`); if (!size) return texts;
  const tokens = texts.join(' ').split(/\s+/), step = size - Math.floor((size * lap) / 100), out = []; for (let i = 0; i < Math.max(1, tokens.length - (size - step)); i += step) out.push(tokens.slice(i, i + size).join(' ')); return out;
}
