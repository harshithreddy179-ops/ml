// LoRA (E. Hu and others, 2021): a trained table stays as it is, and a narrow detour of two small tables is added to it.
const TIMES = { qkv: [1, 3], join: [1, 1], up: [1, 4], down: [4, 1] };                      // numbers in and out of each table, in units of the model's width

/** Reads voices.bin: for every voice, block and table first A (width rows, "in" columns), then B turned round (width rows, "out" columns), one byte for each number and one scale for each row. */
export function readDetours(buffer, { width, tables, voices }, { wide, deep }) {
  let at = 0; const strip = (n) => { const scale = new Float32Array(buffer, at, width); at += 4 * width; const whole = new Int8Array(buffer, at, width * n), out = new Float32Array(width * n); at += width * n; for (let r = 0; r < width; r += 1) for (let c = 0; c < n; c += 1) out[r * n + c] = whole[r * n + c] * scale[r]; return out; };
  return voices.map(() => Object.fromEntries(Array.from({ length: deep }, (_, l) => tables.map((t) => { const [i, o] = TIMES[t].map((k) => k * wide); return [`blocks.${l}.${t}.weight`, { a: strip(i), b: strip(o), in: i, out: o }]; })).flat()));
}
/** What a detour adds to its table: B times A, with "out" rows and "in" columns. */
export function change({ a, b, in: n, out: m }, share = 1, into = new Float32Array(m * n)) {
  const width = a.length / n; for (let k = 0; k < width; k += 1) for (let r = 0; r < m; r += 1) { const f = share * b[k * m + r]; if (f) for (let c = 0; c < n; c += 1) into[r * n + c] += f * a[k * n + c]; } return into;
}
/** The tables of the model with some detours mixed in. Tables without a detour are shared, not copied. shares: one number for each voice. */
export function blend(base, detours, shares) {
  const used = shares.map((v, i) => [v, detours[i]]).filter(([v]) => v), out = { ...base }; if (!used.length) return out;
  for (const name of Object.keys(detours[0])) { const table = Float32Array.from(base[name]); used.forEach(([v, d]) => change(d[name], v, table)); out[name] = table; }
  return out;
}
export const size = (detour) => Object.values(detour).reduce((t, d) => t + d.a.length + d.b.length, 0);
