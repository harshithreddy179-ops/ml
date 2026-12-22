// NumPy's indexing and broadcasting rules, small enough to read.

/** One axis of an index: "2", "-1", "1:4", "::2", ":" . Returns {pick: positions, keep: does the axis survive}. */
export function parseAxis(text, length) {
  const t = text.trim();
  if (/^[+-]?\d+$/.test(t)) {
    const i = Number(t), at = i < 0 ? i + length : i;
    if (at < 0 || at >= length) throw new Error(`index ${i} is out of bounds for an axis of length ${length}`);
    return { pick: [at], keep: false };
  }
  const parts = t.split(':').map((p) => p.trim());
  if (parts.length < 2 || parts.length > 3 || parts.some((p) => p && !/^[+-]?\d+$/.test(p))) throw new Error(t ? `“${t}” is not a number or a slice` : 'An index is missing beside the comma');
  const [a, b, c] = parts.map((p) => (p ? Number(p) : null));
  const step = c ?? 1;
  if (step === 0) throw new Error('a slice step cannot be zero');
  const lo = step > 0 ? 0 : -1, hi = step > 0 ? length : length - 1;
  const fit = (v, otherwise) => (v === null ? otherwise : Math.min(hi, Math.max(lo, v < 0 ? v + length : v)));
  const from = fit(a, step > 0 ? lo : hi), to = fit(b, step > 0 ? hi : lo);
  const pick = [];
  for (let i = from; step > 0 ? i < to : i > to; i += step) pick.push(i);
  return { pick, keep: true };
}
/** A whole index such as "1:3, ::2" for an array of this shape. */
export function parseIndex(text, shape) {
  const parts = text.replace(/^\s*\[|\]\s*$/g, '').replace(/,\s*$/, '').split(',');
  if (parts.length > shape.length) throw new Error(`too many indices: the array has ${shape.length} axes`);
  const axes = shape.map((n, i) => (parts[i] === undefined ? { pick: Array.from({ length: n }, (_, k) => k), keep: true } : parseAxis(parts[i], n)));
  return { axes, shape: axes.filter((x) => x.keep).map((x) => x.pick.length) };
}
export const showShape = (shape) => (shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`);

/** Lines two shapes up from the right. Returns the shape, or the position from the right where they clash. */
export function broadcast(a, b) {
  const n = Math.max(a.length, b.length), out = [];
  for (let i = 1; i <= n; i += 1) {
    const x = a[a.length - i] ?? 1, y = b[b.length - i] ?? 1;
    if (x !== y && x !== 1 && y !== 1) return { ok: false, axis: i, x, y };
    out.unshift(x === 1 ? y : x);
  }
  return { ok: true, shape: out };
}
