// Do 70% predictions come true 70% of the time? Items are { p, y }.
/** Equal-width bins: average prediction, share that came true, and size. */
export function bins(items, count = 10) {
  const out = Array.from({ length: count }, () => ({ p: 0, y: 0, n: 0 }));
  for (const { p, y } of items) { const b = out[Math.min(count - 1, Math.floor(p * count))]; b.p += p; b.y += y; b.n += 1; }
  return out.map((b) => (b.n ? { p: b.p / b.n, y: b.y / b.n, n: b.n } : b));
}
/** Expected calibration error: the average gap between promise and truth, weighted by bin size. */
export const ece = (items, count = 10) => bins(items, count).reduce((t, b) => t + (b.n ? (b.n / items.length) * Math.abs(b.p - b.y) : 0), 0);
export const brier = (items) => items.reduce((t, { p, y }) => t + (p - y) ** 2, 0) / items.length;

const logit = (p) => { const q = Math.min(1 - 1e-7, Math.max(1e-7, p)); return Math.log(q / (1 - q)); };
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
/** Platt scaling: a logistic curve through the log-odds, fitted with Newton steps. */
export function platt(items) {
  let a = 1, b = 0;
  for (let k = 0; k < 50; k += 1) {
    let ga = 0, gb = 0, haa = 1e-9, hab = 0, hbb = 1e-9;
    for (const { p, y } of items) { const x = logit(p), q = sigmoid(a * x + b), w = q * (1 - q); ga += (q - y) * x; gb += q - y; haa += w * x * x; hab += w * x; hbb += w; }
    const det = haa * hbb - hab * hab, da = (hbb * ga - hab * gb) / det, db = (haa * gb - hab * ga) / det;
    a -= da; b -= db; if (Math.abs(da) + Math.abs(db) < 1e-10) break;
  }
  return Object.assign((p) => sigmoid(a * logit(p) + b), { a, b });
}
/** Isotonic regression by pooling neighbours that are in the wrong order. Returns a step function. */
export function isotonic(items) {
  const blocks = [];
  for (const { p, y } of [...items].sort((u, v) => u.p - v.p)) {
    const last = blocks[blocks.length - 1];
    if (last && last.hi === p) { last.sum += y; last.n += 1; } else blocks.push({ sum: y, n: 1, lo: p, hi: p });
  }
  const out = [];
  for (const b of blocks) { out.push({ ...b }); while (out.length > 1) { const v = out[out.length - 1], u = out[out.length - 2]; if (u.sum / u.n < v.sum / v.n) break; out.pop(); u.sum += v.sum; u.n += v.n; u.hi = v.hi; } }
  const say = (p) => { let q = out[0]; for (let i = 0; i < out.length; i += 1) { const b = out[i]; if (p >= b.lo) q = b; if (p <= b.hi) break; const next = out[i + 1]; if (next && p < next.lo) return b.sum / b.n + ((p - b.hi) / (next.lo - b.hi)) * (next.sum / next.n - b.sum / b.n); } return q.sum / q.n; };
  return Object.assign(say, { blocks: out });
}
