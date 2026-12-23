// Runs the two mini-transformers of this site: four blocks, four heads, one million numbers. Trained by training/train_stories.py.
import { softmax } from './attention.js';

/** Byte pair encoding: start with single characters and apply the learned joins in order. */
export function tokenizer({ tokens, merges }) {
  const rank = new Map(merges.map((m, i) => [m, i])), number = new Map(tokens.map((t, i) => [t, i]));
  const clean = (text) => text.toLowerCase().replace(/[“”]/g, '"').replace(/[‘’]/g, "'").replace(/[–—]/g, '-').replace(/\s+/g, ' ').replace(/[^a-z0-9 .,;:!?'"¶-]/g, '');
  /** Every stage of the joining for one word, from letters to tokens. */
  function stages(word) {
    let parts = [...word]; const out = [parts];
    for (;;) {
      let best = Infinity, pair = null;
      for (let i = 0; i + 1 < parts.length; i += 1) { const r = rank.get(`${parts[i]}\t${parts[i + 1]}`); if (r !== undefined && r < best) { best = r; pair = [parts[i], parts[i + 1]]; } }
      if (!pair) return out;
      const next = []; for (let i = 0; i < parts.length; i += 1) if (parts[i] === pair[0] && parts[i + 1] === pair[1]) { next.push(pair[0] + pair[1]); i += 1; } else next.push(parts[i]);
      parts = next; out.push(parts);
    }
  }
  const words = (text) => clean(text).match(/ ?[a-z0-9']+| ?[^a-z0-9' ]| /g) || [];
  return { clean, stages, words, encode: (text) => words(text).flatMap((w) => stages(w).at(-1)).map((t) => number.get(t)).filter((n) => n !== undefined), decode: (ids) => ids.map((i) => tokens[i] ?? '').join(''), token: (i) => tokens[i], id: (t) => number.get(t), mask: tokens.length };
}

/** Weights are stored as signed bytes with one scale per row. */
export function readWeights(buffer, layout) {
  const parts = {}; let at = 0;
  for (const [name, shape] of layout) {
    const rows = shape.length === 2 ? shape[0] : 1, cols = shape.length === 2 ? shape[1] : shape[0], scale = new Float32Array(buffer, at, rows); at += rows * 4;
    const whole = new Int8Array(buffer, at, rows * cols), out = new Float32Array(rows * cols); at += rows * cols; at += (4 - (at % 4)) % 4;
    for (let r = 0; r < rows; r += 1) for (let c = 0; c < cols; c += 1) out[r * cols + c] = whole[r * cols + c] * scale[r];
    parts[name] = out;
  }
  return parts;
}

export function transformer(p, { long, wide, heads, deep }, causal) {
  const size = wide / heads, root = Math.sqrt(size);
  function norm(x, w, b) { let m = 0, v = 0; for (let i = 0; i < wide; i += 1) m += x[i]; m /= wide; for (let i = 0; i < wide; i += 1) v += (x[i] - m) ** 2; const s = 1 / Math.sqrt(v / wide + 1e-5), out = new Float32Array(wide); for (let i = 0; i < wide; i += 1) out[i] = (x[i] - m) * s * w[i] + b[i]; return out; }
  function times(W, b, x, rows) { const out = new Float32Array(rows), n = x.length; for (let r = 0; r < rows; r += 1) { let t = b[r]; const at = r * n; for (let i = 0; i < n; i += 1) t += W[at + i] * x[i]; out[r] = t; } return out; }
  const part = (l, name) => p[`blocks.${l}.${name}`];
  const logits = (x) => { const y = norm(x, p['norm.weight'], p['norm.bias']), n = p['words.weight'].length / wide, out = new Float32Array(n), E = p['words.weight']; for (let r = 0; r < n; r += 1) { let t = 0; const at = r * wide; for (let i = 0; i < wide; i += 1) t += E[at + i] * y[i]; out[r] = t; } return out; };
  const begin = (id, pos, off) => { const x = new Float32Array(wide), here = off?.has('places') ? 0 : 1; for (let i = 0; i < wide; i += 1) x[i] = p['words.weight'][id * wide + i] + here * p['places.weight'][pos * wide + i]; return x; };
  /** One block for the positions `from` and later. `store` keeps the keys and values of everything read so far. Parts in `off` add nothing. */
  function block(l, xs, store, off) {
    const looking = !off?.has(`look${l}`), thinking = !off?.has(`think${l}`); if (!looking && !thinking) return { out: xs, looks: [] };
    const from = store.k.length, q = [];
    if (looking) for (const x of xs) { const all = times(part(l, 'qkv.weight'), part(l, 'qkv.bias'), norm(x, part(l, 'norm1.weight'), part(l, 'norm1.bias')), 3 * wide); q.push(all.subarray(0, wide)); store.k.push(all.subarray(wide, 2 * wide)); store.v.push(all.subarray(2 * wide)); }
    const looks = [], out = xs.map((x, t) => {
      let y = x;
      if (looking) {
        const upto = causal ? from + t + 1 : store.k.length, mixed = new Float32Array(wide), mine = [];
        for (let h = 0; h < heads; h += 1) {
          const scores = []; for (let s = 0; s < upto; s += 1) { let d = 0; const k = store.k[s]; for (let i = h * size; i < (h + 1) * size; i += 1) d += q[t][i] * k[i]; scores.push(d / root); }
          const share = softmax(scores); mine.push(share); for (let s = 0; s < upto; s += 1) { const v = store.v[s]; for (let i = h * size; i < (h + 1) * size; i += 1) mixed[i] += share[s] * v[i]; }
        }
        looks.push(mine);
        const a = times(part(l, 'join.weight'), part(l, 'join.bias'), mixed, wide); y = x.map((v, i) => v + a[i]);
      }
      if (!thinking) return y;
      const up = times(part(l, 'up.weight'), part(l, 'up.bias'), norm(y, part(l, 'norm2.weight'), part(l, 'norm2.bias')), 4 * wide); for (let i = 0; i < up.length; i += 1) if (up[i] < 0) up[i] = 0;
      const b = times(part(l, 'down.weight'), part(l, 'down.bias'), up, wide); return y.map((v, i) => v + b[i]);
    });
    return { out, looks };
  }
  const fresh = () => ({ ids: [], store: Array.from({ length: deep }, () => ({ k: [], v: [] })) });
  function read(memory, ids) { let xs = ids.map((id, i) => begin(id, memory.ids.length + i)); const looks = []; for (let l = 0; l < deep; l += 1) { const r = block(l, xs, memory.store[l]); xs = r.out; looks.push(r.looks); } memory.ids.push(...ids); return { xs, looks }; }
  return {
    long, fresh,
    /** Reads more tokens and returns the scores for the one that follows. Old work is kept (a "key-value cache"). */
    next(memory, ids) {
      if (memory.ids.length + ids.length > long) { const kept = [...memory.ids, ...ids].slice(-(long >> 1)); Object.assign(memory, fresh()); return this.next(memory, kept); }
      const { xs, looks } = read(memory, ids); return { scores: logits(xs.at(-1)), looks };
    },
    /** Reads everything at once and returns the scores for one place. */
    at(ids, place) { const { xs, looks } = read(fresh(), ids.slice(0, long)); return { scores: logits(xs[place]), looks }; },
    /** Reads a page and says for every piece after the first how surprised it was, and what it had expected: [{ loss, best: [[id, probability], ...] }, ...]. */
    survey(ids, off = new Set()) {
      let xs = ids.slice(0, long).map((id, i) => begin(id, i, off)); for (let l = 0; l < deep; l += 1) xs = block(l, xs, { k: [], v: [] }, off).out;
      return xs.slice(0, -1).map((x, i) => { const chance = softmax(Array.from(logits(x))), best = []; chance.forEach((c, id) => { if (best.length < 3 || c > best[2][1]) { best.push([id, c]); best.sort((a, b) => b[1] - a[1]); best.length = Math.min(3, best.length); } }); return { loss: -Math.log(chance[ids[i + 1]]), best }; });
    },
  };
}

/** The usual ways to choose from the scores. Returns [[id, probability]], best first. */
export function candidates(scores, { heat = 1, topK = Infinity, topP = 1, ban = [] } = {}) {
  const ranked = Array.from(softmax(Array.from(scores, (s, i) => (ban.includes(i) ? -Infinity : s)), Math.max(0.01, heat)), (p, i) => [i, p]).sort((a, b) => b[1] - a[1]);
  let kept = ranked.slice(0, Math.min(topK, ranked.length)), sum = 0;
  if (topP < 1) { const all = kept.reduce((t, [, p]) => t + p, 0); let n = 0; while (n < kept.length && sum < topP * all) { sum += kept[n][1]; n += 1; } kept = kept.slice(0, n); }
  const total = kept.reduce((t, [, p]) => t + p, 0);
  return kept.map(([i, p]) => [i, p / total]);
}
export function pick(list, random) { let r = random(); for (const [i, p] of list) { r -= p; if (r <= 0) return i; } return list.at(-1)[0]; }
