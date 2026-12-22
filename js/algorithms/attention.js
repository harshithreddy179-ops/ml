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

/** Sinusoidal positions (Vaswani and others, 2017): pairs of sine and cosine, each pair slower than the one before. */
export const speed = (pair, size, base = 10000) => base ** ((-2 * pair) / size);
export const placeCode = (pos, size, base) => Array.from({ length: size }, (_, i) => { const a = pos * speed(i >> 1, size, base); return i % 2 ? Math.cos(a) : Math.sin(a); });
/** Rotary positions (Su and others, 2021): turn each pair of numbers by an angle that grows with the position. */
export const turned = (v, pos, base = 10000) => v.map((_, i) => { const a = pos * speed(i >> 1, v.length, base), j = i - (i % 2), c = Math.cos(a), s = Math.sin(a); return i % 2 ? v[j] * s + v[j + 1] * c : v[j] * c - v[j + 1] * s; });

/** The small date translator: a GRU reads in both directions, another GRU writes, and attention connects them. */
const sig = (z) => 1 / (1 + Math.exp(-z));
/** One step of a GRU in PyTorch's layout: update weights hold the reset gate, the update gate and the new content. */
export function gru(x, h, { ih, bih, hh, bhh }) {
  const H = h.length, X = x.length, part = (g, j) => { let a = bih[g * H + j]; const row = (g * H + j) * X; for (let i = 0; i < X; i += 1) a += ih[row + i] * x[i]; return a; }, past = (g, j) => { let a = bhh[g * H + j]; const row = (g * H + j) * H; for (let i = 0; i < H; i += 1) a += hh[row + i] * h[i]; return a; };
  const out = new Float32Array(H), gate = new Float32Array(H);
  for (let j = 0; j < H; j += 1) { const r = sig(part(0, j) + past(0, j)), z = sig(part(1, j) + past(1, j)), n = Math.tanh(part(2, j) + r * past(2, j)); out[j] = (1 - z) * n + z * h[j]; gate[j] = z; }
  return Object.assign(out, { gate });
}
export function translator(file, unpack) {
  const p = Object.fromEntries(Object.entries(file.parts).map(([k, v]) => [k, unpack(v)])), H = file.parts['begin.weight'].shape[0];
  const cell = (name) => ({ ih: p[`${name.replace('*', 'weight_ih')}`], bih: p[`${name.replace('*', 'bias_ih')}`], hh: p[`${name.replace('*', 'weight_hh')}`], bhh: p[`${name.replace('*', 'bias_hh')}`] });
  const right = cell('encoder.*_l0'), left = { ih: p['encoder.weight_ih_l0_reverse'], bih: p['encoder.bias_ih_l0_reverse'], hh: p['encoder.weight_hh_l0_reverse'], bhh: p['encoder.bias_hh_l0_reverse'] }, writer = cell('decoder.*');
  const times = (W, b, x, rows) => Array.from({ length: rows }, (_, j) => { let t = b ? b[j] : 0; for (let i = 0; i < x.length; i += 1) t += W[j * x.length + i] * x[i]; return t; });
  const clean = (text) => [...text.toLowerCase()].map((c) => (file.input.includes(c) ? c : ' ')).join('').slice(0, file.long);
  /** Returns the answer and, for each written character, where the model looked. `covered` hides characters of the input. */
  return function translate(text, covered = new Set()) {
    const seen = clean(text), ids = [...seen.padEnd(file.long)].map((c, i) => file.input.indexOf(covered.has(i) ? ' ' : c)), reads = ids.map((id) => p['read.weight'].subarray(id * 16, id * 16 + 16));
    const forth = [], back = []; let h = new Float32Array(H);
    for (const x of reads) forth.push(h = gru(x, h, right));
    h = new Float32Array(H); for (const x of [...reads].reverse()) back.unshift(h = gru(x, h, left));
    const notes = forth.map((f, i) => [...f, ...back[i]]); let state = Float32Array.from(times(p['begin.weight'], p['begin.bias'], notes.at(-1), H), Math.tanh), said = file.output.indexOf('^'), answer = '';
    const looks = [], sure = [];
    for (let k = 0; k < 10; k += 1) {
      const query = times(p['query.weight'], null, state, 2 * H), { shares, mixed } = attend(query, notes, notes, { scaled: false });
      state = gru([...p['said.weight'].subarray(said * 12, said * 12 + 12), ...mixed], state, writer);
      const chance = softmax(times(p['out.weight'], p['out.bias'], [...state, ...mixed], file.output.length)); said = chance.indexOf(Math.max(...chance)); answer += file.output[said]; looks.push(shares); sure.push(chance[said]);
    }
    return { seen, answer, looks, sure };
  };
}

/** How much of the first input is left after each step. A plain recurrent cell multiplies again and again; an LSTM keeps a separate store with a forget gate. */
export function fading({ weight = 0.8, keep = 0.98, steps = 30 }) {
  const plain = [1], store = [1];
  for (let t = 1; t < steps; t += 1) { plain.push(plain[t - 1] * weight); store.push(store[t - 1] * keep); }
  return { plain, store };
}
/** An LSTM cell with a single number of memory, worked by hand: gates are 0 or 1 at every step. */
export function byHand(tape, gates) {
  let cell = 0; return tape.map((v, t) => { const g = gates[t]; cell = (g.keep ? cell : 0) + (g.write ? v : 0); return { cell, out: g.read ? cell : null }; });
}
