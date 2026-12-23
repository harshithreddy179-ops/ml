// The small date translator: a GRU reads in both directions, another GRU writes, and attention connects them. Trained by training/train_dates.py.
import { softmax, attend } from './attention.js';
import { gru } from './memory.js';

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
