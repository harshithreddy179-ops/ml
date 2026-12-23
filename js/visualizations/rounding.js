// How coarse may the numbers of a language model be? Rounds the million weights of the story writer on the device and lets it write.
import { h, s, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { tokenizer, readWeights, transformer, candidates, pick } from '../algorithms/transformer.js';
import { rounded, roundModel, GROUP } from '../algorithms/rounding.js';
import { rng } from '../algorithms/random.js';
import { scope, slider, segmented, layout, button, readouts, board, linear, num } from './kit.js';

const UNITS = [['table', 'The whole table'], ['row', 'Each row'], ['group', `Every ${GROUP} numbers`]], START = 'once upon a time there was a little', PIECES = 45, SHOWN = 'blocks.1.up.weight', ROW = 17;
const whole = (v) => Math.round(v).toLocaleString('en-US');

export default async function rounding({ bits: first = 8 } = {}) {
  const [file, facts, bytes] = await Promise.all([...['stories', 'rounding'].map((n) => fetch(`assets/data/${n}.json`).then((r) => r.json())), fetch('assets/data/stories-next.bin').then((r) => r.arrayBuffer())]);
  const weights = readWeights(bytes, file.layout), tok = tokenizer(file), sc = scope(), NEVER = [tok.mask, file.tokens.length], cols = file.layout.find(([n]) => n === SHOWN)[1][1];
  let bits = first, unit = 'row', model = null, memory = null, ids = [], scores = null, dice = rng(4);
  const now = () => facts.rows.find((r) => r.unit === unit && r.bits === bits), table = weights[SHOWN], row = table.slice(ROW * cols, (ROW + 1) * cols), widest = table.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

  /* One row of a real table, and the values that are allowed. */
  const ruler = board(sc, { label: 'The 128 numbers of one row, and the values that they are rounded to', height: 210, role: 'img', draw(g, w, hgt) {
    const x = linear(-widest, widest, 14, w - 14), top = 2 ** (bits - 1) - 1, y = hgt - 58, most = unit === 'table' ? widest : row.reduce((m, v) => Math.max(m, Math.abs(v)), 0), step = most / top, stack = new Map();
    const apart = x(step) - x(0); if (unit !== 'group') for (let k = -top; k <= top; k += 1) g.append(s('line', { class: 'level', 'stroke-opacity': Math.min(0.8, apart / 8).toFixed(2), x1: x(k * step), x2: x(k * step), y1: 10, y2: y + 10 }));
    row.forEach((v) => { const spot = Math.round(x(v) / 5), n = stack.get(spot) || 0; stack.set(spot, n + 1); g.append(s('circle', { class: 'grain', cx: spot * 5, cy: y - 4 - n * 5.2, r: 2.3 })); });
    const kept = rounded(unit === 'table' ? table : row, cols, bits, unit), mine = unit === 'table' ? kept.slice(ROW * cols, (ROW + 1) * cols) : kept; mine.forEach((v) => g.append(s('circle', { class: 'landed', cx: x(v), cy: y + 17, r: 3 })));
    g.append(s('line', { class: 'base', x1: 14, x2: w - 14, y1: y, y2: y }), ...[-widest, 0, widest].map((v, i) => s('text', { x: x(v), y: hgt - 8, 'text-anchor': ['start', 'middle', 'end'][i], 'font-size': 13 }, num(v, 2))));
  } });
  const chart = board(sc, { label: 'Surprise of the model against its size, for the three kinds of scale', height: 240, role: 'img', draw(g, w, hgt) {
    const x = linear(250, 1160, 40, w - 14), y = linear(3.4, 6, hgt - 30, 24), use = (u) => facts.rows.filter((r) => r.unit === u && r.loss < 6);
    g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [4, 5, 6].map((v) => [s('line', { x1: 40, x2: w - 14, y1: y(v), y2: y(v) }), s('text', { x: 34, y: y(v) + 4, 'text-anchor': 'end' }, String(v))]), [400, 600, 800, 1000].map((v) => s('text', { x: x(v), y: hgt - 11, 'text-anchor': 'middle' }, `${v} KB`)), s('text', { class: 'axis-name', x: 40, y: 12 }, 'surprise per piece')),
      ...UNITS.map(([u]) => s('path', { class: `size-line ${u === unit ? 'on' : ''}`, d: `M${use(u).map((r) => `${x(r.kb)} ${y(r.loss)}`).join('L')}` })), ...use(unit).map((r) => s('circle', { class: r.bits === bits ? 'curve-dot' : 'size-dot', cx: x(r.kb), cy: y(r.loss), r: r.bits === bits ? 6 : 3 })));
  } });
  const reads = readouts({ size: ['Size of the model', 'lead'], loss: ['Surprise per piece'], same: ['Same next piece'] }), say = h('p', { class: 'status', role: 'status' }), text = h('p', { class: 'tale' }), title = h('p', { class: 'pixel-name' });

  function begin() { model = transformer(roundModel(weights, file.layout, bits, unit), file, true); memory = model.fresh(); ids = tok.encode(START); scores = model.next(memory, ids).scores; dice = rng(4); }
  const paint = () => swap(text, h('span', { class: 'given' }, START), tok.decode(ids).slice(START.length).replace(/¶/g, ' '));
  const writer = sc.loop(text, () => { if (ids.length >= tok.encode(START).length + PIECES) return false; const id = pick(candidates(scores, { heat: 0.6, topP: 0.9, ban: NEVER }), dice); ids.push(id); scores = model.next(memory, [id]).scores; paint(); return true; });
  function change() {
    const r = now(), more = Math.exp(r.loss - facts.loss); writer.stop(); begin(); paint(); ruler.redraw(); chart.redraw(); writer.start();
    reads.set({ size: `${whole(r.kb)} KB`, loss: num(r.loss, 2), same: `${whole(100 * r.same)}%` });
    title.textContent = `What it writes with ${bits} bits`;
    const levels = 2 ** bits - 1;
    say.textContent = `${levels} allowed values. ${more < 1.02 ? `The model is ${num(facts.kb / r.kb, 1)} times smaller and reads as well as before.` : more < 1.25 ? `It is ${num(facts.kb / r.kb, 1)} times smaller. Before, it hesitated between ${whole(Math.exp(facts.loss))} pieces, now between ${whole(Math.exp(r.loss))}.` : more < 4 ? `Now it hesitates between ${whole(Math.exp(r.loss))} pieces in place of ${whole(Math.exp(facts.loss))}. You can see it in the text.` : 'This is too coarse. What the model had learned is gone.'}`;
    if (r.kb <= 560 && r.same >= 0.7 && labMilestone('rounding:small')) toast('A seventh of the size', 'With 4 bits and a scale for every row, the model still chooses the same next piece 7 times out of 10.');
  }
  const dials = [slider({ label: 'Bits for each number', min: 2, max: 8, step: 1, value: bits, format: (v) => String(v), oninput: (v) => { bits = v; change(); } }).el, segmented({ label: 'One scale for', show: true, value: unit, options: UNITS, onchange: (v) => { unit = v; change(); } }).el], side = [say, reads.el, h('p', { class: 'pixel-name' }, 'All settings: smaller to the left, better at the bottom'), chart.box];
  change();
  return { el: layout(h('div', { class: 'stack' }, dials, h('p', { class: 'pixel-name' }, 'One row of a table: 128 numbers on top, where they land below'), ruler.box, title, text, h('div', { class: 'btn-row' }, button('Write again', () => { const seed = dice() * 1e6; begin(); dice = rng(seed); writer.start(); }, 'quiet')), h('p', { class: 'fine' }, `With 32 bits for each number the model takes ${whole(facts.kb)} KB. The measurements come from ${facts.pages} pages that it had never seen.`)), side), destroy: sc.destroy };
}
