// Attention, the heart of the Transformer: with real word vectors, by hand in two dimensions, and why scores are divided.
import { h, s, add, swap, toast, plural } from '../dom.js';
import { labMilestone } from '../progress.js';
import { wordbook } from '../algorithms/wordbook.js';
import { attend, softmax, dot } from '../algorithms/attention.js';
import { rng, gaussian } from '../algorithms/random.js';
import { scope, slider, segmented, checkbox, readouts, board, handle, layout, button, linear, axes, num } from './kit.js';

const SAYINGS = [['turkey and greece are countries', 'turkey'], ['turkey with bread and butter', 'turkey'], ['the river bank was green', 'bank'], ['the bank gave them a loan', 'bank'], ['the cell phone is new', 'cell'], ['the cell of the body', 'cell'], ['workers left the plant and the factory', 'plant'], ['she watered the plant in the garden', 'plant']];
const percent = (v) => (v > 0 && v < 0.005 ? '<1%' : `${Math.round(100 * v)}%`);

export default async function attention({ tab = 'words' } = {}) {
  const [file, buffer] = await Promise.all([fetch('assets/data/vectors.json').then((r) => r.json()), fetch('assets/data/vectors.bin').then((r) => r.arrayBuffer())]);
  const book = wordbook(file, buffer), sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' });
  let text = SAYINGS[0][0], asks = 0, back = false, heat = 0.3;

  /* 1. Real words. Every word is its own query, key and value; the answer is added to the word, as in a Transformer block. */
  const known = () => text.trim().split(/\s+/).map((w) => w.replace(/^[^\p{L}\p{N}']+|[^\p{L}\p{N}']+$/gu, '')).filter(Boolean).map((w) => [w, book.find(w)]);
  function look() {
    const all = known(), words = all.filter(([, i]) => i >= 0).slice(0, 14); if (!words.length) return null; asks = Math.min(asks, words.length - 1);
    const V = words.map(([, i]) => book.row(i)), q = V[asks], shares = words.length < 2 || (back && !asks) ? words.map((_, i) => Number(i === asks)) : softmax(V.map((v, i) => (i === asks || (back && i > asks) ? -Infinity : dot(q, v))), heat);
    const alone = words.length < 2 || (back && !asks), after = q.map((v, d) => v + (alone ? 0 : shares.reduce((t, p, i) => t + p * V[i][d], 0))), skip = words.map(([, i]) => i), names = (v) => book.near(v, { skip, count: 5 }).map(([w]) => w);
    return { words, shares, alone, before: names(q), after: names(after), missing: all.filter(([, i]) => i < 0).map(([w]) => w) };
  }
  function wordsTab(own, dialling) {
    const input = h('input', { type: 'text', class: 'word-input', value: text, maxlength: 90, autocomplete: 'off', spellcheck: 'false', onchange: () => { text = input.value; asks = 0; wordsTab(true); } }), r = look();
    const pickWord = (i) => { asks = i; wordsTab(); main.querySelector('.ask[aria-pressed="true"]')?.focus(); };
    swap(main, h('label', { class: 'word-field' }, h('span', {}, 'A sentence'), input, r?.missing.length ? h('p', { class: 'field-note' }, `Left out, because they are not among the ${book.words.length.toLocaleString('en-US')} words: ${r.missing.join(', ')}.`) : null),
      r ? [h('p', { class: 'pixel-name' }, 'Which word looks around?'), h('div', { class: 'asks', role: 'group', 'aria-label': 'The word that looks around' }, r.words.map(([w], i) => h('button', { type: 'button', class: 'ask', 'aria-pressed': String(i === asks), onclick: () => pickWord(i) }, w))),
        h('p', { class: 'pixel-name' }, `Where “${r.words[asks][0]}” looks`), h('ol', { class: 'near-list looks' }, r.words.map(([w], i) => h('li', { class: i === asks ? 'self' : back && i > asks ? 'shut' : '' }, h('b', {}, w), h('span', { class: 'lane' }, h('i', { style: { width: `${100 * r.shares[i]}%` } })), h('span', { class: 'num' }, i === asks ? 'asks' : back && i > asks ? 'hidden' : percent(r.shares[i]))))),
        h('div', { class: 'before-after' }, h('div', {}, h('p', { class: 'pixel-name' }, `“${r.words[asks][0]}” alone is near`), h('p', {}, r.before.join(', '))), h('div', {}, h('p', { class: 'pixel-name' }, 'After looking around'), h('p', {}, h('b', {}, r.after.join(', ')))))] : h('p', {}, 'Type a sentence with common English words.'));
    const moved = r && r.after[0] !== r.before[0], top = r && r.shares.indexOf(Math.max(...r.shares)), verdict = !r ? '' : r.alone ? 'There is nothing else to look at, so the word stays as it was.' : `“${r.words[asks][0]}” takes most from “${r.words[top][0]}”. ${moved ? 'Its numbers have moved: its nearest words are different now. The sentence has settled what it means here.' : 'Its nearest word is still the same, but its numbers have moved a little.'}`;
    if (dialling) { side.querySelector('.status').textContent = verdict; return; } // keep the slider that is being moved
    swap(side, h('p', { class: 'status', role: 'status' }, verdict),
      h('p', { class: 'lab-name' }, 'Words with two meanings'), h('div', { class: 'btn-row' }, SAYINGS.map(([t, w]) => button(t, () => { text = t; asks = t.split(' ').indexOf(w); wordsTab(); }, 'quiet'))), slider({ label: 'Sharpness', min: 0.1, max: 1, step: 0.05, value: 1.1 - heat, format: (v) => (v > 0.85 ? 'one word' : v < 0.4 ? 'spread out' : 'medium'), oninput: (v) => { heat = 1.1 - v; wordsTab(false, true); } }).el,
      checkbox('Only look back (as a model that writes must)', back, (v) => { back = v; wordsTab(); }).el, h('p', { class: 'fine' }, 'Here a word is compared with the others exactly as it is. A real model first multiplies each word with three learned tables, which gives it a query, a key and a value.'));
    if (own && r && r.words.length >= 4 && labMilestone('attention:own')) toast('Your own sentence', 'You watched a word of your sentence borrow meaning from its neighbours.');
  }

  /* 2. By hand: two numbers per word, so that everything can be drawn. */
  const NAMES = ['river', 'loan', 'green', 'the']; let keys = [[0.4, 2.3], [2.4, 0.3], [-1.6, 1.4], [-0.5, -0.6]], query = [2, 2.4], sx = linear(0, 1, 0, 1), sy = sx;
  const clampTo = (v) => Math.max(-2.9, Math.min(2.9, v)), put = (k, x, y) => { if (k < 0) query = [clampTo(x), clampTo(y)]; else keys[k] = [clampTo(x), clampTo(y)]; hand(); };
  const grips = [-1, 0, 1, 2, 3].map((k) => handle(sc, { label: k < 0 ? 'Query' : NAMES[k], cls: k < 0 ? 'v-b' : 'v-a', move: (x, y) => put(k, sx.invert(x), sy.invert(y)), nudge: (dx, dy) => { const v = k < 0 ? query : keys[k]; put(k, v[0] + 0.1 * dx, v[1] + 0.1 * dy); } }));
  const field = board(sc, { label: 'The query, four words and the mixture', height: 400, over: grips.map((g) => g.node), draw(layer, w, hgt) {
    const pad = { l: 30, r: 12, t: 24, b: 40 }, side2 = Math.min(w - pad.l - pad.r, hgt - pad.t - pad.b), left = (w - side2) / 2; sx = linear(-3, 3, left, left + side2); sy = linear(-3, 3, hgt - pad.b, hgt - pad.b - side2); const r = attend(query, keys, keys), o = [sx(0), sy(0)];
    add(layer, [axes({ x: sx, y: sy, w: left + side2, hgt, pad: { ...pad, l: left, r: 0, t: hgt - pad.b - side2 }, xTicks: [-3, 0, 3], yTicks: [-3, 0, 3], xLabel: 'about money', yLabel: 'about water' }), keys.map((k, i) => [s('line', { class: `arrow a ${r.shares[i] < 0.08 ? 'thin' : ''}`, x1: o[0], y1: o[1], x2: sx(k[0]), y2: sy(k[1]) }), s('text', { class: 'map-word', x: sx(k[0]) + (k[0] < 0 ? -14 : 14), y: sy(k[1]) + (k[1] < 0 ? 18 : -10), 'text-anchor': k[0] < 0 ? 'end' : 'start', 'font-size': 14 }, NAMES[i])]), s('line', { class: 'arrow b', x1: o[0], y1: o[1], x2: sx(query[0]), y2: sy(query[1]) }), s('circle', { class: 'mark g3', cx: sx(r.mixed[0]), cy: sy(r.mixed[1]), r: 7 }), s('text', { class: 'glyph g3', x: sx(r.mixed[0]), y: sy(r.mixed[1]) + (query[1] > r.mixed[1] ? 24 : -14) }, 'mixture')]);
    grips.forEach((g, i) => { const v = i ? keys[i - 1] : query; g.put(sx(v[0]), sy(v[1]), `${i ? NAMES[i - 1] : 'Query of “bank”'}: ${num(v[0], 1)}, ${num(v[1], 1)}. Arrow keys move it.`); });
  } });
  grips.forEach((g) => g.wire(field.box));
  const steps = h('div', { class: 'att-table' }), told = h('p', { class: 'status', role: 'status' });
  function hand() {
    const r = attend(query, keys, keys), top = r.shares.indexOf(Math.max(...r.shares)), cell = (t, cls = 'num') => h('span', { class: cls }, t); field.redraw();
    swap(steps, ['word', 'q · k', '÷ √2', 'share'].map((t) => cell(t, 'th')), NAMES.map((n, i) => [h('b', {}, n), cell(num(r.raw[i], 2)), cell(num(r.scores[i], 2)), h('span', { class: 'share' }, h('i', { style: { width: `${100 * r.shares[i]}%` } }), h('span', { class: 'num' }, percent(r.shares[i])))]));
    told.textContent = `“bank” asks with the orange arrow. “${NAMES[top]}” points most nearly the same way and gets ${percent(r.shares[top])}. The mixture lies between the words, pulled by their shares: ${num(r.mixed[0], 2)} about money, ${num(r.mixed[1], 2)} about water.`;
    if (r.shares[top] > 0.95 && labMilestone('attention:sharp')) toast('All eyes on one word', 'You turned and stretched the query until one word got more than 95%.');
  }

  /* 3. Why the scores are divided by the square root of the size. */
  let size = 4, seed = 5;
  const bars = board(sc, { label: 'Shares of eight random keys, with and without dividing', height: 300, role: 'img', draw(layer, w, hgt) {
    const { plain, calm } = draws(), pad = { l: 44, r: 10, t: 26, b: 42 }, x = linear(0, 8, pad.l, w - pad.r), y = linear(0, 1, hgt - pad.b, pad.t), wide = (x(1) - x(0)) * 0.36;
    add(layer, [axes({ x: (v) => x(v - 0.5), y, w, hgt, pad, xTicks: [1, 2, 3, 4, 5, 6, 7, 8], yTicks: [0, 0.5, 1], fy: (v) => `${100 * v}%`, xLabel: 'Eight words with random numbers', yLabel: 'Share' }), plain.map((v, i) => s('rect', { class: 'px-b', x: x(i + 0.5) - wide - 1, width: wide, y: y(v), height: Math.max(1, y(0) - y(v)) })), calm.map((v, i) => s('rect', { class: 'px-a', x: x(i + 0.5) + 1, width: wide, y: y(v), height: Math.max(1, y(0) - y(v)) }))]);
  } });
  function draws() { const random = rng(seed), vec = () => Array.from({ length: size }, () => gaussian(random)), q = vec(), k = Array.from({ length: 8 }, vec), raw = k.map((v) => dot(q, v)); return { raw, plain: softmax(raw), calm: softmax(raw.map((v) => v / Math.sqrt(size))) }; }
  const most = readouts({ plain: ['Largest share, not divided', 'lead'], calm: ['Largest share, divided', 'whole'], raw: ['Largest score', 'whole'] }), why = h('p', { class: 'status', role: 'status' });
  function scale() { const d = draws(); bars.redraw(); most.set({ plain: percent(Math.max(...d.plain)), calm: percent(Math.max(...d.calm)), raw: num(Math.max(...d.raw), 1) }); why.textContent = size < 16 ? 'With few numbers per word both ways are similar. Give the words more numbers.' : Math.max(...d.plain) > 0.9 ? 'Without dividing, one word takes nearly everything, by pure chance. Softmax is then so flat that hardly any slope is left to learn from.' : 'More numbers per word mean larger scores: their typical size grows with the square root of the number of terms.'; }

  const open = (v) => { tab = v; if (v === 'words') wordsTab(); else if (v === 'hand') { swap(main, field.box, h('p', { class: 'key' }, h('span', { class: 'k1' }, '— query of “bank”'), h('span', { class: 'k0' }, '— keys (here also the values)'), h('span', {}, 'Drag any arrow'))); swap(side, steps, told, h('div', { class: 'btn-row' }, button('Turn to water', () => { query = [0.3, 2.6]; hand(); }), button('Turn to money', () => { query = [2.6, 0.3]; hand(); }), button('Ask timidly', () => { query = query.map((q) => q * 0.4); hand(); }))); hand(); }
    else { swap(main, bars.box, h('p', { class: 'key' }, h('span', { class: 'k1' }, '■ scores as they are'), h('span', { class: 'k0' }, '■ divided by √d'))); swap(side, most.el, why, slider({ label: 'Numbers per word (d)', min: 1, max: 10, step: 1, value: Math.log2(size), format: (k) => String(2 ** k), oninput: (k) => { size = 2 ** k; scale(); } }).el, h('div', { class: 'btn-row' }, button('New random numbers', () => { seed += 1; scale(); })), h('p', { class: 'fine' }, `All ${plural(8, 'word')} are equally good here: any favourite is an accident.`)); scale(); } };
  open(tab);
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'View', options: [['words', 'Real words'], ['hand', 'By hand'], ['why', 'Why divide?']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
