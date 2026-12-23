// Real word vectors: look up neighbours, calculate with meanings, and see pairs of words on a flat map.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { wordbook } from '../algorithms/wordbook.js';
import { pca, project } from '../algorithms/components.js';
import { scope, segmented, board, layout, button, linear, arrow, beside, num } from './kit.js';
import { glyph } from './plane.js';

export const SUMS = [['man', 'king', 'woman'], ['Japan', 'Tokyo', 'India'], ['walk', 'walked', 'swim'], ['big', 'bigger', 'cold'], ['possible', 'impossible', 'honest'], ['France', 'Paris', 'Italy'], ['man', 'doctor', 'woman']];
const NOTES = { 'France,Paris,Italy': 'Wrong: the capital of Italy is Rome. Vectors come from how words are used, not from an atlas, and sometimes the sum lands next to the wrong neighbour.', 'man,doctor,woman': 'This is a prejudice, not a fact. In the texts of the web, “nurse” stands near “woman” more often, and the vectors have copied that. A system that sorts applications with such vectors would copy it too.' };
export const MAPS = {
  capitals: { name: 'Capitals', pairs: 'France Paris Germany Berlin Spain Madrid Japan Tokyo India Delhi China Beijing Russia Moscow Egypt Cairo Greece Athens', says: 'Every arrow goes from a country to its capital. Nobody told the vectors what a capital is, and yet the arrows point much the same way.' },
  past: { name: 'Past tense', pairs: 'walk walked play played turn turned swim swam eat ate take took write wrote', says: 'Every arrow goes from now to the past. Regular and irregular verbs take a similar step.' },
  young: { name: 'Male and female', pairs: 'man woman king queen brother sister uncle aunt father mother son daughter boy girl', says: 'Every arrow goes from the male word to the female one.' },
  themes: { name: 'Themes', groups: ['apple banana mango lemon tomato bread', 'cat dog horse rabbit lion fox', 'doctor nurse teacher farmer actor lawyer', 'happy sad angry nervous proud excited'], says: 'Food, animals, jobs and feelings. Words of one theme gather, because they appear next to the same other words.' },
};

export default async function wordmap({ tab = 'near', word = 'river' } = {}) {
  const [file, buffer] = await Promise.all([fetch('assets/data/vectors.json').then((r) => r.json()), fetch('assets/data/vectors.bin').then((r) => r.arrayBuffer())]);
  const book = wordbook(file, buffer), sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }); let trio = [...SUMS[0]], kind = 'capitals', now = word;
  const list = h('datalist', { id: 'word-list' }, book.words.slice(0, 900).map((w) => h('option', { value: w })));
  const field = (label, value, onword) => { const note = h('p', { class: 'field-note', role: 'status' }), input = h('input', { type: 'text', class: 'word-input', value, list: 'word-list', autocomplete: 'off', autocapitalize: 'none', spellcheck: 'false', maxlength: 24, onchange: () => { const i = book.find(input.value); note.textContent = i < 0 && input.value.trim() ? `“${input.value.trim()}” is not among these ${book.words.length.toLocaleString('en-US')} words.` : ''; if (i >= 0) { input.value = book.words[i]; onword(book.words[i]); } } }); return h('label', { class: 'word-field' }, h('span', {}, label), input, note); };
  const rows = (found, onword) => h('ol', { class: 'near-list' }, found.map(([w, c]) => h('li', {}, h('button', { type: 'button', onclick: () => onword(w) }, w), h('span', { class: 'lane' }, h('i', { style: { width: `${Math.max(0, 100 * c)}%` } })), h('span', { class: 'num' }, num(c, 2)))));

  function nearest() {
    const show = (w) => { now = w; nearest(); }, i = book.find(now), found = book.near(book.row(i), { skip: [i], count: 10 });
    const strip = h('div', { class: 'number-strip', role: 'img', 'aria-label': `The 64 numbers of ${now}` }, [...book.row(i)].map((v) => h('i', { style: { background: `color-mix(in srgb, var(${v > 0 ? '--amber' : '--cobalt'}) ${Math.min(100, Math.round(Math.abs(v) * 330))}%, var(--sheet))` } })));
    swap(main, field('A word', now, show), h('p', { class: 'pixel-name' }, `“${now}” as 64 numbers`), strip, h('p', { class: 'pixel-name' }, 'The ten nearest words'), rows(found, show));
    swap(side, h('p', { class: 'status', role: 'status' }, `The nearest word to “${now}” is “${found[0][0]}”.`), h('p', {}, 'The computer knows nothing about these words except which other words stood around them in a huge collection of web pages, encyclopedia articles, film subtitles and news. Words with the same company get similar numbers.'), h('p', {}, 'The value is the cosine: 1 means the same direction, 0 means nothing in common. Press a word to travel on.'), h('div', { class: 'btn-row' }, ['happy', 'doctor', 'bank', 'apple', 'summer'].map((w) => button(w, () => show(w)))));
  }
  function sums() {
    const ids = trio.map(book.find), found = book.analogy(...ids, 5), key = trio.join(','), set = (k) => (w) => { trio[k] = w; sums(); }, travel = (w) => { tab = 'near'; now = w; tabs.set('near'); nearest(); };
    swap(main, h('div', { class: 'sum-fields' }, field('This word', trio[0], set(0)), field('is to this one', trio[1], set(1)), field('as this one', trio[2], set(2))), h('p', { class: 'sum-line' }, h('b', {}, trio[1]), ' − ', h('b', {}, trio[0]), ' + ', h('b', {}, trio[2]), ' ≈ ', h('b', { class: 'sum-answer' }, found[0][0])), rows(found, travel));
    swap(side, h('p', { class: 'status', role: 'status' }, NOTES[key] || `The step from “${trio[0]}” to “${trio[1]}”, started at “${trio[2]}”, ends nearest to “${found[0][0]}”.`), h('p', { class: 'lab-name' }, 'Try these'), h('div', { class: 'btn-row' }, SUMS.map((q) => button(`${q[0]} : ${q[1]}, ${q[2]} : ?`, () => { trio = [...q]; sums(); }, 'quiet'))), h('p', { class: 'fine' }, 'The three words you typed are left out of the answer, as is usual. Otherwise the nearest word would often be one of them.'));
    if (!SUMS.some((q) => q.join(',') === key) && labMilestone('wordmap:own')) toast('Your own sum', 'You calculated with the meaning of three words of your choice.');
  }
  const view = board(sc, { label: 'A flat map of the words', height: 430, role: 'img', draw(layer, w, hgt) {
    const m = MAPS[kind], words = m.pairs ? m.pairs.split(' ') : m.groups.flatMap((g) => g.split(' ')), group = (i) => (m.pairs ? i % 2 : [0, 1, 2, 3][Math.floor(i / 6)]);
    const table = words.map((t) => [...book.row(book.find(t))]), model = pca(table), at = table.map((r) => project(model, r, 2)), xs = at.map((p) => p[0]), ys = at.map((p) => p[1]);
    const x = linear(Math.min(...xs), Math.max(...xs), 54, w - 54), y = linear(Math.min(...ys), Math.max(...ys), hgt - 26, 24), spots = at.map((p) => [x(p[0]), y(p[1])]), size = w < 420 ? 12.5 : 14, names = beside(spots.map((p, i) => ({ x: p[0], y: p[1], text: words[i], size, gap: 6 })), w, hgt);
    add(layer, [m.pairs && spots.map((p, i) => { if (i % 2 === 0) return null; const q = spots[i - 1], d = Math.hypot(p[0] - q[0], p[1] - q[1]) || 1, u = [(p[0] - q[0]) / d, (p[1] - q[1]) / d]; return arrow(q[0] + 7 * u[0], q[1] + 7 * u[1], p[0] - 9 * u[0], p[1] - 9 * u[1], 'soft'); }), spots.map((p, i) => glyph(group(i), ...p, 4.4)), names.map((n, i) => s('text', { ...n, class: 'map-word', 'font-size': size }, words[i]))]);
  } });
  function map() { swap(main, segmented({ label: 'Words', options: Object.entries(MAPS).map(([k, m]) => [k, m.name]), value: kind, onchange: (v) => { kind = v; map(); view.redraw(); } }).el, view.box); swap(side, h('p', { class: 'status', role: 'status' }, MAPS[kind].says), h('p', {}, 'Sixty-four numbers cannot be drawn. The map shows the two directions in which these words differ most (PCA), so some words that look close are not, and the other way round.')); }
  const open = (v) => ({ near: nearest, sums, map })[v]();
  const tabs = segmented({ label: 'What to do with the words', options: [['near', 'Neighbours'], ['sums', 'Calculate'], ['map', 'Map']], value: tab, onchange: (v) => { tab = v; open(v); } });
  open(tab);
  return { el: h('div', {}, list, layout([h('div', { class: 'tab-row' }, tabs.el), main], side)), destroy: sc.destroy };
}
