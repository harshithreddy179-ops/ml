// Two small transformers that read the same four books. One only looks back and can write on; one looks both ways and can fill a gap.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { tokenizer, readWeights, transformer, candidates, pick } from '../algorithms/transformer.js';
import { scope, slider, segmented, layout, button, num } from './kit.js';

const STARTS = ['once upon a time there was a little', 'the queen was very angry, and', '"where are you going?" said', 'buster bear looked at the'];
export const GAPS = [['the bird began to', 'a beautiful song.'], ['the farmer', 'home to his wife.'], ['the fox', 'over the wall and ran away.'], ['"where', 'you going?" said the wolf.'], ['the old man took his', 'and began to dig.']];
const show = (t) => t.replace(/ /g, '·').replace('¶', '¶'), percent = (v) => (v < 0.005 ? '<1%' : `${Math.round(100 * v)}%`);

export default async function stories({ tab = 'write' } = {}) {
  const [file, a, b] = await Promise.all([fetch('assets/data/stories.json').then((r) => r.json()), ...['next', 'gap'].map((k) => fetch(`assets/data/stories-${k}.bin`).then((r) => r.arrayBuffer()))]);
  const tok = tokenizer(file), writer = transformer(readWeights(a, file.layout), file, true), reader = transformer(readWeights(b, file.layout), file, false), sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' });
  let heat = 0.8, wide = 0.9, ids = tok.encode(STARTS[0]), given = ids.length, own = false, list = [], looks = null, memory, last = 0;
  const NEVER = [tok.mask, file.tokens.length];

  /* 1. Writing on */
  function read(fresh) {
    if (fresh || !memory) { memory = writer.fresh(); const r = writer.next(memory, ids.slice(-(file.long - 8))); list = r.scores; looks = r.looks; } else { const r = writer.next(memory, [ids.at(-1)]); list = r.scores; looks = r.looks; }
  }
  const chips = h('p', { class: 'tale', 'aria-live': 'off' }), next = h('ol', { class: 'near-list' }), say = h('p', { class: 'status', role: 'status' });
  const input = h('textarea', { class: 'word-input', rows: 2, maxlength: 240, spellcheck: 'false', onchange: () => { const t = tok.encode(input.value); if (!t.length) return; own = true; begin(t); } });
  function begin(list2) { stop(); ids = list2; given = ids.length; read(true); draw(); }
  function add(id) { ids.push(id); if (ids.length > 420) { stop(); say.textContent = 'That is a long page. Start again with a new beginning.'; return false; } read(false); return true; }
  function draw() {
    const from = memory.ids.length ? ids.length - memory.ids.length : 0, eyes = looks.at(-1).at(-1), n = eyes[0].length, seen = Array.from({ length: n }, (_, i) => eyes.reduce((t, e) => t + e[i], 0) / eyes.length), top = Math.max(...seen);
    swap(chips, ids.map((id, i) => h('span', { class: i < given ? 'given' : '', style: i >= from ? { '--share': `${Math.round(70 * (seen[i - from] / top) ** 0.8)}%` } : {} }, file.tokens[id] === '¶' ? h('br') : file.tokens[id])));
    const options = candidates(list, { heat, topP: 1, ban: NEVER }), kept = new Set(candidates(list, { heat, topP: wide, ban: NEVER }).map(([i]) => i));
    swap(next, options.slice(0, 8).map(([id, p]) => h('li', { class: kept.has(id) ? '' : 'shut' }, h('button', { type: 'button', onclick: () => { stop(); if (add(id)) draw(); } }, show(file.tokens[id])), h('span', { class: 'lane' }, h('i', { style: { width: `${100 * p}%` } })), h('span', { class: 'num' }, percent(p)))));
    if (!runner.running) say.textContent = `${kept.size.toLocaleString('en-US')} of ${file.tokens.length.toLocaleString('en-US')} pieces are still in the draw. The first choice has ${percent(options[0][1])}. Press a piece to add it, or let it write.`;
  }
  const write = () => { const id = pick(candidates(list, { heat, topP: wide, ban: NEVER }), Math.random); return add(id); };
  const runner = sc.loop(chips, () => { last += 1; if (last % 6) return true; if (!write()) return false; draw(); if (ids.length - given >= 90 && file.tokens[ids.at(-1)] === '.') { stop(); draw(); done(); return false; } return true; });
  const done = () => { if (own && labMilestone('stories:own')) toast('Your story', 'A transformer with a million numbers wrote on from your words.'); };
  const go = button('Let it write', () => { if (runner.running) { stop(); draw(); done(); } else { go.textContent = 'Stop'; say.textContent = 'It draws one piece after another. Each new piece becomes part of the text that it reads for the next one.'; runner.start(); } }, 'primary');
  function stop() { runner.stop(); go.textContent = 'Let it write'; }
  function writeTab() {
    input.value = tok.decode(ids.slice(0, given)); if (!memory) read(true);
    swap(main, h('label', { class: 'word-field' }, h('span', {}, 'A beginning'), input), chips, h('p', { class: 'key' }, h('span', {}, 'Bold: your words'), h('span', { class: 'k1' }, '■ where the last layer looks')), h('p', { class: 'pixel-name' }, 'What could come next (· stands for a space)'), next);
    swap(side, h('div', { class: 'btn-row' }, go, button('Back to the beginning', () => begin(ids.slice(0, given)))), say, slider({ label: 'Temperature', min: 0.1, max: 1.6, step: 0.05, value: heat, format: (v) => num(v, 2), oninput: (v) => { heat = v; draw(); } }).el, slider({ label: 'Draw only from the likeliest pieces that make up', min: 0.1, max: 1, step: 0.05, value: wide, format: percent, oninput: (v) => { wide = v; draw(); } }).el,
      h('p', { class: 'lab-name' }, 'Beginnings'), h('div', { class: 'btn-row' }, STARTS.map((t) => button(t, () => { input.value = t; own = false; begin(tok.encode(t)); }, 'quiet'))), h('p', { class: 'fine' }, 'One million numbers, four books, less than an hour of training on an ordinary processor. The style comes through; the sense mostly does not. The smallest GPT-2 has 124 million numbers.'));
    draw();
  }

  /* 2. Filling a gap */
  let gap = [...GAPS[0]];
  function gapTab(typed) {
    const left = tok.encode(`¶${gap[0]}`), right = tok.encode(` ${gap[1]}`), whole = [...left, tok.mask, ...right].slice(0, file.long), both = candidates(reader.at(whole, left.length - 1).scores, { ban: NEVER }), only = candidates(writer.next(writer.fresh(), left.slice(-file.long)).scores, { ban: NEVER });
    const field = (k, label) => h('label', { class: 'word-field' }, h('span', {}, label), h('input', { type: 'text', class: 'word-input', value: gap[k], maxlength: 90, autocomplete: 'off', spellcheck: 'false', onchange: (e) => { gap[k] = e.target.value.trim(); if (gap[0]) gapTab(true); } })), rows = (l) => h('ol', { class: 'near-list' }, l.slice(0, 6).map(([id, p]) => h('li', {}, h('b', {}, show(file.tokens[id])), h('span', { class: 'lane' }, h('i', { style: { width: `${100 * p}%` } })), h('span', { class: 'num' }, percent(p)))));
    const word = (l) => file.tokens[l[0][0]].trim();
    swap(main, field(0, 'Before the gap'), field(1, 'After the gap'), h('p', { class: 'gap-line' }, `${tok.clean(gap[0])} `, h('b', {}, word(both)), ` ${tok.clean(gap[1])}`), h('div', { class: 'pair' }, h('div', {}, h('p', { class: 'pixel-name' }, 'Reads both sides'), rows(both)), h('div', {}, h('p', { class: 'pixel-name' }, 'Reads only the left'), rows(only))));
    swap(side, h('p', { class: 'status', role: 'status' }, word(both) === word(only) ? `Both say “${word(both)}”. Here the words before the gap were enough.` : `The model that sees both sides says “${word(both)}”. The one that sees only the left says “${word(only)}”: it cannot know how the sentence ends.`), h('p', { class: 'lab-name' }, 'Sentences'), h('div', { class: 'btn-row' }, GAPS.map((g) => button(`${g[0]} … ${g[1]}`, () => { gap = [...g]; gapTab(); }, 'quiet'))),
      h('p', {}, 'Same books, same size. The reader started with the numbers of the writer, was then allowed to look in both directions, and practised filling gaps.'), h('p', { class: 'fine' }, 'The gap stands for one piece, which is often a whole short word. Longer words consist of several pieces.'));
    if (typed && word(both) !== word(only) && labMilestone('stories:gap')) toast('The end matters', 'You wrote a sentence in which the words after the gap decide.');
  }
  const open = (v) => { stop(); (v === 'write' ? writeTab : gapTab)(); };
  open(tab);
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'Task', options: [['write', 'Write on'], ['gap', 'Fill the gap']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
