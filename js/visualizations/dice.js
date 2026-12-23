// How a language model chooses: temperature, top-k and top-p on real distributions of GPT-2, and what whole texts look like.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { draws, roll } from '../algorithms/dice.js';
import { scope, slider, segmented, layout, button, readouts, num } from './kit.js';

const SHOWN = 12, MANY = 200, whole = (v) => Math.round(v).toLocaleString('en-US'), percent = (v) => (v === 0 ? '0%' : v < 0.001 ? '<0.1%' : v < 0.0995 ? `${num(100 * v, 1)}%` : `${Math.round(100 * v)}%`), show = (t) => t.replace(/ /g, '·').replace(/\n/g, '↵');

export default async function diceLab({ tab = 'word' } = {}) {
  const file = await fetch('assets/data/dice.json').then((r) => r.json()), sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }), total = 50257;
  let at = 0, heat = 1, topK = 301, topP = 1, now, drawn = [];
  /* 1. One word */
  const list = h('ol', { class: 'near-list draw-list' }), split = h('div', { class: 'chance-split' }), said = h('p', { class: 'cuts drawn' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ open: ['Tokens in the draw', 'lead'], first: ['Chance of the first'], fair: ['It hesitates between'] }), begins = h('div', { class: 'btn-row' });
  function draw() {
    const start = file.starts[at]; now = draws(start, { heat, topK: topK > 300 ? Infinity : topK, topP });
    const top = Math.max(...now.chance.slice(0, SHOWN), 0.0005), counts = drawn.reduce((m, i) => m.set(i, (m.get(i) || 0) + 1), new Map()), later = now.chance.slice(SHOWN).reduce((a, b) => a + b, 0) + now.tail, lateHits = drawn.filter((i) => i < 0 || i >= SHOWN).length;
    const row = (name, p, hits, cls) => h('li', { class: cls }, h('b', {}, name), h('span', { class: 'lane' }, h('i', { style: { width: `${100 * p / top}%` } }), drawn.length > 0 && h('s', { style: { left: `${Math.min(100, 100 * hits / drawn.length / top)}%` } })), h('span', { class: 'num' }, percent(p)));
    swap(begins, file.starts.map((b, i) => { const n = button(b.text, () => { at = i; drawn = []; draw(); }, 'quiet'); if (i === at) n.setAttribute('aria-current', 'true'); return n; }));
    swap(list, start.words.slice(0, SHOWN).map((w, i) => row(show(w), now.chance[i], counts.get(i) || 0, now.kept[i] ? '' : 'shut')));
    swap(split, h('div', { class: 'device-bar', role: 'img', 'aria-label': `The twelve best hold ${percent(1 - later)} of the chance, all others ${percent(later)}` }, h('i', { class: 'w', style: { width: `${100 * (1 - later)}%` } }), h('i', { class: 'c', style: { width: `${100 * later}%` } })), h('p', { class: 'split-key' }, h('span', { class: 'k0' }, `■ these twelve: ${percent(1 - later)}`), h('span', { class: 'k1' }, `■ the other ${whole(total - SHOWN)}: ${percent(later)}`)));
    swap(said, drawn.length ? drawn.slice(-40).map((i) => h('span', { class: i < 0 || i >= SHOWN ? 'odd' : '' }, i < 0 ? '(rare)' : show(start.words[i]))) : h('i', {}, 'Nothing drawn yet.'));
    reads.set({ open: now.count >= 49000 ? 'all' : whole(now.count), first: percent(now.chance[0]), fair: `${whole(now.hesitation)} tokens` });
    say.textContent = drawn.length ? `${whole(drawn.length)} draws. The dark marks show how often each word really came. ${lateHits ? `${lateHits} times it was a word from far below.` : 'No word from far below was drawn.'}` : now.count === 1 ? 'Only one token is left. The model would always write the same.' : heat < 0.5 ? 'A low temperature makes the likely tokens still more likely.' : heat > 1.3 ? 'A high temperature lifts the tokens at the bottom. Each is rare, but there are fifty thousand of them.' : 'The model gives a chance to every one of its 50,257 tokens. Then a weighted draw decides.';
    if (topP >= 0.9 && now.count === 1 && labMilestone('dice:sure')) toast('No doubt at all', 'Nine tenths of the chance lie on one single token.');
  }
  function rolls(n) {
    for (let i = 0; i < n; i += 1) drawn.push(roll(now, Math.random)); draw();
    if (drawn.length >= MANY && drawn.filter((i) => i < 0).length > drawn.length / 2 && labMilestone('dice:rare')) toast('Words from the cellar', 'More than half of the draws came from behind the first 300 candidates.');
  }
  const fresh = (fn) => (v) => { fn(v); drawn = []; draw(); };
  function wordTab() {
    swap(main, h('p', { class: 'lab-name' }, 'The text so far'), begins, h('p', { class: 'pixel-name' }, 'The twelve best next tokens for GPT-2. A dot stands for a space.'), list, split, h('p', { class: 'pixel-name' }, 'Drawn'), said);
    swap(side, h('div', { class: 'btn-row' }, button('Draw a token', () => rolls(1), 'primary'), button(`Draw ${MANY}`, () => rolls(MANY))), say, reads.el, slider({ label: 'Temperature', min: 0.1, max: 2, step: 0.05, value: heat, format: (v) => num(v, 2), oninput: fresh((v) => { heat = v; }) }).el,
      slider({ label: 'Top-k: keep the best', min: 1, max: 301, step: 1, value: topK, format: (v) => (v > 300 ? 'all' : String(v)), oninput: fresh((v) => { topK = v; }) }).el, slider({ label: 'Top-p: keep the best that make up', min: 0.05, max: 1, step: 0.05, value: topP, format: (v) => (v >= 1 ? 'all' : `${Math.round(100 * v)}%`), oninput: fresh((v) => { topP = v; }) }).el); draw();
  }
  /* 2. Whole texts */
  let pick = 0; const page = h('p', { class: 'tale' }), about = h('p', { class: 'status', role: 'status' }), facts = readouts({ again: ['Repeats itself', 'lead'], odd: ['Surprise per token'], words: ['Different words'] });
  const table = h('div', { class: 'matrix-wrap' });
  const compare = () => { const top = Math.max(...file.texts.map((t) => t.surprise)); swap(table, h('table', { class: 'chance' }, h('caption', {}, 'All seven settings'), h('thead', {}, h('tr', {}, h('th', {}, h('span', { class: 'sr' }, 'Setting')), ['Repeats itself', 'Surprise', 'Different words'].map((c) => h('th', { scope: 'col' }, c)))),
    h('tbody', {}, file.texts.map((t, i) => h('tr', { class: i === pick ? 'right' : '' }, h('th', { scope: 'row' }, t.name), h('td', { style: { '--share': `${Math.round(60 * t.again)}%` } }, percent(t.again)), h('td', { style: { '--share': `${Math.round((55 * t.surprise) / top)}%` } }, num(t.surprise, 1)), h('td', {}, t.different ? whole(t.different) : '–')))))); };
  function read() {
    const t = file.texts[pick]; swap(page, h('span', { class: 'given' }, file.tale), t.text.split('\n').map((l, i) => [i ? h('br') : null, l])); compare();
    facts.set({ again: percent(t.again), odd: num(t.surprise, 1), words: t.different ? whole(t.different) : '–' });
    about.textContent = pick === 0 ? 'Without any chance the model falls into a loop. The likeliest continuation of a repetition is one more repetition.' : t.surprise > 4.5 ? 'Too much chance: one strange word leads to the next, and the text falls apart.' : t.surprise < 2.2 ? 'Calm and predictable. Little is wrong, and little is new.' : 'A usual middle: varied, and still in order most of the time.';
  }
  function textTab() {
    swap(main, segmented({ label: 'Way of choosing', show: true, value: String(pick), options: file.texts.map((t, i) => [String(i), t.name]), onchange: (v) => { pick = Number(v); read(); } }).el, page, table);
    swap(side, about, facts.el, h('p', {}, '“Repeats itself”: the share of groups of four tokens that have already occurred in the same text. “Surprise”: how unexpected a larger model finds each token.'), h('p', { class: 'fine' }, 'Measured on 100 texts of 60 tokens for each setting. The first setting has only one possible text.')); read();
  }
  const open = (v) => (v === 'word' ? wordTab : textTab)();
  open(tab);
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'Part', options: [['word', 'One token'], ['text', 'Whole texts']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
