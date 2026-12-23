// How text becomes numbers: learn joins from a text, cut any text exactly as GPT-2 does, and compare the price of 21 languages.
import { h, s, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { builder, gpt2 } from '../algorithms/tokens.js';
import { scope, segmented, layout, button, readouts, board, linear, num } from './kit.js';

export const TEXT = 'The fisherman fished all morning. The other fishermen watched the fish, but no fish watched them. In the evening the fisherman sold his fish to the baker, and the baker baked a fish pie. The woman who ate the pie was the mother of the other fisherman.';
const SAMPLES = [['A long word', 'The misunderstanding was an international one.'], ['With and without a space', 'strawberry strawberry'], ['Numbers', '7 + 12345678 = 12345685'], ['A rare name', 'Mrs. Velkonda visits Kanchipuram.'], ['Program code', 'for i in range(10):\n    print(i)'], ['Emoji', 'See you tomorrow 🙂🌧️'], ['Hindi', 'नमस्ते, आप कैसे हैं?']];
const dot = (t) => t.replace(/ /g, '·').replace(/\n/g, '↵'), whole = (n) => n.toLocaleString('en-US');

export default async function pieces({ tab = 'build' } = {}) {
  const sc = scope(), main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' });
  let cutter = null;
  const load = async () => { cutter ||= gpt2(await fetch('assets/data/gpt2-joins.bin').then((r) => r.arrayBuffer())); return cutter; };

  /* 1. Learn the joins */
  let text = TEXT, made = builder(text), trail = [made.count()], fresh = null;
  const page = h('p', { class: 'cuts' }), pairs = h('ol', { class: 'near-list' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ pieces: ['Pieces in the text', 'lead'], size: ['Entries in the vocabulary'], joins: ['Joins learned'] });
  const chart = board(sc, { label: 'Number of pieces in the text after every join', height: 170, role: 'img', draw(g, w, hgt) {
    const x = linear(0, Math.max(30, trail.length - 1), 40, w - 12), y = linear(0, trail[0], hgt - 26, 14);
    g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, trail[0]].map((v) => [s('line', { x1: 40, x2: w - 12, y1: y(v), y2: y(v) }), s('text', { x: 34, y: y(v) + 4, 'text-anchor': 'end' }, String(v))]), s('text', { class: 'axis-name', x: w - 12, y: hgt - 6, 'text-anchor': 'end' }, 'joins')),
      s('path', { class: 'curve line-a', d: `M${trail.map((v, i) => `${x(i)} ${y(v)}`).join('L')}` }), s('circle', { class: 'curve-dot', cx: x(trail.length - 1), cy: y(trail.at(-1)), r: 5 }));
  } });
  function join(a, b) {
    made.join(a, b); trail.push(made.count()); fresh = a + b;
    const long = [...made.words.keys()].find((w) => w.trim().length >= 8 && made.cut(w).length === 1);
    if (long && labMilestone('pieces:word')) toast('From letters to a word', `“${long.trim()}” is one single piece now. Nobody told the method that it is a word.`);
  }
  function draw() {
    const list = made.pairs(), top = list[0]?.[2] || 1;
    swap(page, (text.match(/ ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+/gu) || []).flatMap((w) => { let at = 0; return made.cut(w).map((p) => { const t = w.slice(at, at + p.length); at += p.length; return h('span', { class: p === fresh ? 'new' : '' }, dot(t)); }); }));
    swap(pairs, list.slice(0, 6).map(([a, b, n], i) => h('li', {}, h('button', { type: 'button', onclick: () => { join(a, b); draw(); }, 'aria-label': `Join ${dot(a)} and ${dot(b)}, which stand together ${n} times` }, `${dot(a)} + ${dot(b)}`), h('span', { class: 'lane' }, h('i', { class: i ? 'dim' : '', style: { width: `${100 * n / top}%` } })), h('span', { class: 'num' }, String(n)))));
    reads.set({ pieces: String(made.count()), size: String(made.size()), joins: String(made.joins.length) }); chart.redraw();
    say.textContent = !list.length ? 'Every word is one piece now. There is nothing left to join.' : fresh ? `“${dot(fresh)}” is a new entry. ${list[0][2] > 1 ? `Next in line: ${dot(list[0][0])} and ${dot(list[0][1])}, side by side ${list[0][2]} times.` : 'All that is left occurs only once. A real tokenizer stops long before this point.'}` : `At first every letter is a piece. The two that stand side by side most often are joined: here ${dot(list[0][0])} and ${dot(list[0][1])}, ${list[0][2]} times.`;
  }
  const own = h('textarea', { class: 'word-input', rows: 3, maxlength: 600, spellcheck: 'false', onchange: () => { text = own.value.trim() || TEXT; own.value = text; restart(); } }, text);
  const restart = () => { made = builder(text); trail = [made.count()]; fresh = null; draw(); }, best = (n) => { for (let i = 0; i < n; i += 1) { const p = made.pairs()[0]; if (!p) break; join(p[0], p[1]); } draw(); };
  function buildTab() {
    swap(main, page, h('p', { class: 'pixel-name' }, 'Neighbours that occur most often. A dot stands for a space.'), pairs, h('label', { class: 'word-field' }, h('span', {}, 'The text to learn from'), own));
    swap(side, h('div', { class: 'btn-row' }, button('Join the top pair', () => best(1), 'primary'), button('20 joins', () => best(20)), button('Start again', restart)), say, reads.el, h('p', { class: 'pixel-name' }, 'Pieces needed for this text'), chart.box, h('p', { class: 'fine' }, 'GPT-2 did this 50,000 times, with 40 gigabytes of web pages in place of these four sentences.')); draw();
  }

  /* 2. The real thing */
  let typed = SAMPLES[0][1];
  const cut = h('p', { class: 'cuts' }), told = h('p', { class: 'status', role: 'status' }), counts = readouts({ tokens: ['Tokens', 'lead'], letters: ['Characters'], per: ['Characters per token'] }), ids = h('p', { class: 'ids fine' });
  const field = h('textarea', { class: 'word-input', rows: 3, maxlength: 700, spellcheck: 'false', oninput: () => { typed = field.value; show(true); } });
  const span = (id) => { const t = cutter.read(id); return h('span', { class: t === null ? 'raw' : '', title: `Token number ${id}` }, t === null ? cutter.bytes(id).map((b) => b.toString(16)).join(' ') : dot(t)); };
  function show(mine) {
    const list = cutter.encode(typed), letters = [...typed].length, long = list.map((i) => cutter.read(i)).find((t) => t && t.trim().length >= 12 && /^\p{L}+$/u.test(t.trim())), parts = list.filter((i) => cutter.read(i) === null).length;
    swap(cut, list.map(span)); counts.set({ tokens: whole(list.length), letters: whole(letters), per: list.length ? num(letters / list.length, 1) : '–' });
    ids.textContent = list.length ? `What the model receives: ${list.slice(0, 40).join(', ')}${list.length > 40 ? ', …' : ''}` : '';
    told.textContent = !list.length ? 'Write something.' : parts ? `${parts} of these tokens are only parts of a character, shown as bytes. For signs that were rare in its texts, GPT-2 has no entry of their own.` : letters / list.length > 3.4 ? 'Common words are one token each, together with the space in front of them.' : 'Many short pieces. Rare words, names, numbers and code cost more tokens than ordinary sentences.';
    if (mine && long && labMilestone('pieces:long')) toast('A long one', `“${long.trim()}” has ${long.trim().length} letters and is one token.`);
  }
  async function realTab() {
    swap(main, h('p', { class: 'boot' }, 'Loading the 50,000 joins of GPT-2 …')); await load(); field.value = typed;
    swap(main, h('label', { class: 'word-field' }, h('span', {}, 'Any text'), field), h('p', { class: 'pixel-name' }, 'As GPT-2 cuts it. A dot stands for a space, ↵ for a new line.'), cut, ids);
    swap(side, counts.el, told, h('p', { class: 'lab-name' }, 'Try'), h('div', { class: 'btn-row' }, SAMPLES.map(([name, t]) => button(name, () => { typed = t; field.value = t; show(); }, 'quiet'))), h('p', { class: 'fine' }, 'The numbers have no order that means anything. Token 262 is not “less” than token 290. Each one is only the address of a row in the table of word vectors.')); show();
  }

  /* 3. The price of a language */
  let tool = 0, chosen = 'Hindi', costs = null;
  const list = h('ol', { class: 'near-list prices' }), sentence = h('p', { class: 'cuts' }), plain = h('p', { class: 'tale' }), note = h('p', { class: 'status', role: 'status' });
  function prices() {
    const rows = costs.languages, base = rows[0].tokens[tool], most = Math.max(...rows.map((r) => r.tokens[tool] / base)), row = rows.find((r) => r.name === chosen), ratio = (r) => r.tokens[tool] / base;
    swap(list, [...rows].sort((a, b) => a.tokens[tool] - b.tokens[tool]).map((r) => h('li', { class: r === row ? 'on' : '' }, h('button', { type: 'button', 'aria-pressed': String(r === row), onclick: () => { chosen = r.name; prices(); } }, r.name), h('span', { class: 'lane' }, h('i', { class: r === row ? '' : 'dim', style: { width: `${100 * ratio(r) / most}%` } })), h('span', { class: 'num' }, `${num(ratio(r), 1)}×`))));
    const ids = cutter.encode(row.first), over = ids.length - 48; swap(sentence, ids.slice(0, 48).map(span), over > 0 && h('i', {}, ` and ${over} more`)); swap(plain, row.first);
    note.textContent = chosen === 'English' ? `English is the measure: ${whole(base)} tokens for the thirty articles.` : `The same thirty articles need ${num(ratio(row), 1)} times as many tokens in ${chosen} as in English. With ${costs.tools.map(([n, y], k) => (k === tool ? '' : `${n} (${y}) it is ${num(row.tokens[k] / rows[0].tokens[k], 1)} times`)).filter(Boolean).join(', with ')}.`;
  }
  async function priceTab() {
    swap(main, h('p', { class: 'boot' }, 'Loading …')); const [file] = await Promise.all([costs || fetch('assets/data/languages.json').then((r) => r.json()), load()]); costs = file;
    swap(main, segmented({ label: 'Tokenizer', show: true, value: String(tool), options: costs.tools.map(([n, y], k) => [String(k), `${n} (${y})`]), onchange: (v) => { tool = Number(v); prices(); } }).el, h('p', { class: 'pixel-name' }, 'Tokens for the same text, compared with English'), list);
    swap(side, note, h('p', { class: 'pixel-name' }, 'The first sentence, and how GPT-2 cuts it'), plain, sentence,
      h('p', {}, 'Services charge by the token, and a model can only read a limited number of them. So the choice of joins decides who pays more and who gets less room.'), h('p', { class: 'fine' }, 'The text is the Universal Declaration of Human Rights, which exists in hundreds of languages.')); prices();
  }
  const open = { build: buildTab, real: realTab, price: priceTab };
  await open[tab]();
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'Part', options: [['build', 'Build a vocabulary'], ['real', 'GPT-2’s own pieces'], ['price', 'The price of a language']], value: tab, onchange: (v) => open[v]() }).el), main], side), destroy: sc.destroy };
}
