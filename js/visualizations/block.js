// Take a transformer apart: switch parts of the trained story writer off and see how surprised it becomes by a page it has never read.
import { h, swap, toast, plural } from '../dom.js';
import { labMilestone } from '../progress.js';
import { readWeights, transformer } from '../algorithms/transformer.js';
import { scope, segmented, readouts, layout, button, num } from './kit.js';

/** The nine switches, in the order of the table that training/record_block.py wrote. */
export const PARTS = ['places', ...[0, 1, 2, 3].flatMap((l) => [`look${l}`, `think${l}`])];
const nameOf = (p) => (p === 'places' ? 'the places' : `“${p.startsWith('look') ? 'look around' : 'think'}” in block ${Number(p.at(-1)) + 1}`);
/** All ways to keep exactly `count` parts, best first: [[loss, [parts]], ...]. */
export function ranking(table, count) {
  const out = []; for (let code = 0; code < 512; code += 1) { const kept = PARTS.filter((_, i) => !((code >> i) & 1)); if (kept.length === count) out.push([table[code], kept]); }
  return out.sort((a, b) => a[0] - b[0]);
}

export default async function block() {
  const [file, facts, bytes] = await Promise.all([fetch('assets/data/stories.json').then((r) => r.json()), fetch('assets/data/block.json').then((r) => r.json()), fetch('assets/data/stories-next.bin').then((r) => r.arrayBuffer())]);
  const model = transformer(readWeights(bytes, file.layout), file, true), sc = scope(), off = new Set(), tried = new Map(); let page = 0, seen = [], chosen = -1, wait = 0;
  const lossOf = (set) => facts.loss[PARTS.reduce((t, p, i) => t + (set.has(p) ? 1 << i : 0), 0)], choices = (loss) => Math.exp(loss), full = lossOf(new Set()), all = file.tokens.length + 1, whole = (v) => Math.round(v).toLocaleString('en-US');
  const worst = PARTS.reduce((a, b) => (lossOf(new Set([a])) > lossOf(new Set([b])) ? a : b)), trio = ranking(facts.loss, 3)[0];

  /* The tower: the words travel up along the line on the left, and every part only adds something to them. */
  const switches = Object.fromEntries(PARTS.map((p) => [p, h('button', { type: 'button', class: `part ${p.slice(0, 5)}`, 'aria-pressed': 'true', onclick: () => { if (off.has(p)) off.delete(p); else off.add(p); change(); } }, h('b', {}, p === 'places' ? 'Add the places' : p.startsWith('look') ? 'Look around' : 'Think'), h('small', {}))]));
  const roof = h('small', {}), tower = h('div', { class: 'tower', role: 'group', 'aria-label': 'Parts of the transformer, from the last one at the top to the first one at the bottom' },
    h('p', { class: 'end' }, 'A score for every piece', roof),
    [3, 2, 1, 0].map((l) => h('div', { class: 'floor', role: 'group', 'aria-label': `Block ${l + 1}` }, h('span', { class: 'floor-name' }, `Block ${l + 1}`), switches[`think${l}`], switches[`look${l}`])),
    h('div', { class: 'floor' }, h('span', { class: 'floor-name' }, 'Start'), switches.places), h('p', { class: 'end' }, 'Pieces become vectors'));
  const reads = readouts({ hesitates: ['Hesitates between', 'lead'], loss: ['Surprise per piece (loss)'], on: ['Parts switched on'] }), say = h('p', { class: 'status', role: 'status' });
  /* How far apart the numbers are is easier to judge on a scale, with simple rivals next to it. */
  const ends = [Math.log(20), Math.log(6000)], place = (loss) => `${Math.max(0, Math.min(100, (100 * (loss - ends[0])) / (ends[1] - ends[0])))}%`, pin = h('i', { class: 'pin' });
  const scale = h('div', { class: 'rivals', role: 'img', 'aria-label': `For comparison: complete model ${whole(choices(full))} pieces, only the piece before ${whole(choices(facts.last))}, only how often each piece occurs ${whole(choices(facts.usual))}, pure guessing ${whole(all)}` }, h('div', { class: 'rival-line' }, pin, [[full, 'complete'], [facts.last, 'only the piece before'], [facts.usual, 'only how often'], [Math.log(all), 'guessing']].map(([v, t], i) => h('span', { class: `rival ${i % 2 ? 'low' : ''}`, style: { left: place(v) } }, t))));

  /* One page, piece by piece. The colour is the surprise of the model as it is now. */
  const text = h('p', { class: 'tale page' }), guess = h('p', { class: 'guess' });
  const piece = (id) => { const t = file.tokens[id] ?? '□'; return t === '¶' ? '¶' : t; };
  function paint() {
    const ids = facts.texts[page]; swap(text, ids.map((id, i) => { const q = seen[i - 1]; return h('span', { class: i === chosen ? 'chosen' : '', style: q ? { '--share': `${Math.round(Math.min(72, 9 * Math.max(0, q.loss - 0.7)))}%` } : {}, 'data-at': i }, piece(id), file.tokens[id] === '¶' ? h('br') : null); }));
    const q = seen[chosen - 1]; swap(guess, q ? ['Here it stood ', h('b', {}, `“${piece(facts.texts[page][chosen]).trim() || 'space'}”`), `, which it had given ${chance(Math.exp(-q.loss))}. It had expected `, q.best.map(([id, p], i) => [i ? ', ' : '', h('b', {}, `“${piece(id).trim() || 'space'}”`), ` ${chance(p)}`]), '.'] : 'Press a piece to see what the model had expected there.');
  }
  const chance = (p) => (p < 0.01 ? 'less than 1%' : `${Math.round(100 * p)}%`);
  const read = () => { clearTimeout(wait); text.setAttribute('aria-busy', 'true'); wait = setTimeout(() => { seen = model.survey(facts.texts[page], off); text.removeAttribute('aria-busy'); paint(); }, 60); };
  sc.on(text, 'click', (e) => { const at = Number(e.target.closest('[data-at]')?.dataset.at); if (at > 0) { chosen = chosen === at ? -1 : at; paint(); } });

  function change() {
    const now = lossOf(off), kept = PARTS.filter((p) => !off.has(p)), lost = PARTS.filter((p) => off.has(p));
    if (lost.length === 1) tried.set(lost[0], now);
    for (const p of PARTS) { const on = !off.has(p), one = tried.get(p); switches[p].setAttribute('aria-pressed', String(on)); switches[p].lastChild.textContent = one ? `without it: ${choices(one) > all ? 'worse than guessing' : whole(choices(one))}` : on ? '' : 'off'; }
    reads.set({ hesitates: choices(now) > all ? `more than all ${whole(all)}` : `${whole(choices(now))} pieces`, loss: num(now, 2), on: `${kept.length} of 9` }); pin.style.left = place(now); roof.textContent = choices(now) > all ? 'worse than guessing' : `${whole(choices(now))} in question`; read();
    const lostIt = choices(now) > all, worse = `${num(choices(now) / choices(full), 1)} times as many pieces`;
    say.textContent = !lost.length ? `The complete model. On average it is as unsure as if it had to choose between ${whole(choices(full))} equally likely pieces, out of ${whole(all)}.`
      : !kept.length ? 'Nothing is left except the table of vectors. The model now expects every piece to repeat itself, and is completely sure of it. Pure guessing would be better.'
      : lost.length === 1 ? (lostIt ? `Without ${nameOf(lost[0])} it is worse than pure guessing: it is sure of the wrong things.${lost[0] === worst ? ' No other single part costs this much.' : ''}` : now - full < 0.06 ? `Without ${nameOf(lost[0])} almost nothing changes. The other parts make up for it.` : `Without ${nameOf(lost[0])} it hesitates between ${worse}.`)
      : lostIt ? `${plural(lost.length, 'part')} off: worse than pure guessing. It is sure of the wrong things.` : `${plural(lost.length, 'part')} off: it hesitates between ${worse} as the complete model. ${now > facts.last ? 'A simple table with pairs of neighbours would do better now.' : ''}`;
    if (lost.length === 1 && lost[0] === worst && labMilestone('block:worst')) toast('The part it needs most', 'You found the single part whose loss does the most damage.');
    if (kept.length === 3) { if (kept.every((p) => trio[1].includes(p))) { say.textContent = `This is the best way to keep three parts. It hesitates between ${whole(choices(now))} pieces.`; if (labMilestone('block:trio')) toast('Three parts', 'Out of 84 ways to keep three parts you found the best one.'); } else say.textContent += ` There is a better choice of three: ${whole(choices(trio[0]))} pieces are possible.`; }
  }
  const pages = segmented({ label: 'Page', options: facts.texts.map((_, i) => [String(i), `Page ${i + 1}`]), value: '0', onchange: (v) => { page = Number(v); chosen = -1; seen = []; paint(); read(); } });
  const preset = (label, list) => button(label, () => { off.clear(); list.forEach((p) => off.add(p)); change(); }, 'quiet');
  change();
  return { el: layout([reads.el, scale, say, h('div', { class: 'page-head' }, h('p', { class: 'pixel-name' }, 'A page it has never read'), pages.el), text, h('p', { class: 'key' }, h('span', {}, 'the stronger the colour, the greater the surprise')), guess],
    h('p', { class: 'lab-name' }, 'Press a part to switch it off'), tower, h('div', { class: 'btn-row' }, preset('All on', []), preset('No looking around', ['look0', 'look1', 'look2', 'look3']), preset('No thinking', ['think0', 'think1', 'think2', 'think3'])),
    h('p', { class: 'fine' }, `The numbers above were measured beforehand on ${facts.pages} pages for all 512 combinations. The colours are calculated on your device. The model was trained with all its parts: a model trained without a part from the start would cope better.`)), destroy: () => { clearTimeout(wait); sc.destroy(); } };
}
