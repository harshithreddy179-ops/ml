// One model, five voices: small detours beside frozen tables, mixed like the channels of a sound desk.
import { h, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { tokenizer, readWeights, transformer, candidates, pick } from '../algorithms/transformer.js';
import { readDetours, blend, change, size } from '../algorithms/lora.js';
import { scope, layout, button, num } from './kit.js';

/** One sentence of each text that no voice has read. The first belongs to the children's books that the model learned from. */
export const TASTE = ['when they were safely over, the little jackal jumped down and showed the camel the sugar-cane field;', 'oh good horatio, ile take the ghosts word for a thousand pound.', 'a nation and a company of nations shall be of thee, and kings shall come out of thy loins;', 'blocks of blackness, not houses, on either hand, and here and there a candle, like a candle moving about in a tomb.', 'what is more subtle than this which ties me to the woman or man that looks in my face?', '"to be sure," cried emma, "it is always incomprehensible to a man that a woman should ever refuse an offer of marriage.'];
const STARTS = ['the king said to', 'one evening the old man', 'i have never seen'], whole = (v) => Math.round(v).toLocaleString('en-US');

export default async function voices() {
  const [file, a, facts, raw] = await Promise.all([['stories.json', 'json'], ['stories-next.bin', 'arrayBuffer'], ['voices.json', 'json'], ['voices.bin', 'arrayBuffer']].map(([f, kind]) => fetch(`assets/data/${f}`).then((r) => r[kind]()))), sc = scope();
  const tok = tokenizer(file), base = readWeights(a, file.layout), detours = readDetours(raw, facts, file), n = facts.voices.length, shares = Array(n).fill(0), NEVER = [tok.mask, file.tokens.length], taste = TASTE.map((t) => tok.encode(t));
  let model = transformer(base, file, true), ids = tok.encode(STARTS[0]), given = ids.length, memory = null, scores, last = 0, queue = [], shown = 0; const lossOf = (m, t) => { const l = m.survey(t); return l.reduce((x, v) => x + v.loss, 0) / l.length; }, plain = [];
  for (const t of taste) { plain.push(lossOf(model, t)); await new Promise((next) => setTimeout(next)); } // a pause after each text, so that a slow phone can still scroll
  const now = [...plain];
  const say = h('p', { class: 'status', role: 'status' }), story = h('p', { class: 'tale', 'aria-live': 'off' }), map = h('canvas', { class: 'change-map', width: 384, height: 128, role: 'img', 'aria-label': 'What the voices add to the largest table of the first block' }), sizes = h('p', { class: 'fine' }), TOP = 8;
  const rows = facts.texts.map((name, i) => { const bar = h('i'), mark = h('s', { style: { left: `${(100 * plain[i]) / TOP}%` } }), value = h('span', { class: 'num' }), out = h('output', { class: 'num' }, '0%'), fader = i ? h('input', { type: 'range', min: 0, max: 1.5, step: 0.05, value: 0, 'aria-label': `Strength of the voice ${name}`, oninput: () => { shares[i - 1] = Number(fader.value); out.textContent = `${Math.round(100 * shares[i - 1])}%`; tune(); } }) : null; return { bar, value, fader, out, el: h('li', { class: 'channel' }, h('b', {}, name), i ? h('span', { class: 'fader' }, fader, out) : h('span', { class: 'fine' }, 'what it learned first'), h('span', { class: 'lane' }, bar, mark), value) }; });
  function bars() { rows.forEach((r, i) => { r.bar.style.width = `${Math.min(100, (100 * now[i]) / TOP)}%`; r.bar.className = now[i] < plain[i] - 0.05 ? 'better' : now[i] > plain[i] + 0.05 ? 'worse' : ''; r.value.textContent = num(now[i], 1); }); }
  function tune() { stop(); model = transformer(blend(base, detours, shares), file, true); memory = null; queue = taste.map((_, i) => i); if (!loop.running) loop.start(); paintMap(); }
  const lead = `blocks.0.qkv.weight`, most = (t) => t.reduce((m, v) => Math.max(m, Math.abs(v)), 0), reach = Math.max(...detours.map((d) => most(change(d[lead])))) * 0.6;
  function paintMap() {
    const d = detours[0][lead], sum = new Float32Array(d.in * d.out); shares.forEach((v, i) => { if (v) change(detours[i][lead], v, sum); }); const c = map.getContext('2d'), img = c.createImageData(d.out, d.in);
    for (let r = 0; r < d.out; r += 1) for (let k = 0; k < d.in; k += 1) { const v = sum[r * d.in + k] / reach; img.data.set(v > 0 ? [47, 91, 255, 255 * Math.min(1, v)] : [224, 104, 0, 255 * Math.min(1, -v)], 4 * (k * d.out + r)); } c.putImageData(img, 0, 0);
    const now1 = most(sum); swap(sizes, now1 ? `The largest change is ${num(now1, 2)}. The largest number in the table itself is ${num(most(base[lead]), 2)}.` : 'All voices are down, so nothing is added.');
  }
  const desk = h('ul', { class: 'desk' }), loop = sc.loop(desk, () => { if (!queue.length) { loop.stop(); check(); return false; } const i = queue.shift(); now[i] = lossOf(model, taste[i]); bars(); return true; });
  function check() {
    const on = shares.map((v, i) => [v, i]).filter(([v]) => v > 0.2), better = on.filter(([, i]) => now[i + 1] < plain[i + 1] - 0.5);
    say.textContent = !on.length ? 'All faders are down: this is the storyteller that read four children’s books. Raise a voice and let it write.' : on.length === 1 ? `${facts.texts[on[0][1] + 1]} at ${Math.round(100 * on[0][0])}%. The bars show how surprising one sentence of each text is, here “${TASTE[on[0][1] + 1]}” The thin line shows it without any voice.` : `${on.length} voices at once: their detours are simply added.`;
    if (better.length && now[better[0][1] + 1] < now[0] && labMilestone('voices:own')) toast('A new home', `${facts.texts[better[0][1] + 1]} now surprises the model less than its own children’s books.`);
    if (better.length > 1 && labMilestone('voices:mix')) toast('A duet', 'Two detours that never met during training work together.');
  }
  /* writing */
  function draw() { swap(story, ids.map((id, i) => h('span', { class: i < given ? 'given' : '' }, file.tokens[id] === '¶' ? h('br') : file.tokens[id]))); }
  function write() { if (!memory) { memory = model.fresh(); scores = model.next(memory, ids.slice(-(file.long - 8))).scores; } const id = pick(candidates(scores, { heat: 0.8, topP: 0.9, ban: NEVER }), Math.random); ids.push(id); scores = model.next(memory, [id]).scores; }
  const pen = sc.loop(story, () => { last += 1; if (last % 4) return true; write(); draw(); if (ids.length - given >= 110 || (ids.length - given > 70 && /[.;!?]/.test(file.tokens[ids.at(-1)]))) { stop(); return false; } return true; });
  const go = button('Let it write', () => { if (pen.running) stop(); else { ids = ids.slice(0, given); memory = null; go.textContent = 'Stop'; pen.start(); } }, 'primary');
  function stop() { pen.stop(); go.textContent = 'Let it write'; }
  const input = h('input', { type: 'text', class: 'word-input', maxlength: 90, value: STARTS[0], autocomplete: 'off', spellcheck: 'false', onchange: () => { const t = tok.encode(input.value); if (t.length) { stop(); ids = t; given = t.length; memory = null; draw(); } } });
  const cell = (v, was) => h('td', { style: { '--share': `${Math.round(Math.max(0, Math.min(60, 26 * (was - v))))}%` } }, num(v, 1)), SHORT = ['Child.', 'Shak.', 'Bible', 'Moby', 'Whit.', 'Aust.'], none = facts.losses.none, extra = size(detours[0]);
  const table = h('div', { class: 'matrix-wrap' }, h('table', { class: 'chance tight' }, h('caption', {}, 'Surprise on pages that nobody has read'), h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Voice'), SHORT.map((t, i) => h('th', { scope: 'col', title: facts.texts[i] }, t)))), h('tbody', {}, h('tr', {}, h('th', { scope: 'row' }, 'none'), none.map((v) => h('td', {}, num(v, 1)))), facts.voices.map((v) => h('tr', {}, h('th', { scope: 'row' }, v.name), facts.losses[v.name].map((l, i) => cell(l, none[i])))))));
  bars(); draw(); check(); paintMap();
  return { el: layout(h('div', { class: 'stack' }, add(desk, [h('li', { class: 'channel names', 'aria-hidden': 'true' }, h('span', {}, 'Text'), h('span', {}, 'Strength of the voice'), h('span', {}, 'Surprise at one of its sentences')), rows.map((r) => r.el)]), h('label', { class: 'word-field' }, h('span', {}, 'A beginning'), input), h('div', { class: 'btn-row' }, go, STARTS.map((t) => button(t, () => { input.value = t; stop(); ids = tok.encode(t); given = ids.length; memory = null; draw(); }, 'quiet'))), story),
    say, h('p', { class: 'pixel-name' }, 'What the voices add to one table of 49,152 numbers'), map, sizes, h('p', { class: 'fine' }, `Blue: larger, orange: smaller. The stripes betray the trick: the whole pattern is made from ${facts.width} columns times ${facts.width} rows. One voice has ${whole(extra)} numbers, ${num((100 * extra) / file.next.size, 1)}% of the ${whole(file.next.size)} that stay untouched.`), table), destroy: sc.destroy };
}
