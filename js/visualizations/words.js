// Naive Bayes on words: every word adds or removes a little evidence, and the evidence is simply summed.
import { h, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { scope, readouts, segmented, checkbox, layout, num } from './kit.js';

/** Twelve invented messages. Small enough to count by hand. */
export const SPAM = ['win a free prize now', 'free cash call now', 'claim your prize call today', 'urgent cash offer win big', 'free offer reply now', 'you win a cash prize'];
export const FINE = ['are you free for lunch today', 'call me when you are home', 'see you at the class now', 'can you send the notes', 'lunch at home today', 'your class is at two'];
export const split = (text) => text.toLowerCase().match(/\p{L}+/gu) || [];
const count = (list) => { const c = new Map(); list.flatMap(split).forEach((w) => c.set(w, (c.get(w) || 0) + 1)); return c; };
const A = count(SPAM), B = count(FINE), vocabulary = new Set([...A.keys(), ...B.keys()]), total = (c) => [...c.values()].reduce((a, b) => a + b, 0);
/** Log evidence for spam from one word, with `extra` added to every count. */
export const weigh = (word, extra = 1) => Math.log(((A.get(word) || 0) + extra) / (total(A) + extra * vocabulary.size)) - Math.log(((B.get(word) || 0) + extra) / (total(B) + extra * vocabulary.size));
export const known = (word) => vocabulary.has(word);

export default function words({ text = 'free lunch today call now' } = {}) {
  const sc = scope(); let extra = 1;
  const box = h('input', { class: 'field', id: 'words-box', type: 'text', maxlength: 90, value: text, autocomplete: 'off', spellcheck: 'false' }), rows = h('div', { class: 'stack', role: 'list' }), reads = readouts({ p: ['Chance of spam', 'lead'], sum: ['Sum of evidence'], new: ['Words never seen'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    const list = split(box.value), seen = list.filter(known), marks = seen.map((w) => [w, weigh(w, extra)]), sum = marks.reduce((t, m) => t + m[1], 0), p = 1 / (1 + Math.exp(-sum));
    rows.replaceChildren(...list.slice(0, 14).map((w) => { const v = known(w) ? weigh(w, extra) : null, size = v === null ? 0 : Math.min(50, (Number.isFinite(v) ? Math.abs(v) : 9) * 20); return h('div', { class: 'word-row', role: 'listitem' }, h('span', { class: 'mono' }, w), h('span', { class: 'lane' }, v !== null && h('i', { class: v > 0 ? 'b' : 'a', style: { width: `${size}%` } })), h('span', { class: 'num' }, v === null ? 'unknown' : v === Infinity ? '+∞' : v === -Infinity ? '−∞' : `${v > 0 ? '+' : ''}${num(v)}`)); }));
    reads.set({ p: Number.isNaN(p) ? 'undefined' : `${num(100 * p, p > 0.99 || p < 0.01 ? 1 : 0)}%`, sum: Number.isFinite(sum) ? num(sum) : Number.isNaN(sum) ? 'undefined' : sum > 0 ? '+∞' : '−∞', new: String(list.length - seen.length) });
    say.textContent = !list.length ? 'Type a message.' : Number.isNaN(sum) ? 'One word was never seen in spam, another never in normal mail. Without smoothing they give −∞ and +∞, and the sum has no value at all.' : !Number.isFinite(sum) ? 'One word that never appeared in the other pile now decides everything. That is why counts are smoothed.' : Math.abs(sum) < 0.4 ? 'The evidence almost cancels out.' : `Orange bars speak for spam, blue bars against. Added together they give ${num(sum)}.`;
    if (list.length >= 4 && seen.some((w) => ['free', 'win', 'cash', 'prize'].includes(w)) && extra && p < 0.3 && labMilestone('words:disguise')) toast('Good disguise', 'Harmless words outvoted a suspicious one. Real spammers do exactly this.');
  }
  sc.on(box, 'input', draw);
  const smooth = checkbox('Add 1 to every count (smoothing)', true, (v) => { extra = v ? 1 : 0; draw(); });
  const tries = segmented({ show: true, label: 'Examples', value: '', options: [['win free cash now', 'Obvious spam'], ['are you home for lunch', 'Normal'], ['free lunch today call now', 'Mixed'], ['your class notes for the prize you win', 'Disguised']], onchange: (v) => { box.value = v; draw(); } });
  const pile = (title, list) => h('div', {}, h('p', { class: 'lab-name' }, title), h('ul', { class: 'plain-list' }, list.map((t) => h('li', {}, t))));
  draw();
  return { el: layout([h('div', { class: 'pick' }, h('label', { for: 'words-box' }, 'A new message'), box), h('div', { style: { margin: '18px 0 24px' } }, rows), h('div', { class: 'pair' }, pile('Six spam messages', SPAM), pile('Six normal messages', FINE))], reads.el, say, smooth.el, tries.el), destroy: sc.destroy };
}
