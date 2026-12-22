// 500 real review sentences and what a small model said about them. Find out where it fails, then read why.
import { h, swap, toast, plural } from '../dom.js';
import { labMilestone } from '../progress.js';
import { scope, readouts, layout, button } from './kit.js';

const words = (t) => t.split(/\s+/).filter((w) => /[a-z]/i.test(w)).length;
export const SLICES = [
  ['all', 'All sentences', () => true],
  ['not', 'Has “not”, “no” or “never”', (q) => /\b(not|no|never|nothing|neither|nor|without|lacks?)\b|n't/.test(q.t)],
  ['but', 'Has “but”, “though” or “despite”', (q) => /\b(but|though|although|yet|however|despite|while)\b/.test(q.t)],
  ['short', 'Fewer than 12 words', (q) => words(q.t) < 12],
  ['long', 'More than 25 words', (q) => words(q.t) > 25],
  ['unsure', 'The model was unsure (40 to 60%)', (q) => q.p > 0.4 && q.p < 0.6],
  ['sure', 'The model was sure (over 75%)', (q) => q.p > 0.75 || q.p < 0.25],
];
let loading;
const load = () => (loading ??= fetch(new URL('../../assets/data/mistakes.json', import.meta.url)).then((r) => { if (!r.ok) throw new Error('mistakes.json'); return r.json(); }).catch((e) => { loading = null; throw e; }));
export const failed = (q) => (q.p > 0.5 ? 1 : 0) !== q.y;

export default async function mistakes() {
  const sc = scope(), { items, trained } = await load(), share = (list) => (list.length ? list.filter(failed).length / list.length : 0), overall = share(items);
  let at = 'all', shown = 0; const seen = new Set();
  const pc = (v) => `${Math.round(100 * v)}%`, groups = SLICES.map(([id, name, test]) => ({ id, name, list: items.filter(test) })), most = Math.max(...groups.map((g) => share(g.list)));
  const rows = groups.map((g) => h('button', { type: 'button', class: 'col-row slice', onclick: () => { at = g.id; shown = 0; seen.add(at); draw(); } }, h('b', {}, g.name), h('span', { class: 'num' }, pc(share(g.list))), h('span', { class: 'lane' }, h('i', { style: { width: `${(share(g.list) / most) * 100}%` } }), h('s', { style: { left: `${(overall / most) * 100}%` } }))));
  const reads = readouts({ rate: ['Wrong in this group', 'lead'], size: ['Sentences in it'], part: ['Share of all mistakes'] }), say = h('p', { class: 'status', role: 'status' }), card = h('div', { class: 'mistake', role: 'group', 'aria-label': 'One wrong answer' });
  /** The words that pushed the model are underlined: solid towards good, dashed towards bad. */
  const marked = (q) => q.t.split(/([a-z']+)/).map((part) => { const hit = q.why?.find(([w]) => w === part); return hit ? h('mark', { class: hit[1] > 0 ? 'up' : 'down' }, part) : part; });
  function draw() {
    const g = groups.find((x) => x.id === at), wrong = g.list.filter(failed), q = wrong[shown % Math.max(1, wrong.length)], rate = share(g.list), all = items.filter(failed).length;
    rows.forEach((r, i) => r.setAttribute('aria-pressed', String(groups[i] === g)));
    reads.set({ rate: pc(rate), size: String(g.list.length), part: pc(wrong.length / all) });
    say.textContent = { all: `A small model trained on ${trained.toLocaleString('en-US')} other sentences. Which kind of sentence gives it trouble? Guess before you press.`, not: `The usual suspect is innocent: ${pc(rate)} here against ${pc(overall)} overall. This is why you measure.`, but: 'Here is the real weakness. These sentences praise and complain at once, and the model only counts words.', short: 'Few words, few contradictions. Short sentences are easy for it.', long: `Close to the average, ${pc(rate)} against ${pc(overall)}. Length alone is not the problem.`, unsure: 'It knows when it does not know. These could go to a person.', sure: wrong.length ? 'When it is this sure, it is nearly always right.' : 'Not one mistake when it was this sure. Its confidence means something.' }[at];
    if (!q) { swap(card, h('p', {}, 'No wrong answers in this group.')); return; }
    swap(card, h('p', { class: 'mistake-text' }, marked(q)), h('p', { class: 'mistake-said' }, h('span', {}, 'Really: ', h('b', {}, q.y ? 'positive' : 'negative')), h('span', {}, 'The model: ', h('b', {}, q.p > 0.5 ? 'positive' : 'negative'), `, ${pc(Math.max(q.p, 1 - q.p))} sure`)),
      h('div', { class: 'btn-row' }, button('Next mistake', () => { shown += 1; draw(); if (seen.has('but') && seen.has('not') && shown >= 5 && labMilestone('mistakes:read')) toast('A reader of mistakes', 'You compared groups first, then read real examples. That is error analysis.'); }), h('span', { class: 'fine' }, `${(shown % wrong.length) + 1} of ${plural(wrong.length, 'mistake')}`)));
  }
  draw();
  return { el: layout([h('p', { class: 'lab-name' }, 'How often is it wrong? The small line marks the average'), h('div', { class: 'cols' }, rows)], reads.el, say, card, h('p', { class: 'key' }, h('span', {}, h('mark', { class: 'up' }, 'pushed towards positive')), h('span', {}, h('mark', { class: 'down' }, 'pushed towards negative')))), destroy: sc.destroy };
}
