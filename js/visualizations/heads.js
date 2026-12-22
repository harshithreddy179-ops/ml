// 144 attention heads of a real language model. Each looks at a sentence in its own way, and some follow grammar.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { scope, board, layout, button } from './kit.js';

const GOOD = [[5, 3], [8, 7], [9, 9], [5, 5], [6, 8], [1, 2], [0, 11], [11, 4]], percent = (v) => `${Math.round(100 * v)}%`;
const kindOf = (q) => (q.job ? 'job' : q.marks > 0.7 ? 'marks' : Math.max(q.before, q.after) > 0.5 ? 'step' : 'mixed');

export default async function heads({ layer = 5, head = 3, sentence = 1 } = {}) {
  const file = await (await fetch('assets/data/heads.json')).json(), sc = scope(), found = new Set(); let L = layer, H = head, which = sentence, word = -1;
  const now = () => file.heads[L * 12 + H], text = () => file.sentences[which];
  /** Share of attention from place a to place b; the marks stand first and last. */
  const share = (a, b) => { const n = text().words.length + 2; return ((text().maps.charCodeAt((L * 12 + H) * n * n + a * n + b) - 48) / 63) ** 2; };

  const picture = board(sc, { label: 'From every word on the left to the words it looks at on the right', height: 460, draw(layer2, w, hgt) {
    const words = text().words, all = ['start', ...words, 'end'], n = all.length, step = Math.min(34, (hgt - 40) / n), top = 34, y = (i) => top + step * (i + 0.5), xa = Math.min(118, w * 0.34), xb = w - xa, look = word >= 0 ? [word + 1] : words.map((_, i) => i + 1);
    add(layer2, [s('text', { class: 'map-name', x: xa, y: 16, 'text-anchor': 'end' }, 'looks'), s('text', { class: 'map-name', x: xb, y: 16 }, 'at'),
      look.map((a) => all.map((_, b) => { const v = share(a, b); return v > 0.03 && s('path', { class: `look ${b === 0 || b === n - 1 ? 'mark-look' : ''}`, 'stroke-width': (1 + 7 * v).toFixed(1), 'stroke-opacity': Math.min(1, 0.12 + v).toFixed(2), d: `M${xa + 8} ${y(a)}C${w / 2} ${y(a)} ${w / 2} ${y(b)} ${xb - 8} ${y(b)}` }); })),
      all.map((t, i) => { const mark = i === 0 || i === n - 1; return [!mark && s('g', { class: `look-word ${word === i - 1 ? 'chosen' : ''}`, role: 'button', tabindex: 0, 'aria-pressed': String(word === i - 1), 'aria-label': `${t}: show only this word`, onclick: () => choose(i - 1), onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose(i - 1); } } }, s('rect', { x: 0, y: y(i) - step / 2, width: xa + 4, height: step }), s('text', { x: xa, y: y(i) + 5, 'text-anchor': 'end' }, t)), s('text', { class: `look-to ${mark ? 'dim' : ''}`, x: xb, y: y(i) + 5, 'font-weight': word >= 0 && share(word + 1, i) > 0.4 ? 700 : 500 }, mark ? `(${t})` : t)]; })]);
  } });
  function choose(i) { word = word === i ? -1 : i; draw(); picture.svg.querySelectorAll('.look-word')[i]?.focus(); }
  const cells = Array.from({ length: 144 }, (_, i) => h('button', { type: 'button', class: `head-cell ${kindOf(file.heads[i])}`, 'aria-label': `Layer ${Math.floor(i / 12) + 1}, head ${(i % 12) + 1}`, onclick: () => { pick(Math.floor(i / 12), i % 12); if (file.heads[i].job) { found.add(file.heads[i].job); if (found.size >= 3 && labMilestone('heads:grammar')) toast('Grammar detective', 'You found heads for three different rules of grammar.'); } } }));
  const grid = h('div', { class: 'head-grid', role: 'group', 'aria-label': '144 heads: twelve layers with twelve heads each' }, Array.from({ length: 12 }, (_, l) => [h('span', { 'aria-hidden': 'true' }, l + 1), cells.slice(l * 12, l * 12 + 12)]));
  const title = h('p', { class: 'task-line' }), say = h('p', { class: 'status', role: 'status' }), texts = h('div');
  function pick(l, k) { L = l; H = k; draw(); }
  function draw() {
    const q = now(), job = q.job && file.jobs[q.job]; picture.redraw(); cells.forEach((c, i) => c.setAttribute('aria-pressed', String(i === L * 12 + H))); title.textContent = `Layer ${L + 1}, head ${H + 1}`;
    say.textContent = job ? `This head goes ${job[0]}. It was right in ${percent(q.right)} of ${job[1].toLocaleString('en-US')} cases from a children’s book. The best simple rule, always taking the same step to the left or right, reaches ${percent(q.rival)}.` : q.marks > 0.7 ? `This head spends ${percent(q.marks)} of its attention on the marks at the start and end of the text. Researchers read this as “nothing to do here”.` : Math.max(q.before, q.after) > 0.5 ? `This head looks at the ${q.before > q.after ? 'previous' : 'next'} word: ${percent(Math.max(q.before, q.after))} of its attention goes there.` : `No single job was found for this head. It gives ${percent(q.marks)} to the marks, ${percent(q.before)} to the word before and ${percent(q.after)} to the word after. Many heads are like this.`;
  }
  const sentences = () => swap(texts, h('p', { class: 'lab-name' }, 'Sentence'), h('div', { class: 'choices' }, file.sentences.map((q, i) => h('button', { type: 'button', class: 'choice', 'aria-pressed': String(i === which), onclick: () => { which = i; word = -1; sentences(); draw(); } }, q.words.join(' ').replace(/ ([.,])/g, '$1')))));
  sentences(); draw();
  return { el: layout([title, say, picture.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— thicker: more attention'), h('span', {}, 'Press a word on the left to see it alone'))],
    h('p', { class: 'lab-name' }, 'All heads: layers downwards, heads across'), grid, h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ follows grammar'), h('span', { class: 'k1' }, '■ previous or next word'), h('span', {}, '▨ looks at the marks')), h('p', { class: 'lab-name' }, 'Remarkable ones'), h('div', { class: 'btn-row' }, GOOD.map(([l, k]) => button(`${l + 1}.${k + 1}`, () => pick(l, k), 'quiet'))), texts), destroy: sc.destroy };
}
