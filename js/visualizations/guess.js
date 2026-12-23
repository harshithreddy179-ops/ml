// Sixteen gaps, four sizes of GPT-2, and you. What must a model know to guess the next word?
import { h, s, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { scope, layout, button, board, linear } from './kit.js';

const percent = (v) => (v >= 0.995 ? '>99%' : v < 0.01 ? '<1%' : `${Math.round(100 * v)}%`);
/** How the models did on one gap: true for every size that gave the right word the highest chance of the four. */
export const hits = (gap) => gap.chance.map((c) => c.every((v) => v <= c[0]));

export default async function guess() {
  const { models, gaps } = await fetch('assets/data/guess.json').then((r) => r.json()), sc = scope(), sizes = models.map((m) => m.split(', ')[1]);
  const main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }), said = Array(gaps.length).fill(null); let at = 0;
  const order = gaps.map((g, k) => g.options.map((_, i) => i).sort((a, b) => ((a * 7 + k * 5) % 11) - ((b * 7 + k * 5) % 11)));     // the same mixed order for everybody
  const say = h('p', { class: 'status', role: 'status' }), strip = h('ol', { class: 'gap-strip' }), done = () => said.filter((v) => v !== null).length;
  const chart = board(sc, { label: 'How many gaps each size of GPT-2 filled correctly, and how many you did', height: 210, role: 'img', draw(g, w, hgt) {
    const seen = gaps.filter((_, i) => said[i] !== null), rows = [...sizes.map((n, k) => [n, seen.filter((q) => hits(q)[k]).length, 'px-a']), ['You', said.filter((v) => v === 0).length, 'px-b']], y = (i) => 14 + i * ((hgt - 34) / rows.length), x = linear(0, gaps.length, 92, w - 34);
    g.append(...rows.map(([name, n, cls], i) => s('g', {}, s('text', { x: 84, y: y(i) + 18, 'text-anchor': 'end' }, name), s('rect', { class: 'track', x: x(0), y: y(i) + 4, width: x(gaps.length) - x(0), height: 18 }), s('rect', { class: cls, x: x(0), y: y(i) + 4, width: x(n) - x(0), height: 18 }), s('text', { class: 'ink', x: x(n) + 7, y: y(i) + 18 }, String(n)))));
  } });
  function table(gap) {
    return h('div', { class: 'matrix-wrap' }, h('table', { class: 'chance' }, h('caption', {}, 'How each model divides its trust between these four words'), h('thead', {}, h('tr', {}, h('th', {}, h('span', { class: 'sr' }, 'Word')), sizes.map((n) => h('th', { scope: 'col' }, n)))),
      h('tbody', {}, order[at].map((i) => h('tr', { class: i ? '' : 'right' }, h('th', { scope: 'row' }, gap.options[i]), gap.chance.map((c) => { const part = c[i] / c.reduce((a, b) => a + b, 0); return h('td', { style: { '--share': `${Math.round(60 * part)}%` } }, percent(part)); }))))));
  }
  function draw() {
    const gap = gaps[at], mine = said[at], open = mine === null, [before, after] = [gap.text, ''];
    swap(main, h('p', { class: 'lab-name' }, `${at + 1} of ${gaps.length}: ${gap.kind}`), h('p', { class: 'gap-line' }, before.split('\n').map((l, i) => [i ? h('br') : null, l]), before.at(-1) === '(' ? '' : ' ', h('b', {}, open ? '?' : gap.options[0]), after),
      open ? h('div', { class: 'choices two' }, order[at].map((i) => h('button', { type: 'button', class: 'choice', onclick: () => { said[at] = i; draw(); finish(); } }, gap.options[i]))) : [table(gap), h('p', {}, gap.why)],
      h('div', { class: 'btn-row' }, !open && at + 1 < gaps.length && button('Next', () => { at += 1; draw(); main.querySelector('.choice')?.focus(); }, 'primary'), !open && done() < gaps.length && at + 1 === gaps.length && button('To the open ones', () => { at = said.indexOf(null); draw(); }, 'primary')));
    swap(strip, gaps.map((g, i) => h('li', {}, h('button', { type: 'button', class: said[i] === null ? '' : said[i] === 0 ? 'ok' : 'no', 'aria-current': i === at ? 'step' : null, 'aria-label': `${i + 1}: ${g.kind}${said[i] === null ? '' : said[i] === 0 ? ', right' : ', other word'}`, onclick: () => { at = i; draw(); } }, String(i + 1)))));
    const right = hits(gap), first = right.indexOf(true), free = gap.free.at(-1);
    say.textContent = open ? 'What comes next? Choose first. Then you see what the four models think.' : `${mine === 0 ? 'Right.' : `You chose “${gap.options[mine]}”. The word was “${gap.options[0]}”.`} ${right.every(Boolean) ? 'All four sizes prefer the right word.' : first < 0 ? 'None of the four sizes finds it.' : right.slice(first).every(Boolean) ? `The models get it from ${sizes[first]} numbers on.` : 'The sizes disagree, and not in order.'} Free to say anything, the largest gives “${gap.options[0]}” ${percent(gap.chance.at(-1)[0])}${free[0].trim() === gap.options[0] ? ', more than any other word' : `. Its first idea would be “${free[0].trim() || '↵'}” with ${percent(free[1])}`}.`;
    chart.redraw();
  }
  function finish() {
    if (done() < gaps.length) return;
    const you = said.filter((v) => v === 0).length, best = Math.max(...sizes.map((_, k) => gaps.filter((g) => hits(g)[k]).length));
    if (labMilestone('guess:all')) toast('Sixteen gaps', `You filled ${you}, the best model ${best}. To predict the next word is a test of nearly everything.`);
  }
  swap(side, say, h('p', { class: 'lab-name' }, 'All gaps'), strip, h('p', { class: 'pixel-name' }, 'Right words so far'), chart.box, h('p', { class: 'fine' }, 'The number of a model is the count of its adjustable numbers. All four read web pages and learned one single thing: to predict the next token.'));
  draw();
  return { el: layout(main, side), destroy: sc.destroy };
}
