// A ranked list, and five ways to say how good it is. Move the films and watch which measures care.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { precisionAt, recallAt, averagePrecision, ndcg } from '../algorithms/ranking.js';
import { scope, slider, readouts, layout, button, num } from './kit.js';

const FILMS = [['Signal Lost', 3], ['Under Black Ice', 2], ['Red Lantern Rules', 1], ['Beyond Titan', 1], ['Tiny Giants', 0], ['Seven Summers', 0], ['The Wedding Bus', 0], ['Half a Biscuit', 0]];
const WORDS = ['not for you', 'fine', 'good', 'a favourite'], START = [4, 0, 5, 2, 1, 6, 3, 7];
export default function order() {
  const sc = scope(); let list = START.map((i) => FILMS[i]), k = 3, seed = 1;
  const rows = h('ol', { class: 'ranked' }), reads = readouts({ n: ['NDCG', 'lead'], p: ['Precision on the screen'], r: ['Recall on the screen'], m: ['First good one'], a: ['Average precision'] }), say = h('p', { class: 'status', role: 'status' });
  const best = () => [...FILMS].sort((a, b) => b[1] - a[1]);
  function draw(moved) {
    const grades = list.map((f) => f[1]), top = 2 ** 3 - 1, value = ndcg(grades, k);
    swap(rows, list.map(([name, g], i) => { const weight = 1 / Math.log2(i + 2), inside = i < k; return h('li', { class: inside ? null : 'outside' }, h('span', { class: 'num place' }, i + 1), h('b', {}, name), h('small', {}, WORDS[g]), h('span', { class: 'lane', 'aria-hidden': 'true' }, h('i', { style: { width: `${100 * weight}%` } }), h('s', { style: { width: `${100 * weight * ((2 ** g - 1) / top)}%` } })),
      h('span', { class: 'movers' }, h('button', { type: 'button', 'aria-label': `Move ${name} up`, 'data-move': `${name}-up`, disabled: i === 0, onclick: () => swapWith(i, i - 1, name, 'up') }, '↑'), h('button', { type: 'button', 'aria-label': `Move ${name} down`, 'data-move': `${name}-down`, disabled: i === list.length - 1, onclick: () => swapWith(i, i + 1, name, 'down') }, '↓'))); }));
    reads.set({ n: num(value), p: `${Math.round(100 * precisionAt(grades, k))}%`, r: `${Math.round(100 * recallAt(grades, k))}%`, m: `place ${grades.findIndex((g) => g > 0) + 1}`, a: num(averagePrecision(grades)) });
    say.textContent = value > 0.9999 ? 'The best possible order. NDCG is exactly 1.' : precisionAt(grades, k) === Math.min(k, 4) / k ? 'Precision cannot get any better, yet NDCG still sees that a favourite stands below a film that is only fine.' : grades[0] === 0 ? 'The first place is wasted on a film that is not for you, and the first place counts most.' : 'Every place counts a little less than the one above it. The dark part of each bar is what the film earns there.';
    if (moved && value > 0.9999 && labMilestone('order:best')) toast('In the right order', 'You ranked by hand what a recommender has to learn.');
  }
  function swapWith(i, j, name, way) { [list[i], list[j]] = [list[j], list[i]]; draw(true); (rows.querySelector(`[data-move="${CSS.escape(`${name}-${way}`)}"]:not(:disabled)`) || rows.querySelector(`[data-move^="${CSS.escape(name)}"]:not(:disabled)`))?.focus(); }
  const cut = slider({ label: 'How many films fit on the screen', min: 1, max: 8, step: 1, value: k, format: String, oninput: (v) => { k = v; draw(); } });
  draw();
  return { el: layout([h('p', { class: 'lab-name' }, 'The list as it is shown. The words say how much you would really like it'), rows, h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ What this place is worth'), h('span', {}, '■ What the film earns there'))], reads.el, say, cut.el,
    h('div', { class: 'btn-row' }, button('Shuffle', () => { const r = rng(seed); seed += 1; list = [...FILMS]; for (let i = list.length - 1; i > 0; i -= 1) { const j = Math.floor(r() * (i + 1)); [list[i], list[j]] = [list[j], list[i]]; } draw(); }), button('Worst order', () => { list = best().reverse(); draw(); }))), destroy: sc.destroy };
}
