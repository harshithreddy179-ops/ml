// Collaborative filtering with neighbours: find people who agree with you, and ask them about a film you have not seen.
import { h, swap, toast, plural } from '../dom.js';
import { labMilestone } from '../progress.js';
import { ALIKE, fromNeighbours } from '../algorithms/ranking.js';
import { scope, slider, segmented, readouts, layout, num } from './kit.js';

const FILMS = ['Under Black Ice', 'Knuckle Street', 'Signal Lost', 'Seven Summers', 'The Wedding Bus', 'Half a Biscuit'];
const PEOPLE = { You: [5, null, 4, 2, null, 1], Asha: [5, 4, 5, 1, 2, null], Ben: [2, 1, null, 5, 5, 4], Chen: [3, 3, 2, 1, 1, null], Devi: [4, 5, 4, null, 2, 2], Emre: [5, 5, 5, 4, 5, 4], Farah: [1, 2, null, 4, 5, 5], Goran: [null, 4, 5, 3, 3, 2] };
const NAMES = Object.keys(PEOPLE);
export default function alike() {
  const sc = scope(), rows = Object.values(PEOPLE).map((r) => [...r]); let way = 'centred', k = 2, film = 1;
  const table = h('div', { class: 'stars-scroll', tabindex: 0, role: 'region', 'aria-label': 'Table of stars' }), work = h('div', { class: 'working' });
  const reads = readouts({ guess: ['Prediction for you', 'lead'], own: ['Your average'], used: ['People asked'] }), say = h('p', { class: 'status', role: 'status' });
  const mean = (r) => { const q = r.filter((v) => v !== null); return q.reduce((a, b) => a + b, 0) / q.length; };
  function draw(byHand) {
    const out = fromNeighbours(rows, 0, film, k, ALIKE[way]), asked = new Map(out.near.map((q) => [q.i, q]));
    const likes = rows.map((r, i) => (i ? ALIKE[way](rows[0], r) : 1));
    swap(table, h('table', { class: 'star-table people' }, h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Person'), FILMS.map((f) => h('th', { scope: 'col' }, f)), h('th', { scope: 'col' }, 'Like you'))),
      h('tbody', {}, rows.map((r, i) => h('tr', { class: asked.has(i) ? 'asked' : i ? null : 'me' }, h('th', { scope: 'row' }, NAMES[i]), r.map((v, j) => (i ? h('td', { class: v === null ? 'blank' : j === film && asked.has(i) ? 'known used' : 'known' }, v === null ? '' : String(v))
        : h('td', { class: j === film ? 'hidden-star' : 'known' }, h('button', { type: 'button', 'aria-label': `${FILMS[j]}: ${v === null ? 'not rated' : plural(v, 'star')}. Press to change.`, 'data-film': j, onclick: () => press(j) }, v === null ? '?' : String(v))))), h('td', { class: 'like' }, i ? num(likes[i]) : ''))))));
    swap(work, h('p', { class: 'lab-name' }, `Working for “${FILMS[film]}”`), h('p', { class: 'num' }, out.near.length ? `${num(out.own, 1)} + (${out.near.map((q) => `${num(q.like)} × ${num(q.stars - q.usual, 1).replace('−', '−')}`).join(' + ')}) / ${num(out.near.reduce((t, q) => t + q.like, 0))} = ${num(out.guess, 1)}` : `Nobody similar has seen it, so your own average is all there is: ${num(out.own, 1)}`),
      h('ul', {}, out.near.map((q) => h('li', {}, `${NAMES[q.i]} gave it ${plural(q.stars, 'star')}, ${num(Math.abs(q.stars - q.usual), 1)} ${q.stars >= q.usual ? 'above' : 'below'} the ${num(q.usual, 1)} that ${NAMES[q.i]} usually gives.`))));
    reads.set({ guess: `${num(Math.max(1, Math.min(5, out.guess)), 1)} stars`, own: num(out.own, 1), used: String(out.near.length) });
    say.textContent = way === 'cosine' ? 'Raw cosine finds nearly everybody alike, because all stars are positive numbers. Even Ben and Farah, with the opposite taste, look close to you.' : 'Each person’s average is subtracted first. Now agreement means liking the same films more than usual, and opposite tastes become negative.';
    if (byHand === 'way' && way === 'centred' && labMilestone('alike:centred')) toast('Fair comparison', 'Generous and strict people can now be compared.');
  }
  /** Your own row: an unrated film becomes the question, a rated one gets the next number of stars. */
  function press(j) { if (rows[0][j] === null) film = j; else { rows[0][j] = (rows[0][j] % 5) + 1; } draw(); table.querySelector(`[data-film="${j}"]`)?.focus(); }
  const pick = segmented({ show: true, label: 'How to compare two people', value: way, options: [['centred', 'After removing averages'], ['cosine', 'Raw stars']], onchange: (v) => { way = v; draw('way'); } });
  const many = slider({ label: 'People to ask', min: 1, max: 5, step: 1, value: k, format: String, oninput: (v) => { k = v; draw(); } });
  draw();
  return { el: h('div', { class: 'stack' }, h('div', {}, h('p', { class: 'lab-name' }, 'Press “?” to choose the question. Press one of your stars to change it'), table), layout([work], reads.el, say, pick.el, many.el)), destroy: sc.destroy };
}
