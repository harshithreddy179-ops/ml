// Matrix factorization on a small table of stars. Rate a few films yourself and watch the blanks fill in.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng, gaussian } from '../algorithms/random.js';
import { start, pass, guess, rmse } from '../algorithms/factors.js';
import { scope, slider, button, readouts, board, layout, linear, num, rush, beside } from './kit.js';

export const FILMS = [['Under Black Ice', 'thriller'], ['Knuckle Street', 'action'], ['Red Lantern Rules', 'action'], ['Signal Lost', 'science fiction'], ['Beyond Titan', 'science fiction'], ['Letters to Nobody', 'drama'], ['Seven Summers', 'romance'], ['The Wedding Bus', 'romance'], ['Half a Biscuit', 'comedy'], ['Tiny Giants', 'comedy']];
const WHO = ['You', 'Asha', 'Ben', 'Chen', 'Devi', 'Emre', 'Farah', 'Goran', 'Hana', 'Ivo', 'Jaya', 'Kofi'];
const TRAIT = [[1, 0.1], [1, -0.4], [0.9, -0.3], [0.6, 0.4], [0.5, 0.7], [-0.4, 1], [-0.7, 0.7], [-0.9, 0.1], [-0.6, -0.9], [-0.4, -1]];
/** Invented viewers: two hidden tastes, a mood, some noise, and many blanks. A fifth of the stars is kept for testing. */
export function makeTable(seed = 1) {
  const r = rng(seed), known = [], test = [];
  for (let u = 1; u < WHO.length; u += 1) { const t = [(u % 2 ? 1 : -1) * (0.7 + 0.5 * r()), (u % 4 < 2 ? 1 : -1) * (0.4 + 0.6 * r())], mood = 0.25 * gaussian(r); TRAIT.forEach((q, i) => { if (r() < 0.66) (r() < 0.2 ? test : known).push([u, i, Math.min(5, Math.max(1, Math.round(3.3 + mood + 1.25 * (t[0] * q[0] + t[1] * q[1]) + 0.35 * gaussian(r))))]); }); }
  return { known, test };
}
export default function tastes() {
  const sc = scope(), { known, test } = makeTable(); let mine = new Map([[0, 5], [3, 4], [8, 2]]), size = 2, decay = 0.1, m, epoch = 0, r = rng(2);
  const list = () => [...known, ...[...mine].map(([i, v]) => [0, i, v])];
  const cell = new Map(), star = new Map();
  const grid = h('table', { class: 'star-table' }, h('caption', { class: 'sr' }, 'Stars given and predicted'), h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Film'), WHO.slice(1).map((w) => h('th', { scope: 'col' }, w)))),
    h('tbody', {}, FILMS.map(([name], i) => h('tr', {}, h('th', { scope: 'row' }, name), WHO.slice(1).map((_, k) => { const td = h('td'); cell.set(`${k + 1}-${i}`, td); return td; })))));
  const you = h('div', { class: 'cols' }, FILMS.map(([name], i) => { const row = h('div', { class: 'you-row' }), out = h('span', { class: 'num' }); const keys = [1, 2, 3, 4, 5].map((v) => h('button', { type: 'button', 'aria-label': `${name}: ${v} ${v === 1 ? 'star' : 'stars'}`, onclick: () => { if (mine.get(i) === v) mine.delete(i); else mine.set(i, v); epoch = Math.min(epoch, 40); drawStars(); go(); } }, '★')); star.set(i, { keys, out, row }); row.append(h('b', {}, name), h('span', { class: 'star-keys' }, keys), out); return row; }));
  const map = board(sc, { label: 'Films and people placed by what was learned about them', height: 320, role: 'img', draw(layer, w, hgt) {
    const xy = (v) => [v[0] || 0, v[1] || 0], pts = [...m.Q.map(xy), ...m.P.map(xy)], lim = Math.max(0.6, ...pts.flat().map(Math.abs)) * 1.15, sx = linear(-lim, lim, 12, w - 12), sy = linear(-lim, lim, hgt - 12, 12), kinds = ['thriller', 'action', 'science fiction', 'drama', 'romance', 'comedy'];
    add(layer, [s('path', { class: 'part', d: `M12 ${sy(0)}H${w - 12}M${sx(0)} 12V${hgt - 12}` }), m.P.slice(1).map((p) => s('circle', { class: 'stray', cx: sx(xy(p)[0]), cy: sy(xy(p)[1]), r: 3.5 })), m.Q.map((q, i) => s('rect', { class: `mark g${[3, 3, 0, 2, 1, 5][kinds.indexOf(FILMS[i][1])]}`, x: sx(xy(q)[0]) - 4, y: sy(xy(q)[1]) - 4, width: 8, height: 8 })), s('circle', { class: 'p-dot', cx: sx(xy(m.P[0])[0]), cy: sy(xy(m.P[0])[1]), r: 9 })]);
    if (!epoch) return; // before learning everybody stands in the middle, and names would cover each other
    const named = [{ at: xy(m.P[0]), text: 'You', size: 14, gap: 9 }, ...m.Q.map((q, i) => ({ at: xy(q), text: FILMS[i][0], size: 12.5, gap: 4 }))].map((p) => ({ ...p, x: sx(p.at[0]), y: sy(p.at[1]) }));
    add(layer, beside(named, w, hgt).map((at, i) => s('text', { class: `map-name ${i ? '' : 'strong'}`, ...at }, named[i].text)));
  } });
  const reads = readouts({ test: ['Typical miss on hidden stars', 'lead'], train: ['Typical miss on known stars'], n: ['Passes over the data'] }), say = h('p', { class: 'status', role: 'status' });
  function drawStars() { star.forEach(({ keys, out, row }, i) => { const g = mine.get(i), v = Math.min(5, Math.max(1, guess(m, 0, i))); keys.forEach((k, j) => { k.className = g ? (j < g ? 'given' : '') : epoch && j < Math.round(v) ? 'guess' : ''; k.setAttribute('aria-pressed', String(g === j + 1)); }); out.textContent = g ? 'yours' : epoch ? num(v, 1) : '–'; row.classList.toggle('mine', Boolean(g)); }); }
  function draw() {
    const had = new Map(known.map(([u, i, v]) => [`${u}-${i}`, v])), hidden = new Map(test.map(([u, i, v]) => [`${u}-${i}`, v]));
    cell.forEach((td, key) => { const [u, i] = key.split('-').map(Number), g = Math.min(5, Math.max(1, guess(m, u, i))); td.className = had.has(key) ? 'known' : hidden.has(key) ? 'hidden-star' : 'blank'; td.textContent = had.has(key) ? had.get(key) : epoch ? num(g, 1) : ''; if (!had.has(key) && epoch) td.style.setProperty('--w', `${Math.round(((g - 1) / 4) * 55)}%`); else td.style.removeProperty('--w'); });
    drawStars(); map.redraw(); reads.set({ test: epoch ? `${num(rmse(m, test))} stars` : '–', train: epoch ? `${num(rmse(m, list()))} stars` : '–', n: String(epoch) });
    const blanks = FILMS.map((_, i) => i).filter((i) => !mine.has(i)), top = blanks.sort((a, b) => guess(m, 0, b) - guess(m, 0, a))[0];
    say.textContent = !epoch ? 'Blanks everywhere. Press learn.' : !mine.size ? 'You have rated nothing, so your vector is close to zero and you get what is popular. This is the cold start.' : epoch < 150 ? 'Every star pulls one person and one film a little closer together, or pushes them apart.' : top === undefined ? 'You have rated everything. Remove a star by pressing it again.' : rmse(m, test) > 4 * rmse(m, list()) ? 'The known stars are now learned by heart. The hidden stars, which it never saw, tell the truth.' : `Its suggestion for you: ${FILMS[top][0]}, about ${num(Math.min(5, guess(m, 0, top)), 1)} stars.`;
  }
  const one = () => { pass(m, list(), { rate: 0.025, decay, random: r }); epoch += 1; return epoch < 300; };
  const loop = sc.loop(map.box, () => { let more = true; for (let i = 0; i < 2 && more; i += 1) more = one(); if (epoch % 6 < 2 || !more) draw(); if (!more) done(); return more; });
  const done = () => { if (mine.size >= 5 && labMilestone('tastes:known')) toast('It knows you a little', 'Five stars were enough to place you on the map of tastes.'); };
  function go() { if (epoch >= 300) epoch = 200; if (rush(one, 400)) { draw(); done(); } else loop.start(); }
  function reset() { loop.stop(); r = rng(2); m = start(WHO.length, FILMS.length, size, 3); epoch = 0; draw(); }
  const sizes = slider({ label: 'Hidden tastes per person and film', min: 0, max: 6, step: 1, value: size, format: String, oninput: (v) => { size = v; reset(); go(); } });
  const calm = slider({ label: 'Penalty on large numbers', min: 0, max: 0.4, step: 0.01, value: decay, oninput: (v) => { decay = v; reset(); go(); } });
  reset();
  return { el: h('div', { class: 'stack' }, layout([h('p', { class: 'lab-name' }, 'Your stars. Press one to change it, press again to remove it'), you, map.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● You'), h('span', {}, '○ Other viewers'), h('span', {}, '■ Films'))], reads.el, say, h('div', { class: 'btn-row' }, button('Learn', go, 'primary'), button('Forget everything', reset)), sizes.el, calm.el), h('div', {}, h('p', { class: 'lab-name' }, 'The whole table. Bold stars were given, the others are predicted'), h('div', { class: 'stars-scroll', tabindex: 0, role: 'region', 'aria-label': 'Table of stars' }, grid))), destroy: sc.destroy };
}
