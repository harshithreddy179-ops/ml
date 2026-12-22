// Finding good settings with a limited number of tries: a grid, luck, or a model of the landscape.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { LANDS, propose, gaussianProcess, improvement } from '../algorithms/search.js';
import { scope, slider, segmented, checkbox, button, readouts, board, layout, linear, axes, num, rush } from './kit.js';
import { plane } from './plane.js';

const WAYS = { grid: 'Grid', random: 'Random', bayes: 'Bayesian' };
/** The score of one training run: the landscape plus a little luck. */
const measure = (land, x, r) => LANDS[land].f(...x) + 0.006 * (r() - 0.5);
export default function tuning({ way: first = 'grid', land: place = 'ridge' } = {}) {
  const sc = scope(); let way = first, land = place, budget = 16, open = false, seed = 3, tries = [], r, says = null, history = {}, sky = null;
  const best = () => tries.reduce((b, t) => (t.score > b.score ? t : b), { score: -1 });
  const peak = (id) => { let m = 0; for (let i = 0; i <= 60; i += 1) for (let j = 0; j <= 60; j += 1) m = Math.max(m, LANDS[id].f(i / 60, j / 60)); return m; };
  const tone = (v) => Math.min(1, Math.max(0, (v - 0.58) / 0.34));
  function ground() { if (open) sky = (x, y) => [0, tone(LANDS[land].f(x, y)) ** 1.4 * 1.9]; else if (way === 'bayes' && says) { const m = says; sky = (x, y) => [0, tone(m([x, y]).mean) ** 1.4 * 1.9]; } else sky = null; }
  const map = plane(sc, { label: 'All possible settings, with the ones tried so far', height: 380, range: [0, 1, 0, 1], role: 'img', names: ['Dial 1', 'Dial 2'], ground: () => sky, cell: 10, draw(sx, sy, w, hgt) {
    const b = best();
    if (!tries.length) return s('text', { class: 'empty', x: (sx(0) + sx(1)) / 2, y: (sy(0) + sy(1)) / 2, 'text-anchor': 'middle' }, 'Each point in here is one pair of settings');
    return [tries.map((t) => [s('path', { class: 'tick-mark', d: `M${sx(t.x[0])} ${hgt - 36}v-7M${sx(0)} ${sy(t.x[1])}h7` }), s('circle', { class: `mark ${t === b ? 'g5' : 'g3'}`, cx: sx(t.x[0]), cy: sy(t.x[1]), r: t === b ? 8 : 4 + 3 * tone(t.score) })]), tries.length > 0 && s('circle', { class: 'wrong-ring', cx: sx(tries.at(-1).x[0]), cy: sy(tries.at(-1).x[1]), r: 12 })];
  } });
  const race = board(sc, { label: 'Best score so far after each try', height: 190, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 44, r: 78, t: 24, b: 36 }, sx = linear(1, 36, pad.l, w - pad.r), sy = linear(0.55, 0.92, hgt - pad.b, pad.t), all = { ...history }; if (tries.length) all[way] = tries.map((t) => t.score);
    const lines = Object.entries(all).map(([id, scores]) => { let m = 0, d = ''; scores.forEach((v, i) => { m = Math.max(m, v); d += `${i ? 'L' : 'M'}${sx(i + 1).toFixed(1)} ${sy(m).toFixed(1)}`; }); return { id, d, m, n: scores.length }; }).sort((a, b) => b.m - a.m);
    let y = -99; const k = { grid: 'a', random: 'b', bayes: 'c' };
    add(layer, [axes({ x: sx, y: sy, w, hgt, pad, xTicks: [1, 9, 18, 27, 36], yTicks: [0.6, 0.7, 0.8, 0.9], xLabel: 'Tries', yLabel: 'Best score so far' }), s('path', { class: 'line-truth', d: `M${sx(1)} ${sy(peak(land))}H${sx(36)}` }),
      lines.map((l) => { y = Math.max(y + 15, sy(l.m) + 4); return [s('path', { class: `line-${k[l.id]}`, d: l.d }), s('circle', { class: `mark g${{ a: 0, b: 1, c: 2 }[k[l.id]]}`, cx: sx(l.n), cy: sy(l.m), r: 3 }), s('text', { class: `end-label ${k[l.id]}`, x: w - pad.r + 6, y }, WAYS[l.id])]; })]);
  } });
  const reads = readouts({ best: ['Best score found', 'lead'], left: ['Tries left'], dial: ['Different values tried of dial 1'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    says = way === 'bayes' && tries.length > 2 ? gaussianProcess(tries.map((t) => t.x), tries.map((t) => t.score)) : null; ground(); map.redraw(); race.redraw();
    const b = best(), top = peak(land), distinct = new Set(tries.map((t) => t.x[0].toFixed(3))).size; go.disabled = tries.length >= budget; go.textContent = tries.length >= budget ? 'All tries used' : 'Spend one try'; rest.disabled = go.disabled;
    reads.set({ best: tries.length ? num(b.score, 3) : '–', left: String(budget - tries.length), dial: String(distinct) });
    if (!tries.length) say.textContent = 'You cannot see the landscape. Each try means training a model once, and the budget is all you have.';
    else if (tries.length < budget) { if (way === 'bayes' && says) { const e = improvement(says(tries.at(-1).x), b.score); say.textContent = tries.length < 5 ? 'It started with four random tries. The blue shading is now its own guess of the landscape.' : `It tries places that look good or that it knows little about. ${e > 0.004 ? 'This one still seems promising.' : 'Nothing looks much better nearby.'}`; } else say.textContent = way === 'grid' ? 'A grid marches through all combinations, whatever it has seen so far.' : 'Every try is an independent draw.'; }
    else say.textContent = `${top - b.score < 0.015 ? 'Found the top, or very nearly.' : `The best possible score is ${num(top, 3)}, so ${num(top - b.score, 3)} is missing.`} ${way === 'grid' ? `${tries.length} tries, but only ${distinct} different values of each dial.` : way === 'random' ? `${distinct} tries gave ${distinct} different values of each dial.` : 'It used what it had learned to choose where to look.'}`;
  }
  function one() { if (tries.length >= budget) return false; const x = propose(way, tries, budget, r); tries.push({ x, score: measure(land, x, r) }); if (tries.length === budget) finish(); return tries.length < budget; }
  function finish() { if (['grid', 'random', 'bayes'].every((id) => id === way || history[id]?.length === budget) && labMilestone('tuning:race')) toast('A fair race', 'You compared three searches with the same budget. That is how searches should be compared.'); }
  let wait = 0; const loop = sc.loop(map.box, () => { wait += 1; if (wait % 14) return true; const more = one(); draw(); return more; });
  const go = button('Spend one try', () => { loop.stop(); one(); draw(); }, 'primary'), rest = button('Spend them all', () => { if (!rush(one, 60)) loop.start(); draw(); });
  const reset = () => { loop.stop(); r = rng(seed); tries = []; draw(); };
  const keep = () => { if (tries.length) history[way] = tries.map((t) => t.score); };
  const ways = segmented({ show: true, label: 'Search', value: way, options: Object.entries(WAYS), onchange: (v) => { keep(); way = v; delete history[v]; reset(); } });
  const lands = segmented({ show: true, label: 'Landscape', value: land, options: Object.entries(LANDS).map(([id, l]) => [id, l.name]), onchange: (v) => { land = v; history = {}; reset(); } });
  const money = slider({ label: 'Budget', min: 4, max: 36, step: 1, value: budget, format: (v) => `${v} tries`, oninput: (v) => { budget = v; history = {}; reset(); } });
  const peek = checkbox('Show the real landscape', false, (v) => { open = v; draw(); });
  reset();
  return { el: layout([map.box, h('p', { class: 'key' }, h('span', {}, '● A try, larger if it scored well'), h('span', { class: 'k1' }, '● The best so far')), race.box], reads.el, say, h('div', { class: 'btn-row' }, go, rest, button('New luck', () => { seed += 1; history = {}; reset(); })), ways.el, money.el, lands.el, peek.el), destroy: sc.destroy };
}
