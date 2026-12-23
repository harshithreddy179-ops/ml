// Which picture is better? Blind votes between painters, the ranking they lead to, and how many votes a ranking needs.
import { h, s, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { points, spread, round, counts, onTop, votesNeeded } from '../algorithms/arena.js';
import { rng } from '../algorithms/random.js';
import { putPicture } from './noise.js';
import { scope, slider, segmented, layout, button, readouts, board, linear, num } from './kit.js';

const FULL = 15, NAMES = { '1,25': 'Listens as learned', '2,25': 'Listens twice as hard', '8,25': 'Listens eight times as hard', '2,5': 'Only 5 steps', '2,2': 'Only 2 steps', real: 'Real digits' };
const whole = (v) => Math.round(v).toLocaleString('en-US'), percent = (v) => (v > 0.9995 ? 'more than 99.9%' : `${num(100 * v, v > 0.99 ? 1 : 0)}%`);

export default async function arena({ tab = 'vote' } = {}) {
  const [facts, raw] = await Promise.all([fetch('assets/data/noise.json').then((r) => r.json()), fetch('assets/data/painted.bin').then((r) => r.arrayBuffer())]), sc = scope(), bytes = new Uint8Array(raw), S = facts.side, who = facts.votes.map((v) => NAMES[String(v)]), n = who.length;
  const about = facts.votes.map((v) => (v === 'real' ? facts.real : facts.rows.find((r) => r.guide === v[0] && r.steps === v[1])));
  const picture = (c, digit, k, size = '') => { const at = ((c * 10 + digit) * 6 + k) * S * S, el = h('canvas', { class: `painted ${size}`, width: S, height: S, 'aria-hidden': 'true' }); putPicture(el, Array.from(bytes.subarray(at, at + S * S), (v) => v / 127.5 - 1), S); return el; };
  const main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' }), dice = rng(Date.now() % 1e9); let votes = [], plan = round(n, dice), at = 0, wall = 7, shown = false;

  /* 1. Voting */
  function pair() {
    if (at === plan.length) { plan = plan.concat(round(n, dice)); } const [a, b] = plan[at], digit = Math.floor(dice() * 10), card = (c, name, wins) => h('button', { type: 'button', class: 'duel-card', 'aria-label': `The ${name} picture is better`, onclick: () => vote(wins) }, picture(c, digit, Math.floor(dice() * 6), 'big'), h('span', {}, name));
    return [h('p', { class: 'duel-ask' }, 'Somebody asked for a handwritten ', h('b', {}, String(digit)), '. Which one is better?'), h('div', { class: 'duel' }, card(a, 'left', [a, b]), card(b, 'right', [b, a])), h('div', { class: 'btn-row' }, button('I cannot decide', () => vote([a, b, true]), 'quiet'))];
  }
  function vote(v) { votes.push(v); at += 1; if (votes.length === FULL) { shown = true; if (labMilestone('arena:votes')) toast('Your ranking', 'Fifteen duels, and every painter has met every other one once.'); } voteTab(votes.length); }
  const ladder = board(sc, { label: 'Your ranking with its uncertainty', height: 250, role: 'img', draw(g, w, hgt) {
    const p = points(n, votes), band = spread(n, votes), order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]), most = Math.max(350, ...band.flat().map(Math.abs)) * 1.05, x = linear(-most, most, 12, w - 12), y = (k) => 30 + (k * (hgt - 44)) / n;
    g.append(s('line', { class: 'zero-line', x1: x(0), x2: x(0), y1: 14, y2: hgt - 8 }), ...order.flatMap((i, k) => [s('text', { class: 'rung', x: 12, y: y(k) }, `${k + 1}. ${who[i]}`), s('line', { class: `reach ${who[i] === 'Real digits' ? 'real' : ''}`, x1: x(band[i][0]), x2: x(band[i][1]), y1: y(k) + 12, y2: y(k) + 12 }), s('circle', { class: who[i] === 'Real digits' ? 'px-b' : 'px-a', cx: x(p[i]), cy: y(k) + 12, r: 6 })]));
  } });
  function walls() {
    return h('div', { class: 'matrix-wrap' }, h('table', { class: 'walls' }, h('caption', { class: 'sr' }, `Six pictures of the digit ${wall} by each painter`), h('tbody', {}, who.map((name, c) => h('tr', {}, h('th', { scope: 'row' }, name), h('td', {}, h('div', { class: 'wall' }, [0, 1, 2, 3, 4, 5].map((k) => picture(c, wall, k)))))))));
  }
  const table = () => h('div', { class: 'matrix-wrap' }, h('table', { class: 'chance' }, h('caption', {}, 'What a program measured on 1,000 pictures each'), h('thead', {}, h('tr', {}, h('th', {}, h('span', { class: 'sr' }, 'Painter')), ['Readable', 'Variety', 'Distance'].map((t) => h('th', { scope: 'col' }, t)))), h('tbody', {}, who.map((name, c) => h('tr', {}, h('th', { scope: 'row' }, name), h('td', {}, `${num(100 * about[c].right, 0)}%`), h('td', {}, num(about[c].variety, 1)), h('td', { style: { '--share': `${Math.round(58 * Math.exp(-about[c].distance / 9))}%` } }, num(about[c].distance, 1)))))));
  function voteTab(focus) {
    swap(main, ...pair(), shown ? [h('p', { class: 'pixel-name' }, `Your ranking after ${votes.length} votes`), ladder.box, h('p', { class: 'key' }, h('span', {}, 'Dot: estimate from your votes. Line: where it could be by luck, in 90 of 100 cases.'))] : null);
    if (focus) main.querySelector('.duel-card').focus({ preventScroll: true });
    const best = shown ? points(n, votes).reduce((b, v, i, p) => (v > p[b] ? i : b), 0) : null;
    swap(side, h('p', { class: 'status', role: 'status' }, shown ? `So far you like “${who[best]}” best. ${who[best] === 'Real digits' ? 'No painter fooled you.' : 'You put a machine above real handwriting.'} The lines overlap a lot: ${votes.length} votes are few.` : `Duel ${votes.length + 1} of ${FULL}. Six painters hide behind the pictures. One of them is no painter at all: those digits were written by people.`), h('div', { class: 'meter', 'aria-hidden': 'true' }, h('i', { style: { width: `${Math.min(100, (100 * votes.length) / FULL)}%` } })),
      shown ? [h('p', { class: 'lab-name' }, 'What single duels cannot show'), h('div', { class: 'ten' }, segmented({ label: 'Digit', show: true, value: String(wall), options: [...'0123456789'].map((d) => [d, d]), onchange: (v) => { wall = Number(v); side.querySelector('.walls').parentNode.replaceWith(walls()); } }).el), walls(), h('p', {}, 'Look at a whole row. The painters that listen hard, or take few steps, repeat themselves. In a duel you see one picture and cannot notice that.'), table(), h('p', { class: 'fine' }, 'Distance compares the 1,000 pictures with 4,000 real ones as a whole: smaller is better. It punishes both ugly pictures and missing variety. The real digits get a small distance too, because they are other digits.'), h('div', { class: 'btn-row' }, button('Start again', () => { votes = []; at = 0; plan = round(n, dice); shown = false; voteTab(); }, 'quiet'))] : h('p', { class: 'fine' }, 'You do not learn who painted what until the end. Knowing the names would change your votes. The left and right arrow keys work too.')); if (shown) ladder.redraw();
  }
  sc.on(main, 'keydown', (e) => { const k = { ArrowLeft: 0, ArrowRight: 1 }[e.key], cards = main.querySelectorAll('.duel-card'); if (k !== undefined && cards.length) { e.preventDefault(); cards[k].click(); } });

  /* 2. How many votes? */
  let share = 0.55, many = 20; const reads = readouts({ top: ['The better one ends on top in', 'lead'], need: ['Votes needed for 95 of 100'] }), say = h('p', { class: 'status', role: 'status' });
  const bars = board(sc, { label: 'How often the better one wins how many votes', height: 300, role: 'img', draw(g, w, hgt) {
    const c = counts(many, share), sd = Math.sqrt(many * share * (1 - share)), low = Math.max(0, Math.floor(Math.min(many / 2, many * share) - 4 * sd - 1)), high = Math.min(many, Math.ceil(Math.max(many / 2, many * share) + 4 * sd + 1)), x = linear(low - 0.5, high + 0.5, 8, w - 8), group = Math.max(1, Math.round((high - low) / Math.min(90, w / 5))), piles = []; for (let k = low; k <= high; k += group) piles.push([k, c.slice(k, k + group).reduce((a, b) => a + b, 0)]);
    const y = linear(0, Math.max(...piles.map((p) => p[1])), hgt - 34, 34), wide = Math.max(1, (x(group) - x(0)) * 0.84), sideOf = (k) => (2 * (k + (group - 1) / 2) > many ? 'px-a' : 'px-b');
    g.append(...piles.map(([k, p]) => s('rect', { class: sideOf(k), x: x(k + (group - 1) / 2) - wide / 2, y: y(p), width: wide, height: Math.max(0, y(0) - y(p)) })), s('line', { class: 'zero-line', x1: x(many / 2), x2: x(many / 2), y1: 26, y2: y(0) }), s('text', { class: 'axis-name', x: x(many / 2), y: 16, 'text-anchor': 'middle' }, 'half of the votes'), s('text', { class: 'axis-name', x: 8, y: hgt - 10 }, `${low} votes`), s('text', { class: 'axis-name', x: w - 8, y: hgt - 10, 'text-anchor': 'end' }, `${high} votes for the better one`));
  } });
  function drawMany() {
    const top = onTop(many, share), need = share > 0.5 ? votesNeeded(share) : null; reads.set({ top: percent(top), need: need ? whole(need) : 'no number' }); bars.redraw();
    say.textContent = share === 0.5 ? 'Both are equally good. Whoever is on top got there by luck, however many votes you collect.' : top < 0.8 ? `With ${whole(many)} votes, luck still decides often: the worse one comes out on top in ${percent(1 - top)} of all cases.` : top < 0.95 ? 'Better, but nobody should publish this ranking yet.' : `Enough: with ${whole(many)} votes, the ranking is right in at least 95 of 100 cases.`;
    if (share > 0.5 && share <= 0.55 && top >= 0.95 && labMilestone('arena:many')) toast('A small lead needs many votes', `If the better one wins ${percent(share)} of the duels, ${whole(need)} votes are needed.`);
  }
  function manyTab() {
    swap(main, slider({ label: 'The better one wins this share of the duels', min: 0.5, max: 0.8, step: 0.01, value: share, format: (v) => `${Math.round(100 * v)}%`, oninput: (v) => { share = v; drawMany(); } }).el, slider({ label: 'Votes', min: 5, max: 3000, step: 1, value: many, log: true, format: whole, oninput: (v) => { many = Math.round(v); drawMany(); } }).el, bars.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '■ the better one is ahead'), h('span', { class: 'k1' }, '■ the worse one is ahead')));
    swap(side, reads.el, say, h('p', {}, 'Every bar says how often the better one gets that many votes, if people vote again and again. The amber bars are the cases in which the ranking comes out the wrong way round.'), h('p', { class: 'fine' }, 'Calculated exactly from the binomial distribution. It assumes that all votes are independent and that nobody votes for the longer answer or the prettier layout. Real voters do that too.')); drawMany();
  }
  const open = (v) => (v === 'vote' ? voteTab() : manyTab()); open(tab);
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'Part', options: [['vote', 'Vote'], ['many', 'How many votes?']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
