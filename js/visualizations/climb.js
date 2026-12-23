// Climbing a leaderboard without any model, only with coins and patience.
import { h, s, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { board as leaderboard } from '../algorithms/climb.js';
import { scope, slider, layout, button, readouts, board, linear, num } from './kit.js';

export default function climb() {
  const sc = scope(); let open = 500, seed = 1, game, opened = false, goal = 0;
  const picture = board(sc, { label: 'The public score and the sealed score after every entry', height: 300, role: 'img', draw(g, w, hgt) {
    const h2 = game.history, n = Math.max(50, h2.length), top = Math.max(0.6, ...h2.map((d) => d.open + 0.02)), x = linear(0, n, 46, w - 10), y = linear(0.44, top, hgt - 26, 12); g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8].filter((t) => t <= top).map((t) => [s('line', { x1: 46, x2: w - 10, y1: y(t), y2: y(t) }), s('text', { x: 40, y: y(t) + 4, 'text-anchor': 'end' }, `${Math.round(100 * t)}%`)]), s('text', { x: w - 10, y: hgt - 7, 'text-anchor': 'end' }, `${n} entries`)), s('line', { class: 'base', x1: 46, x2: w - 10, y1: y(0.5), y2: y(0.5) }));
    const path = (k) => `M${h2.map((d) => `${x(d.entries)} ${y(Math.max(0.44, d[k]))}`).join('L')}`; if (h2.length > 1) g.append(s('path', { class: 'size-line on', d: path('open') }), ...(opened ? [s('path', { class: 'size-line sealed-line', d: path('secret') })] : []));
  } });
  const reads = readouts({ open: ['Public score', 'lead'], secret: ['Sealed score'], entries: ['Entries'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    picture.redraw(); const last = game.history.at(-1); reads.set({ open: last ? `${num(100 * last.open, 1)}%` : '–', secret: last ? (opened ? `${num(100 * last.secret, 1)}%` : 'sealed') : '–', entries: String(game.entries) });
    say.textContent = !last ? 'Every entry is a row of coin tosses. Those above 50% on the public list are kept, and all that were kept vote together.' : opened ? `On questions that nobody could try out, the coins are still coins. The public score rose only because we asked it ${last.entries} times.` : last.open > 0.58 ? 'A score that would impress people. There is no model, and nothing was learned about the world. Open the sealed part.' : 'It rises. Go on.';
    if (last && last.open >= 0.65 && labMilestone('climb:high')) toast('65% with coins', 'A leaderboard is a test set that many people ask again and again.'); if (opened && last.open - last.secret > 0.1 && labMilestone('climb:fall')) toast('A deep fall', 'More than ten points lost when the sealed part was opened.');
  }
  const start = () => { loop.stop(); game = leaderboard(open, 2000, rng(seed)); opened = false; goal = 0; draw(); };
  const loop = sc.loop(picture.box, () => { for (let i = 0; i < 3 && game.entries < goal; i += 1) game.enter(); draw(); return game.entries < goal; });
  const enter = (n) => { if (game.entries >= 1500) { say.textContent = 'That is enough patience for one day. Open the sealed part, or start again.'; return; } goal = game.entries + n; if (reducedMotion() || n < 5) { while (game.entries < goal) game.enter(); draw(); } else loop.start(); };
  const row = h('div', { class: 'btn-row' }, button('Send one entry', () => enter(1)), button('Send 100 entries', () => enter(100), 'primary'), button('Open the sealed part', () => { if (!game.history.length) { say.textContent = 'Send an entry first.'; return; } opened = true; draw(); }), button('Start again', () => { seed += 1; start(); }, 'quiet')); start();
  return { el: layout(h('div', { class: 'stack' }, picture.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '– public score'), h('span', { class: 'k1' }, '– sealed score, after opening'))), row, say, reads.el, slider({ label: 'Questions behind the public score', min: 100, max: 4000, step: 100, value: open, format: (v) => v.toLocaleString('en-US'), oninput: (v) => { open = v; start(); } }).el, h('p', { class: 'fine' }, 'The sealed part always has 2,000 questions.')), destroy: sc.destroy };
}
