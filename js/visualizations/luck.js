// The same network with other random starts. How many runs do you need before you may say which idea is better?
import { h, s, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { mean, sd } from '../algorithms/statistics.js';
import { upsets } from '../algorithms/duels.js';
import { scope, slider, segmented, layout, button, readouts, board, linear, num } from './kit.js';

const NAME = { relu: 'ReLU', tanh: 'tanh', logistic: 'sigmoid' }, PAIRS = { close: ['relu', 'tanh'], far: ['logistic', 'tanh'] };
export default async function luck() {
  const all = (await fetch('assets/data/luck.json').then((r) => r.json())).seeds, sc = scope(); let pair = 'close', runs = 1, seed = 4, all40 = false, drawn, wrong = 0, tries = 0;
  const picture = board(sc, { label: 'Results of single runs for both methods', height: 230, role: 'img', draw(g, w, hgt) {
    const x = linear(91.5, 95.2, 12, w - 12), rows = PAIRS[pair]; g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [92, 93, 94, 95].map((v) => [s('line', { x1: x(v), x2: x(v), y1: 6, y2: hgt - 24 }), s('text', { x: x(v), y: hgt - 7, 'text-anchor': 'middle' }, `${v}%`)])));
    rows.forEach((id, r) => { const y = 62 + r * 92, mine = drawn[r], stack = {}, m = mean(mine), put = (v) => { const k = v.toFixed(1); stack[k] = (stack[k] || 0) + 1; return y - (stack[k] - 1) * 8; }; g.append(s('text', { x: 12, y: y - 36, 'font-weight': 600 }, NAME[id]));
      if (all40) g.append(...all[id].map((v) => s('circle', { class: 'ghost-dot', cx: x(v), cy: put(v), r: 4 }))); g.append(...mine.map((v, i) => s('circle', { class: r ? 'px-b' : 'px-a', cx: x(v), cy: y + 14 + (i % 3) * 5, r: 5 })), s('line', { class: 'now', x1: x(m), x2: x(m), y1: y - 22, y2: y + 30 })); });
  } });
  const reads = readouts({ verdict: ['Your experiment says', 'lead'], truth: ['All 40 runs say'], upset: ['So few runs mislead you'] }), say = h('p', { class: 'status', role: 'status' });
  function roll() { const r = rng(seed * 31 + runs); drawn = PAIRS[pair].map((id) => Array.from({ length: runs }, () => all[id][Math.floor(r() * 40)])); }
  function draw() {
    const [a, b] = PAIRS[pair], [p, q] = drawn.map(mean), real = mean(all[b]) - mean(all[a]), up = upsets(all[a], all[b], runs, 3000, rng(5)), winner = p > q ? a : b, misled = p >= q; picture.redraw();
    reads.set({ verdict: `${NAME[winner]} wins by ${num(Math.abs(p - q))}`, truth: `${NAME[b]} wins by ${num(real)}`, upset: `in ${Math.round(100 * up)} of 100 cases` });
    say.textContent = misled ? `Bad luck: ${NAME[a]} came out ahead, although it is worse on average. A paper could have been written about this.` : up > 0.1 ? `This time you were right. With ${runs === 1 ? 'one run' : `${runs} runs`} each, you were also lucky.` : `With ${runs} runs each, a mistake is rare. One run varies by about ${num(sd(all[a], 1))}, the mean of ${runs} only by ${num(sd(all[a], 1) / Math.sqrt(runs))}.`;
    if (misled && labMilestone('luck:misled')) toast('Fooled by a seed', 'The worse method won your experiment.'); if (pair === 'close' && runs >= 8 && up < 0.06 && labMilestone('luck:sure')) toast('Enough runs', 'Now chance misleads you in fewer than 6 of 100 cases.');
  }
  roll(); draw();
  return { el: layout(h('div', { class: 'stack' }, picture.box, h('p', { class: 'key' }, h('span', {}, 'Each dot is one training. The line is the mean of your runs.'))), h('div', { class: 'btn-row' }, button('Repeat the experiment', () => { seed += 1; roll(); draw(); }, 'primary')), say, reads.el, slider({ label: 'Runs of each method', min: 1, max: 20, step: 1, value: 1, format: String, oninput: (v) => { runs = v; roll(); draw(); } }).el, segmented({ label: 'Compare', show: true, value: 'close', options: [['close', 'ReLU and tanh'], ['far', 'Sigmoid and tanh']], onchange: (v) => { pair = v; roll(); draw(); } }).el, segmented({ label: 'Behind the scenes', show: true, value: 'no', options: [['no', 'Only my runs'], ['yes', 'All 40 runs']], onchange: (v) => { all40 = v === 'yes'; draw(); } }).el), destroy: sc.destroy };
}
