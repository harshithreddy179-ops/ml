// A new version meets real visitors, step by step.
import { h, s, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { rng } from '../algorithms/random.js';
import { PLANS, release } from '../algorithms/release.js';
import { scope, slider, segmented, layout, button, readouts, board, linear, num } from './kit.js';

const whole = (v) => Math.round(v).toLocaleString('en-US');
export default function rollout() {
  const sc = scope(); let plan = 'all', bad = 0.05, seed = 1, run, shown = Infinity;
  const picture = board(sc, { label: 'Error rate of both versions while the visitors arrive', height: 280, role: 'img', draw(g, w, hgt) {
    const n = Math.min(shown, run.dots.length), x = linear(0, 12000, 44, w - 8), top = Math.max(0.1, bad * 1.5), y = linear(0, top, hgt - 26, 34), seen = [0, 0], errors = [0, 0], lines = ['', ''];
    g.append(...PLANS[plan].stages.map((share, i, all) => { const from = i * 4000, to = i === all.length - 1 ? 12000 : from + 4000; return s('g', {}, s('rect', { class: 'px-b', 'fill-opacity': 0.08 + 0.2 * share, x: x(from), y: 6, width: x(to) - x(from) - 2, height: 20 }), s('text', { x: x(from) + 6, y: 21, 'font-size': 13 }, `${Math.round(100 * share)}% new`)); }));
    g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, top / 2, top].map((t) => [s('line', { x1: 44, x2: w - 8, y1: y(t), y2: y(t) }), s('text', { x: 38, y: y(t) + 4, 'text-anchor': 'end' }, `${num(100 * t, 0)}%`)]), [0, 6000, 12000].map((t) => s('text', { x: x(t), y: hgt - 7, 'text-anchor': t === 12000 ? 'end' : t ? 'middle' : 'start' }, t === 12000 ? '12,000 visitors' : whole(t)))));
    for (let i = 0; i < n; i += 1) { const [f, e] = run.dots[i]; seen[f] += 1; errors[f] += e; if (i % 25 === 0) [0, 1].forEach((k) => { if (seen[k] >= 40) lines[k] += `${lines[k] ? 'L' : 'M'}${x(i)} ${y(Math.min(top, errors[k] / seen[k]))}`; }); }
    g.append(s('path', { class: 'size-line old-one', d: lines[0] || 'M0 0' }), s('path', { class: 'size-line new-one', d: lines[1] || 'M0 0' }), ...(run.stopped && n >= run.stopped ? [s('line', { class: 'now', x1: x(run.stopped), x2: x(run.stopped), y1: 30, y2: hgt - 26 }), s('text', { x: x(run.stopped) + (run.stopped > 9000 ? -6 : 6), y: 46, 'text-anchor': run.stopped > 9000 ? 'end' : 'start', 'font-weight': 600 }, 'stopped')] : []));
  } });
  const reads = readouts({ hit: ['People who met an error of the new version', 'lead'], when: ['Stopped after'], often: ['Stopped in 100 such releases'] }), say = h('p', { class: 'status', role: 'status' });
  function many() { let stop = 0; for (let k = 0; k < 100; k += 1) stop += release({ stages: PLANS[plan].stages, bad }, rng(900 + k)).stopped > 0; return stop; }
  const change = () => { run = release({ stages: PLANS[plan].stages, bad }, rng(seed)); const stop = many(); picture.redraw(); reads.set({ hit: whole(run.hit), when: run.stopped ? `${whole(run.stopped)} visitors` : 'never', often: `${stop} times` });
    say.textContent = bad <= 0.021 ? 'The new version is as good as the old one. A good alarm stays quiet.' : !run.stopped ? 'The difference is too small for the alarm. Small damage needs many visitors before it can be proved.' : plan === 'canary' ? `Only a few people saw the new version when the alarm went off. It took ${whole(run.stopped)} visitors, because few of them could tell us anything.` : `The alarm was quick, because many people met the new version. That is also the price: ${whole(run.hit)} of them met its errors.`;
    if (plan === 'canary' && bad >= 0.1 && run.stopped && run.hit <= 12 && labMilestone('rollout:few')) toast('The canary sang', 'A bad version, stopped after at most twelve people.'); if (bad > 0.022 && bad <= 0.035 && !run.stopped && labMilestone('rollout:hidden')) toast('Unnoticed', 'It is worse, and nobody could prove it in time.'); };
  const loop = sc.loop(picture.box, () => { shown += 90; picture.redraw(); if (shown >= run.dots.length) { shown = Infinity; return false; } return true; });
  const again = () => { seed += 1; change(); if (!reducedMotion()) { shown = 0; loop.start(); } }; change();
  return { el: layout(h('div', { class: 'stack' }, picture.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '– old version'), h('span', { class: 'k1' }, '– new version'))), segmented({ label: 'Plan', show: true, value: plan, options: Object.entries(PLANS).map(([id, p]) => [id, p.name]), onchange: (v) => { plan = v; shown = Infinity; change(); } }).el, slider({ label: 'Errors of the new version (the old one has 2%)', min: 0.02, max: 0.3, step: 0.005, value: bad, format: (v) => `${num(100 * v, 1)}%`, oninput: (v) => { bad = v; shown = Infinity; change(); } }).el, h('div', { class: 'btn-row' }, button('Release it again', again, 'primary')), say, reads.el), destroy: sc.destroy };
}
