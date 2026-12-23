// One model, many people. Start a batch together, or refill every free place at once?
import { h, s, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { workload, together, rolling } from '../algorithms/serving.js';
import { scope, slider, layout, button, readouts, board, linear, num } from './kit.js';

export default function batching() {
  const sc = scope(); let slots = 4, spread = 0.8, seed = 5, jobs, a, b, clock = Infinity;
  const ROW = 26, rows = (run, top, g, x) => {
    g.append(...Array.from({ length: slots }, (_, r) => s('rect', { class: 'track', x: x(0), y: top + r * ROW, width: x(run.end) - x(0), height: ROW - 4 })),
      ...run.blocks.filter((k) => k.from < clock).map((k) => { const to = Math.min(k.to, clock), wide = x(to) - x(k.from); return s('g', {}, s('rect', { class: k.id % 2 ? 'px-a' : 'px-b', x: x(k.from), y: top + k.row * ROW, width: Math.max(0, wide - 1.5), height: ROW - 4 }), wide > 17 && s('text', { class: 'on-block', x: x(k.from) + 5, y: top + k.row * ROW + 16, 'font-size': 13 }, String(k.id + 1))); }));
  };
  const picture = board(sc, { label: 'Time from left to right. Each line is one place in the batch, each block the answer to one request.', height: 330, role: 'img', draw(g, w) {
    const x = linear(0, Math.max(a.end, b.end), 4, w - 6), second = 34 + slots * ROW + 40;
    g.append(s('text', { x: 4, y: 20, 'font-weight': 600 }, 'Start together, end together')); rows(a, 32, g, x);
    g.append(s('text', { x: 4, y: second, 'font-weight': 600 }, 'Refill every free place')); rows(b, second + 12, g, x);
    if (clock !== Infinity) g.append(s('line', { class: 'now', x1: x(clock), x2: x(clock), y1: 26, y2: second + 12 + slots * ROW }));
  } });
  const reads = readouts({ gain: ['The same work is done', 'lead'], use: ['Places in use'], wait: ['Mean wait for a place'] }), say = h('p', { class: 'status', role: 'status' });
  function tell() {
    const faster = a.end / b.end; reads.set({ gain: faster < 1.03 ? 'equally fast' : `${num(faster, 1)}× sooner`, use: `${Math.round(100 * a.use)}% → ${Math.round(100 * b.use)}%`, wait: `${Math.round(a.wait)} → ${Math.round(b.wait)} steps` });
    say.textContent = faster < 1.08 ? 'If all answers are about equally long, nobody has to wait for a long one, and both ways are nearly the same.' : `The empty stretches in the upper plan are places that wait for the longest answer. Refilled at once, the same ${jobs.length} requests are finished after ${b.end} steps in place of ${a.end}.`;
    if (faster >= 2 && labMilestone('batching:double')) toast('Half the time', 'The same machine and the same answers, only a better plan.');
    if (spread === 0 && faster < 1.03 && labMilestone('batching:even')) toast('No difference', 'With equal answers there is nothing to gain from refilling.');
  }
  function change() { loop.stop(); clock = Infinity; jobs = workload(14, spread, seed); a = together(jobs, slots); b = rolling(jobs, slots); picture.box.style.height = `${110 + 2 * slots * ROW}px`; picture.redraw(); tell(); }
  const loop = sc.loop(picture.box, () => { clock += Math.max(a.end, b.end) / 420; picture.redraw(); if (clock >= Math.max(a.end, b.end)) { clock = Infinity; picture.redraw(); tell(); return false; } return true; });
  const ui = layout(h('div', { class: 'stack' }, picture.box, h('p', { class: 'key' }, h('span', {}, 'One step makes one token for every place in use'))),
    h('div', { class: 'btn-row' }, button('Watch it run', () => { if (reducedMotion()) return; clock = 0; say.textContent = 'Both plans get the same requests at the same moments.'; loop.start(); }, 'primary'), button('Other requests', () => { seed += 1; change(); })), say, reads.el,
    slider({ label: 'Places in the batch', min: 2, max: 8, step: 1, value: slots, format: String, oninput: (v) => { slots = v; change(); } }).el, slider({ label: 'How different the answers are in length', min: 0, max: 1, step: 0.05, value: spread, format: (v) => (v === 0 ? 'all equal' : v < 0.4 ? 'a little' : v < 0.75 ? 'clearly' : 'very'), oninput: (v) => { spread = v; change(); } }).el, h('p', { class: 'fine' }, 'The number of places is limited by the memory for the conversations.'));
  change();
  return { el: ui, destroy: sc.destroy };
}
