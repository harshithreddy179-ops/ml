// When to stop: three recorded training runs, a rule with patience, and a test that is opened only at the end.
import { h, s, add, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { earlyStop } from '../algorithms/stopping.js';
import { scope, slider, segmented, readouts, board, layout, button, linear, axes, ticks, rush } from './kit.js';

const RUNS = [['clean', 'None'], ['some', '65 of 600'], ['many', '156 of 600']], LAST = 150, pc = (v) => `${(v * 100).toFixed(1)}%`;

export default async function stopping({ run = 'many', patience: begin = 5 } = {}) {
  const runs = await (await fetch('assets/data/stopping.json')).json(), sc = scope(); let kind = run, patience = begin, at = 0, done = false, forever = false, opened = false;
  const now = () => runs[kind], plan = () => (forever ? { stop: LAST - 1, best: LAST - 1, early: false } : earlyStop(now().check, patience));
  const soFar = () => now().check.slice(0, at + 1).reduce((b, v, i, all) => (v < all[b] ? i : b), 0);

  const chart = board(sc, { label: 'Loss after every epoch, on the training pictures and on the pictures held back', height: 300, role: 'img', draw(layer, w, hgt) {
    const r = now(), pad = { l: 46, r: 14, t: 26, b: 42 }, x = linear(1, LAST, pad.l, w - pad.r), y = linear(0, 2, hgt - pad.b, pad.t), kept = forever ? at : soFar(), line = (list, cls) => s('path', { class: cls, d: list.slice(0, at + 1).map((v, i) => `${i ? 'L' : 'M'}${x(i + 1).toFixed(1)} ${y(v).toFixed(1)}`).join('') });
    const edge = x(kept + 1) < pad.l + 36; // no room above the dot: the label goes to its right
    const wait = !forever && at > kept && s('rect', { class: 'wait', x: x(kept + 1), y: pad.t, width: x(at + 1) - x(kept + 1), height: hgt - pad.b - pad.t });
    add(layer, [wait, axes({ x, y, w, hgt, pad, xTicks: [1, 50, 100, 150], yTicks: ticks(0, 2, 4), xLabel: 'Epochs', yLabel: 'Loss' }), line(r.train, 'line-a'), line(r.check, 'line-b'), s('circle', { class: 'kept', cx: x(kept + 1), cy: y(r.check[kept]), r: 7 }), s('text', { class: 'mark-text', x: edge ? x(kept + 1) + 13 : Math.min(x(kept + 1), w - 60), y: y(r.check[kept]) + (edge ? 5 : -14), 'text-anchor': edge ? 'start' : 'middle' }, `epoch ${kept + 1}`)]);
  } });
  const test = board(sc, { label: 'Share of new pictures read correctly after every epoch', height: 170, role: 'img', draw(layer, w, hgt) {
    const pad = { l: 46, r: 14, t: 26, b: 34 }, x = linear(1, LAST, pad.l, w - pad.r), y = linear(0.7, 1, hgt - pad.b, pad.t), kept = plan().best;
    add(layer, [axes({ x, y, w, hgt, pad, xTicks: [1, 50, 100, 150], yTicks: [0.7, 0.8, 0.9, 1], fy: (v) => `${Math.round(v * 100)}%`, yLabel: 'New pictures read correctly' })]);
    if (!opened) { add(layer, s('text', { class: 'axis-name sealed', x: (pad.l + w) / 2, y: hgt / 2 + 4, 'text-anchor': 'middle' }, done ? 'Sealed. Open it when you have decided.' : 'Sealed until the training is over')); return; }
    add(layer, [s('path', { class: 'line-truth', d: now().test.map((v, i) => `${i ? 'L' : 'M'}${x(i + 1).toFixed(1)} ${y(v).toFixed(1)}`).join('') }), s('circle', { class: 'kept', cx: x(kept + 1), cy: y(now().test[kept]), r: 7 })]);
  } });
  const reads = readouts({ test: ['New pictures read correctly', 'lead'], end: ['Trained to the end'], kept: ['Kept epoch'], stop: ['Stopped after'], saved: ['Epochs saved'] }), say = h('p', { class: 'status', role: 'status' });
  function draw() {
    chart.redraw(); test.redraw(); const p = plan(), kept = forever ? at : soFar();
    reads.set({ kept: `${kept + 1}`, stop: done ? `${at + 1}` : '–', saved: done ? `${LAST - 1 - at}` : '–', test: opened ? pc(now().test[p.best]) : '–', end: opened ? pc(now().test[LAST - 1]) : '–' }); open.disabled = !done || opened;
    say.textContent = opened ? verdict(p) : done ? (forever ? 'Trained to the very end, and kept the last weights. Now open the test.' : p.early ? `${patience} ${patience === 1 ? 'epoch' : 'epochs'} without a new best, so the training stopped and went back to epoch ${p.best + 1}.` : 'The patience never ran out.') : at ? `Best so far: epoch ${kept + 1}. ${at - kept ? `${at - kept} of ${patience} epochs of patience used.` : 'A new best.'}` : 'Press Train. The rule watches only the orange line.';
  }
  function verdict(p) {
    const gain = now().test[p.best] - now().test[LAST - 1], points = `${Math.abs(gain * 100).toFixed(1)} points`;
    if (forever) return kind === 'clean' ? 'With clean labels, training on does no harm here. The network has nothing wrong to memorise.' : 'The blue line went to almost zero because the network learned the wrong labels by heart. The new pictures paid for it.';
    if (kind === 'many' && gain > 0.1 && labMilestone('stopping:saved')) toast('Saved from itself', 'Stopping in time read more than ten points more of the new pictures correctly.');
    if (kind !== 'clean' && patience <= 2 && labMilestone('stopping:hasty')) toast('Too hasty?', 'With so little patience, one unlucky epoch is enough to end the training.');
    return Math.abs(gain) < 0.01 ? `Stopping early changed almost nothing here (${points}). What you saved is time.` : `Stopping in time is worth ${points} on new pictures. The blue line would have gone on falling: the network was learning the wrong labels by heart.`;
  }
  const runner = sc.loop(chart.box, () => { const goal = plan().stop; at = Math.min(goal, at + 1); done = at >= goal; draw(); return !done; });
  const reset = () => { runner.stop(); at = 0; done = false; opened = false; };
  function train(all) { reset(); forever = all; draw(); const goal = plan().stop; if (rush(() => { at += 1; return at < goal; }, LAST)) { at = goal; done = true; draw(); } else runner.start(); }
  const open = button('Open the test', () => { opened = true; draw(); });
  draw();
  return {
    el: layout([chart.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— on the training pictures'), h('span', { class: 'k1' }, '— on 150 pictures held back'), h('span', {}, '● weights that are kept'), h('span', {}, 'Shaded: waiting for a new best')), test.box],
      h('div', { class: 'btn-row' }, button('Train', () => train(false), 'primary'), button('Train to the very end', () => train(true)), open), reads.el, say,
      slider({ label: 'Patience: epochs without a new best', min: 1, max: 40, step: 1, value: patience, format: (v) => String(v), oninput: (v) => { patience = v; reset(); forever = false; draw(); } }).el,
      segmented({ label: 'Wrong labels in the training pictures', show: true, options: RUNS, value: kind, onchange: (v) => { kind = v; reset(); forever = false; draw(); } }).el),
    destroy: sc.destroy,
  };
}
