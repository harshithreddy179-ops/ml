// Rule against data: the learner sets a cut-off by hand, then sees the search a machine performs.
import { h, s, add, reducedMotion } from '../dom.js';
import { term } from '../terms.js';
import { mangoes } from '../algorithms/datasets.js';
import { mistakes, search } from '../algorithms/threshold.js';
import { scope, readouts, button, draggable, ARROWS, linear } from './kit.js';

export default function threshold() {
  const sc = scope();
  let seed = 4, examples, cut, sweep, fresh, w = 0, wait = 0;
  const PAD = { l: 34, r: 14 }, TOP = 168, FLOOR = 292, H = 330;
  const back = s('g');
  const handle = s('g', { class: 'cut', role: 'slider', tabindex: 0, 'aria-label': 'Cut-off softness', 'aria-valuemin': 0, 'aria-valuemax': 10 });
  const svg = s('svg', { class: 'plot', role: 'group', 'aria-label': 'Mangoes in order of softness, with a movable cut-off' }, back, handle);
  const box = h('div', { class: 'plot-box', style: { height: `${H}px` } }, svg);
  const status = h('p', { class: 'status', role: 'status' });
  const reads = readouts({ rule: ['Your rule', 'lead'], wrong: ['Mistakes on these 16'], test: ['Mistakes on 16 new ones'] });
  const el = h('div', { class: 'descent' }, h('div', { class: 'cell' }, box, h('p', { class: 'key' }, h('span', { class: 'k-ripe' }, 'cross: ripe'), h('span', { class: 'k-raw' }, 'circle: not ripe'), h('span', {}, 'ringed: the rule gets it wrong'))),
    h('div', { class: 'side' }, reads.el, status,
      h('div', { class: 'btn-row' }, button('Let the machine search', start, 'primary'), button('Test on new mangoes', test)),
      h('div', { class: 'btn-row' }, button('Different mangoes', () => { seed += 1; reset(); }, 'quiet'))));

  let sx = linear(0, 10, 0, 1);
  function reset() { loop.stop(); examples = mangoes(seed, 16); cut = 2.5; sweep = null; fresh = null; status.textContent = 'You are the programmer. Drag the cut-off until the rule makes as few mistakes as you can manage.'; draw(); }
  function place(v) { loop.stop(); if (sweep && !sweep.done) sweep = null; cut = Math.round(Math.max(0, Math.min(10, v)) * 10) / 10; fresh = null; draw(); }
  function start() {
    loop.stop(); fresh = null;
    const result = search(examples);
    sweep = { ...result, shown: 0, done: false };
    status.textContent = 'It tries one cut-off after another and counts the mistakes each one makes.';
    if (reducedMotion()) { sweep.shown = result.tried.length; finish(); } else loop.start();
  }
  function finish() {
    sweep.done = true; cut = sweep.best.cut;
    status.textContent = `Lowest point: ${sweep.best.wrong} mistakes, with a cut-off near ${cut.toFixed(1)}. Nobody typed that number in. It came from the examples. That search is learning.`;
    draw();
  }
  const loop = sc.loop(el, () => {
    wait += 1; if (wait % 9) return true;
    sweep.shown += 1; cut = sweep.tried[Math.min(sweep.shown, sweep.tried.length) - 1].cut;
    if (sweep.shown >= sweep.tried.length) { finish(); return false; }
    draw(); return true;
  });
  function test() {
    if (loop.running) return;
    fresh = mistakes(mangoes(seed + 1000, 16), cut);
    status.textContent = `On 16 mangoes the rule has never met: ${fresh} mistakes. This is the number that matters, because you already know the answers for the first 16.`;
    draw();
  }
  draggable(sc, handle, box, { move: (px) => place(sx.invert(px)) });
  sc.on(handle, 'keydown', (e) => { const d = ARROWS[e.key]; if (d) { e.preventDefault(); place(cut + (d[0] || d[1]) * (e.shiftKey ? 1 : 0.1)); } });

  function draw() {
    const wrong = mistakes(examples, cut);
    reads.set({ rule: `ripe if ≥ ${cut.toFixed(1)}`, wrong: String(wrong), test: fresh === null ? 'not tested' : String(fresh) });
    handle.setAttribute('aria-valuenow', cut); handle.setAttribute('aria-valuetext', `${cut}, ${wrong} mistakes`);
    if (!w) return;
    svg.setAttribute('viewBox', `0 0 ${w} ${H}`);
    sx = linear(0, 10, PAD.l, w - PAD.r);
    const most = Math.max(...search(examples).tried.map((t) => t.wrong), 1);
    const y = linear(0, most, FLOOR, TOP + 34);
    const rows = [];
    const marks = [...examples].sort((p, q) => p.x - q.x).map((e) => {
      const x = sx(e.x);
      let row = 0; while (rows[row] !== undefined && x - rows[row] < 27) row += 1;
      rows[row] = x;
      const cy = 116 - row * 29, bad = (e.x >= cut ? 1 : 0) !== e.label;
      return s('g', { transform: `translate(${x} ${cy})` }, bad && s('circle', { class: 'ringed', r: 12.5 }), e.label ? s('path', { class: 'x-mark', d: 'M-6 -6 6 6M6 -6 -6 6' }) : s('circle', { class: 'o-mark', r: 6.5 }));
    });
    const pts = sweep ? sweep.tried.slice(0, sweep.shown) : [];
    back.replaceChildren();
    add(back, [
      s('rect', { class: 'side-raw', x: PAD.l, y: 8, width: sx(cut) - PAD.l, height: 128 }), s('rect', { class: 'side-ripe', x: sx(cut), y: 8, width: w - PAD.r - sx(cut), height: 128 }),
      s('g', { class: 'axes', 'aria-hidden': 'true' }, [0, 2, 4, 6, 8, 10].map((t) => s('text', { x: sx(t), y: 154, 'text-anchor': 'middle' }, t)),
        [0, Math.ceil(most / 2), most].map((t) => [s('line', { x1: PAD.l, x2: w - PAD.r, y1: y(t), y2: y(t) }), s('text', { x: PAD.l - 8, y: y(t) + 4, 'text-anchor': 'end' }, t)]),
        s('text', { class: 'axis-name', x: PAD.l, y: TOP + 20 }, 'Mistakes at each cut-off'), s('text', { class: 'axis-name', x: w - PAD.r, y: H - 8, 'text-anchor': 'end' }, 'Softness, 0 to 10')),
      marks,
      pts.length ? s('polyline', { class: 'curve', points: pts.map((p) => `${sx(p.cut)},${y(p.wrong)}`).join(' ') }) : s('text', { class: 'empty', x: (w + PAD.l) / 2, y: (TOP + FLOOR) / 2 + 24, 'text-anchor': 'middle' }, 'The search will be drawn here'),
      pts.map((p) => s('circle', { class: 'curve-dot', cx: sx(p.cut), cy: y(p.wrong), r: 3.5 })),
    ]);
    handle.replaceChildren();
    add(handle, [s('rect', { class: 'hit', x: sx(cut) - 22, y: 4, width: 44, height: FLOOR }), s('line', { x1: sx(cut), x2: sx(cut), y1: 8, y2: sweep ? FLOOR : 136 }), s('rect', { class: 'grip', x: sx(cut) - 8, y: 2, width: 16, height: 26, rx: 3 })]);
  }
  reset();
  sc.sized(box, (a) => { w = a; draw(); });
  return { el, destroy: sc.destroy };
}
