// The linear regression laboratory. Three linked views of one model:
// the line on the data, the same line as a single dot on the loss surface, and the loss over time.
import { h, s, add, announce, debounce, toast } from '../dom.js';
import { term } from '../terms.js';
import { labMilestone } from '../progress.js';
import { REGRESSION_SETS } from '../algorithms/datasets.js';
import * as lr from '../algorithms/linear-regression.js';
import { scope, slider, segmented, checkbox, readouts, button, draggable, ARROWS, linear, ticks, axes, num, rush } from './kit.js';

const MAX_POINTS = 40, MAX_STEPS = 6000;
const START = { w: 0, b: 50 };

export default function regression({ dataset = 'trend', compact = false } = {}) {
  const sc = scope();
  let set = dataset, points, line, scaled = false, rate = 0.008, chosen = 0;
  let path, losses, steps, touchedByMachine, showSquares = false, showBest = false;
  let note = '';

  /* The line is always stored in plain units (score per hour). Gradient descent may instead work
     on a standardised copy of x; these two convert between the views without moving the line. */
  const scale = () => (scaled ? lr.scaler(points) : { mu: 0, sigma: 1 });
  const inputs = () => { const { mu, sigma } = scale(); return points.map(([x, y]) => [(x - mu) / sigma, y]); };
  const toModel = (l) => { const { mu, sigma } = scale(); return { w: l.w * sigma, b: l.b + l.w * mu }; };
  const toLine = (t) => { const { mu, sigma } = scale(); return { w: t.w / sigma, b: t.b - (t.w * mu) / sigma }; };

  /* ---- parts ---- */
  const dataSvg = s('svg', { class: 'plot', role: 'group', 'aria-label': 'Data points and the fitted line. Hours studied across, score up.' });
  const bowlSvg = s('svg', { class: 'plot', role: 'group', 'aria-label': 'Loss for every possible slope and intercept' });
  const lossSvg = s('svg', { class: 'plot', role: 'img', 'aria-label': 'Loss after each training step' });
  const dataBox = h('div', { class: 'plot-box data-box' }, dataSvg);
  const bowlBox = h('div', { class: 'plot-box' }, bowlSvg);
  const lossBox = h('div', { class: 'plot-box' }, lossSvg);
  const equation = h('p', { class: 'equation num' });
  const picked = h('p', { class: 'picked num' });
  const status = h('p', { class: 'status', role: 'status' });
  const limit = h('p', { class: 'limit' });

  const reads = readouts({
    mse: [term('mean-squared-error', 'Mean squared error'), 'lead'], best: ['Best possible'],
    mae: [term('mean-absolute-error', 'Mean absolute error')], r2: [term('r-squared', 'R-squared')],
    dw: ['Loss slope for w'], db: ['Loss slope for b'],
  });
  const wSlider = slider({ label: 'Slope w', min: -5, max: 20, step: 0.05, value: 0, oninput: (v) => byHand({ ...line, w: v }) });
  const bSlider = slider({ label: 'Intercept b', min: -40, max: 110, step: 0.25, value: 0, format: (v) => v.toFixed(1), oninput: (v) => byHand({ ...line, b: v }) });
  const rateSlider = slider({ label: term('learning-rate', 'Learning rate').textContent, min: 0.0003, max: 1.5, log: true, value: rate, format: (v) => (v < 0.01 ? v.toFixed(4) : v.toFixed(3)), oninput: (v) => { rate = v; draw(); } });
  const run = button('Train', () => (loop.running ? stop('Paused.') : begin()), 'primary');
  const one = button('One step', () => { stop(); tick(1); draw(); });
  const exact = button('Solve exactly', () => {
    stop();
    const answer = lr.solve(points);
    if (!answer) { say(tooFew()); return; }
    touchedByMachine = true; line = answer; clearPath(); showBest = true; bestBox.input.checked = true;
    say('No steps needed. For a straight line and squared error, algebra gives the bottom of the bowl directly.');
    draw();
  });
  const sets = segmented({ label: 'Dataset', value: set, options: Object.entries(REGRESSION_SETS).map(([id, d]) => [id, d.name]), onchange: (id) => { set = id; load(); } });
  const squareBox = checkbox('Draw squared errors', false, (v) => { showSquares = v; draw(); });
  const bestBox = checkbox('Show the best line', false, (v) => { showBest = v; draw(); });
  const scaleBox = checkbox('Standardise x while training', false, (v) => {
    stop(); scaled = v; clearPath();
    if (v && rate < 0.05) { rate = 0.1; rateSlider.set(rate); } else if (!v && rate > 0.02) { rate = 0.008; rateSlider.set(rate); }
    say(v ? 'Same data, same line, but the long valley is now a round bowl, so a much larger learning rate is safe.' : 'Back to raw hours. The valley is long and thin again.');
    draw();
  });
  const removeButton = button('Remove point', () => remove(chosen), 'quiet');

  const el = h('div', { class: `regression${compact ? ' compact' : ''}` },
    h('div', { class: 'reg-main' },
      h('div', { class: 'cell data-cell' }, h('div', { class: 'cell-head' }, h('h3', {}, 'The data'), equation), sets.el, dataBox, picked, h('div', { class: 'checks' }, squareBox.el, bestBox.el, scaleBox.el)),
      h('div', { class: 'cell' }, h('div', { class: 'cell-head' }, h('h3', {}, 'The loss surface'), h('p', {}, 'Each spot is one possible line. Darker is worse.')), bowlBox),
      h('div', { class: 'cell' }, h('div', { class: 'cell-head' }, h('h3', {}, 'Loss over time'), h('p', {}, 'Each line on the scale is ten times the one below.')), lossBox)),
    h('div', { class: 'reg-side' },
      reads.el, status,
      h('div', { class: 'btn-row run-row' }, run, one, button('Reset', () => load(), 'quiet')),
      rateSlider.el, limit,
      h('fieldset', {}, h('legend', {}, 'Or fit it by hand'), wSlider.el, bSlider.el),
      h('div', { class: 'btn-row' }, exact, removeButton)));

  /* ---- behaviour ---- */
  const tooFew = () => (points.length === 0 ? 'There are no points left. Press on the chart to add some.' : 'One best line needs points at two different x values. Right now many lines fit equally well.');
  const say = (text) => { note = text; };
  function clearPath() { path = []; losses = []; steps = 0; }

  function load() {
    loop?.stop();
    points = REGRESSION_SETS[set].make();
    line = { ...START };
    chosen = 0; touchedByMachine = false; showBest = false; bestBox.input.checked = false;
    clearPath();
    say({
      trend: 'Each dot is an invented student. Fit the line by hand, or press Train.',
      noisy: 'The same idea with more luck involved. Even the best line leaves a lot of error.',
      outlier: 'One student studied nine hours and scored 12. Drag that point up and watch how hard it was pulling.',
      curve: 'Too much cramming hurts here. No straight line can follow a curve, so the loss stops well above zero.',
    }[set]);
    draw();
  }

  function byHand(next) {
    stop();
    line = next;
    clearPath();
    const best = lr.solve(points);
    if (!touchedByMachine && best && points.length >= 5 && lr.mse(points, line) <= 1.05 * lr.mse(points, best) + 0.01) {
      if (labMilestone('regression:byhand')) toast('Fitted by hand', 'Within 5% of the best possible error.');
      say('That is within 5% of the best line there is.');
    }
    draw();
  }

  function tick(count = 4) {
    if (!points.length) { say(tooFew()); return false; }
    touchedByMachine = true;
    const data = inputs(), best = lr.solve(points);
    let t = toModel(line);
    if (!losses.length) { losses.push(lr.mse(data, t)); path.push(t); }
    for (let i = 0; i < count; i += 1) {
      t = lr.step(data, t, rate);
      steps += 1;
      const loss = lr.mse(data, t);
      losses.push(loss); path.push(t);
      line = toLine(t);
      if (!Number.isFinite(loss) || loss > 1e7) {
        const back = path.findLast((p) => lr.mse(data, p) < 1e5) || path[0];
        line = toLine(back);
        say(`The loss exploded after ${steps} steps. Each step overshot the valley by more than the last. The limit for this data is ${lr.curvature(data).maxRate.toFixed(3)}; you used ${rate.toFixed(3)}.`);
        if (labMilestone('regression:diverged')) toast('Broke it on purpose', 'Now lower the learning rate and try again.');
        return false;
      }
      const g = lr.gradient(data, t);
      const floor = best ? lr.mse(points, best) : 0;
      if (loss - floor < Math.max(0.02, floor * 0.0005) && Math.hypot(g.dw, g.db) < 2) {
        say(`Settled after ${steps} steps. The slope is nearly flat, so there is nowhere lower to go.`);
        if (labMilestone('regression:converged')) toast('Rolled to the bottom', 'Gradient descent found the best line.');
        return false;
      }
      if (steps >= MAX_STEPS) { say(`Still going after ${steps} steps. The learning rate is too small to finish in reasonable time.`); return false; }
    }
    say(`Step ${steps}. Each step moves w and b a little way down the slope.`);
    return true;
  }
  const loop = sc.loop(el, () => { const more = tick(); if (!more) { loop.stop(); run.textContent = 'Train'; } draw(); return more; });
  function begin() {
    if (points.length < 2) { say(tooFew()); draw(); return; }
    run.textContent = 'Pause';
    if (rush(tick)) { run.textContent = 'Train'; draw(); } else loop.start();
  }
  function stop(text) { if (loop.running) { loop.stop(); run.textContent = 'Train'; if (text) { say(text); draw(); } } }

  function remove(i) {
    if (!points[i]) return;
    stop(); points.splice(i, 1); chosen = Math.max(0, Math.min(i, points.length - 1)); clearPath();
    say(points.length < 2 ? tooFew() : 'Point removed. The loss surface changed shape, because the surface is made of the data.');
    draw();
  }
  function movePoint(i, x, y) {
    stop();
    points[i] = [Math.round(Math.max(0, Math.min(10, x)) * 10) / 10, Math.round(Math.max(0, Math.min(100, y)) * 10) / 10];
    clearPath(); draw();
  }

  /* ---- drawing ---- */
  const size = { data: [0, 0], bowl: [0, 0], loss: [0, 0] };
  const PAD = { l: 40, r: 14, t: 26, b: 38 };
  let dx = linear(0, 10, 0, 1), dy = linear(0, 100, 1, 0);
  const layers = { back: s('g'), front: s('g') };
  let dots = [];
  add(dataSvg, [layers.back, layers.front]);

  const speak = debounce((text) => announce(text), 400);
  function dot(i) {
    const node = s('g', { class: 'dot', role: 'button', tabindex: i === chosen ? 0 : -1 }, s('circle', { class: 'hit', r: 22 }), s('circle', { class: 'ring', r: 12 }), s('circle', { class: 'core', r: 6.5 }));
    draggable(sc, node, dataBox, { start: () => { chosen = dots.indexOf(node); draw(); }, move: (x, y) => movePoint(dots.indexOf(node), dx.invert(x), dy.invert(y)) });
    sc.on(node, 'click', (e) => e.stopPropagation());
    sc.on(node, 'focus', () => { if (chosen !== dots.indexOf(node)) { chosen = dots.indexOf(node); draw(); } });
    sc.on(node, 'keydown', (e) => {
      const at = dots.indexOf(node), dir = ARROWS[e.key];
      if (dir) {
        e.preventDefault();
        const k = e.shiftKey ? 5 : 1;
        movePoint(at, points[at][0] + dir[0] * 0.1 * k, points[at][1] + dir[1] * k);
        speak(`Hours ${points[at][0]}, score ${points[at][1]}`);
      } else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); remove(at); dots[chosen]?.focus(); }
      else if (e.key === 'PageDown' || e.key === 'PageUp') { e.preventDefault(); chosen = (at + (e.key === 'PageDown' ? 1 : -1) + points.length) % points.length; draw(); dots[chosen].focus(); }
    });
    return node;
  }
  sc.on(dataSvg, 'click', (e) => {
    const box = dataBox.getBoundingClientRect();
    const x = dx.invert(e.clientX - box.left), y = dy.invert(e.clientY - box.top);
    if (x < 0 || x > 10 || y < 0 || y > 100) return;
    if (points.length >= MAX_POINTS) { say(`That is the limit of ${MAX_POINTS} points.`); draw(); return; }
    stop(); points.push([Math.round(x * 10) / 10, Math.round(y * 10) / 10]); chosen = points.length - 1; clearPath();
    say('Point added. The best line has shifted to account for it.');
    draw();
  });

  function drawData() {
    const [w, hgt] = size.data;
    if (!w) return;
    dataSvg.setAttribute('viewBox', `0 0 ${w} ${hgt}`);
    dx = linear(0, 10, PAD.l, w - PAD.r); dy = linear(0, 100, hgt - PAD.b, PAD.t);
    const best = lr.solve(points);
    const across = (l) => ({ x1: dx(0), y1: dy(l.b), x2: dx(10), y2: dy(l.w * 10 + l.b) });
    const clipId = 'reg-clip';
    layers.back.replaceChildren();
    add(layers.back, [
      s('clipPath', { id: clipId }, s('rect', { x: PAD.l, y: PAD.t, width: w - PAD.l - PAD.r, height: hgt - PAD.t - PAD.b })),
      axes({ x: dx, y: dy, w, hgt, pad: PAD, xTicks: [0, 2, 4, 6, 8, 10], yTicks: [0, 25, 50, 75, 100], xLabel: 'Hours studied', yLabel: 'Score' }),
      s('g', { 'clip-path': `url(#${clipId})` },
        points.map(([x, y], i) => {
          const guess = lr.predict(x, line);
          if (!showSquares) return s('line', { class: `residual${i === chosen ? ' on' : ''}`, x1: dx(x), x2: dx(x), y1: dy(y), y2: dy(guess) });
          const side = Math.abs(dy(y) - dy(guess));
          const left = dx(x) + side > w - PAD.r ? dx(x) - side : dx(x);
          return s('rect', { class: 'square', x: left, y: Math.min(dy(y), dy(guess)), width: side, height: side });
        }),
        showBest && best && s('line', { class: 'best-line', ...across(best) }),
        s('line', { class: 'fit-line', ...across(line) })),
    ]);
    if (dots.length !== points.length) { dots = points.map((_, i) => dot(i)); layers.front.replaceChildren(...dots); }
    dots.forEach((node, i) => {
      const [x, y] = points[i];
      node.setAttribute('transform', `translate(${dx(x)} ${dy(y)})`);
      node.setAttribute('tabindex', i === chosen ? 0 : -1);
      node.classList.toggle('chosen', i === chosen);
      node.setAttribute('aria-label', `Point ${i + 1} of ${points.length}: ${x} hours, score ${y}. Arrow keys move it, Page Down goes to the next, Delete removes it.`);
    });
  }

  let view = null; // the visible window of the loss surface
  let bx, by;
  const marker = s('g', { class: 'theta', role: 'button', tabindex: 0 }, s('circle', { class: 'hit', r: 22 }), s('circle', { class: 'core', r: 7 }));
  const bowlBack = s('g');
  add(bowlSvg, [bowlBack, marker]);
  const setTheta = (t) => byHand(toLine({ w: Math.max(view.w0, Math.min(view.w1, t.w)), b: Math.max(view.b0, Math.min(view.b1, t.b)) }));
  draggable(sc, marker, bowlBox, { move: (x, y) => setTheta({ w: bx.invert(x), b: by.invert(y) }) });
  sc.on(marker, 'click', (e) => e.stopPropagation());
  sc.on(marker, 'keydown', (e) => {
    const dir = ARROWS[e.key];
    if (!dir) return;
    e.preventDefault();
    const t = toModel(line), k = e.shiftKey ? 5 : 1;
    setTheta({ w: t.w + dir[0] * 0.2 * k, b: t.b + dir[1] * 1 * k });
  });
  sc.on(bowlSvg, 'click', (e) => { const box = bowlBox.getBoundingClientRect(); setTheta({ w: bx.invert(e.clientX - box.left), b: by.invert(e.clientY - box.top) }); });

  function drawBowl() {
    const [w, hgt] = size.bowl;
    if (!w) return;
    bowlSvg.setAttribute('viewBox', `0 0 ${w} ${hgt}`);
    const t = toModel(line), first = path[0] || t;
    const best = lr.solve(points), centre = best ? toModel(best) : t;
    const reachW = Math.max(scaled ? 34 : 15, Math.abs(t.w - centre.w) * 1.2, Math.abs(first.w - centre.w) * 1.2);
    const reachB = Math.max(scaled ? 42 : 62, Math.abs(t.b - centre.b) * 1.2, Math.abs(first.b - centre.b) * 1.2);
    if (!loop.running || !view) view = { w0: centre.w - reachW, w1: centre.w + reachW, b0: centre.b - reachB, b1: centre.b + reachB };
    bx = linear(view.w0, view.w1, PAD.l, w - PAD.r); by = linear(view.b0, view.b1, hgt - PAD.b, PAD.t);
    const clipId = 'bowl-clip';
    const parts = [
      s('clipPath', { id: clipId }, s('rect', { x: PAD.l, y: PAD.t, width: w - PAD.l - PAD.r, height: hgt - PAD.t - PAD.b })),
      s('rect', { class: 'bowl-floor', x: PAD.l, y: PAD.t, width: w - PAD.l - PAD.r, height: hgt - PAD.t - PAD.b }),
    ];
    if (best) {
      // The loss is an exact quadratic, so every contour is an ellipse we can draw directly.
      const c = lr.curvature(inputs());
      const ring = (extra) => {
        const r1 = Math.sqrt((2 * extra) / c.high), r2 = Math.sqrt((2 * extra) / Math.max(c.low, 1e-6));
        let d = '';
        for (let i = 0; i <= 72; i += 1) {
          const a = (i / 72) * 2 * Math.PI, u = r1 * Math.cos(a), v = r2 * Math.sin(a);
          const pw = centre.w + u * Math.cos(c.angle) - v * Math.sin(c.angle), pb = centre.b + u * Math.sin(c.angle) + v * Math.cos(c.angle);
          d += `${i ? 'L' : 'M'}${bx(pw).toFixed(1)} ${by(pb).toFixed(1)}`;
        }
        return s('path', { class: 'contour', d: `${d}Z` });
      };
      parts.push(s('g', { 'clip-path': `url(#${clipId})` }, [6400, 3200, 1600, 800, 400, 200, 100, 40, 10].map(ring)));
    }
    parts.push(axes({ x: bx, y: by, w, hgt, pad: PAD, xTicks: ticks(view.w0, view.w1, 4), yTicks: ticks(view.b0, view.b1, 4), xLabel: scaled ? 'Slope w (per standard deviation)' : 'Slope w', yLabel: scaled ? 'Intercept b (at the average x)' : 'Intercept b' }));
    if (best) parts.push(s('path', { class: 'target', d: `M${bx(centre.w) - 6} ${by(centre.b)}h12M${bx(centre.w)} ${by(centre.b) - 6}v12` }));
    if (path.length > 1) {
      const every = Math.ceil(path.length / 400);
      const trail = path.filter((_, i) => i % every === 0 || i === path.length - 1).filter((p) => Math.abs(p.w) < 1e4 && Math.abs(p.b) < 1e5);
      parts.push(s('g', { 'clip-path': `url(#${clipId})` }, s('polyline', { class: 'trail', points: trail.map((p) => `${bx(p.w).toFixed(1)},${by(p.b).toFixed(1)}`).join(' ') })));
    }
    if (points.length) {
      const next = lr.step(inputs(), t, rate);
      const x1 = bx(t.w), y1 = by(t.b);
      let vx = bx(next.w) - x1, vy = by(next.b) - y1;
      const len = Math.hypot(vx, vy);
      if (len > 14) {
        const cut = Math.min(1, 420 / len); vx *= cut; vy *= cut;
        const ux = vx / (len * cut), uy = vy / (len * cut), ex = x1 + vx, ey = y1 + vy;
        parts.push(s('g', { class: 'next', 'clip-path': `url(#${clipId})` }, s('path', { d: `M${x1} ${y1}L${ex} ${ey}M${ex - 9 * ux - 5 * uy} ${ey - 9 * uy + 5 * ux}L${ex} ${ey}L${ex - 9 * ux + 5 * uy} ${ey - 9 * uy - 5 * ux}` })));
      }
    }
    bowlBack.replaceChildren(); add(bowlBack, parts);
    marker.setAttribute('transform', `translate(${bx(Math.max(view.w0, Math.min(view.w1, t.w)))} ${by(Math.max(view.b0, Math.min(view.b1, t.b)))})`);
    marker.setAttribute('aria-label', `Current line: slope ${num(t.w)}, intercept ${num(t.b, 1)}. Arrow keys move it across the loss surface.`);
  }

  let hover = null;
  sc.on(lossSvg, 'pointermove', (e) => { hover = e.clientX - lossBox.getBoundingClientRect().left; drawLoss(); });
  sc.on(lossSvg, 'pointerleave', () => { hover = null; drawLoss(); });
  function drawLoss() {
    const [w, hgt] = size.loss;
    if (!w) return;
    lossSvg.setAttribute('viewBox', `0 0 ${w} ${hgt}`);
    lossSvg.replaceChildren();
    const best = lr.solve(points), floor = best ? lr.mse(points, best) : 0;
    const now = points.length ? lr.mse(points, line) : 0;
    const seen = losses.length ? losses : [now];
    const lo = Math.floor(Math.log10(Math.max(0.1, Math.min(floor || 1, ...seen.slice(-1)) * 0.8)));
    const hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max(10, seen.reduce((m, v) => Math.max(m, v), 0)))));
    const n = Math.max(20, seen.length - 1);
    const x = linear(0, n, PAD.l + 6, w - PAD.r), y = linear(lo, hi, hgt - PAD.b, PAD.t);
    const decades = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((_, i, all) => all.length < 7 || i % 2 === 0);
    const fy = (v) => (v > 4 ? `1e${v}` : v < 0 ? String(10 ** v) : (10 ** v).toLocaleString('en-US'));
    add(lossSvg, axes({ x, y, w, hgt, pad: PAD, xTicks: ticks(0, n, 4).filter(Number.isInteger), yTicks: decades, xLabel: 'Training steps', yLabel: 'Loss', fy }));
    if (best && floor > 0) add(lossSvg, s('line', { class: 'best-line', x1: PAD.l, x2: w - PAD.r, y1: y(Math.log10(floor)), y2: y(Math.log10(floor)) }));
    if (losses.length < 2) { add(lossSvg, s('text', { class: 'empty', x: (w + PAD.l) / 2, y: PAD.t + 22, 'text-anchor': 'middle' }, 'Press Train to draw this curve')); return; }
    const every = Math.ceil(seen.length / 300);
    const at = seen.map((v, i) => [i, v]).filter(([i], j) => j % every === 0 || i === seen.length - 1);
    add(lossSvg, s('polyline', { class: 'curve', points: at.map(([i, v]) => `${x(i).toFixed(1)},${y(Math.log10(Math.max(v, 10 ** lo))).toFixed(1)}`).join(' ') }));
    const i = hover === null ? seen.length - 1 : Math.max(0, Math.min(seen.length - 1, Math.round(x.invert(hover))));
    const cx = x(i), cy = y(Math.log10(Math.max(seen[i], 10 ** lo)));
    add(lossSvg, [s('circle', { class: 'curve-dot', cx, cy, r: 5 }), s('text', { class: 'curve-label', x: Math.min(cx + 10, w - 8), y: Math.max(PAD.t + 14, cy - 12), 'text-anchor': cx > w * 0.6 ? 'end' : 'start' }, `step ${i}: ${num(seen[i], 1)}`)]);
  }

  function draw() {
    const has = points.length > 0;
    const best = lr.solve(points);
    const t = toModel(line), g = has ? lr.gradient(inputs(), t) : { dw: NaN, db: NaN };
    reads.set({
      mse: has ? num(lr.mse(points, line), 1) : '–', best: best ? num(lr.mse(points, best), 1) : '–', mae: has ? num(lr.mae(points, line), 1) : '–',
      r2: has ? num(lr.r2(points, line), 2) : '–', dw: num(g.dw, 1), db: num(g.db, 1),
    });
    wSlider.set(line.w); bSlider.set(line.b);
    equation.textContent = `score = ${num(line.w)} × hours ${line.b < 0 ? '−' : '+'} ${num(Math.abs(line.b), 1)}`;
    const p = points[chosen];
    picked.textContent = p ? `Selected: ${p[0]} hours → predicted ${num(lr.predict(p[0], line), 1)}, actual ${p[1]}, off by ${num(p[1] - lr.predict(p[0], line), 1)}` : 'No points. Press on the chart to add one.';
    removeButton.disabled = !p;
    if (has) {
      const max = lr.curvature(inputs()).maxRate;
      limit.replaceChildren();
      add(limit, ['Above ', h('b', { class: 'num' }, num(max, 3)), ' steps overshoot and grow for this data.', rate > max && h('span', { class: 'warn' }, ' You are above it.')]);
    }
    if (status.textContent !== note && !(loop.running && steps % 40)) status.textContent = note;
    drawData(); drawBowl(); drawLoss();
  }

  load();
  sc.sized(dataBox, (w, hgt) => { size.data = [w, hgt]; drawData(); });
  sc.sized(bowlBox, (w, hgt) => { size.bowl = [w, hgt]; drawBowl(); });
  sc.sized(lossBox, (w, hgt) => { size.loss = [w, hgt]; drawLoss(); });
  return { el, destroy: sc.destroy };
}
