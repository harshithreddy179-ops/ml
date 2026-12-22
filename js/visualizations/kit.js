// Shared parts for the laboratories: lifecycles, controls, dragging, axes.
import { h, s, reducedMotion } from '../dom.js';

/** Collects listeners, observers and animation loops so a view can drop them all at once. */
export function scope() {
  const undo = [];
  const self = {
    add: (fn) => { undo.push(fn); },
    on(target, type, fn, options) { target.addEventListener(type, fn, options); undo.push(() => target.removeEventListener(type, fn, options)); },
    /** Calls draw(width, height) now, on every resize and on theme change. */
    sized(node, draw) {
      let w = 0, hgt = 0;
      const run = () => { if (w && hgt) draw(w, hgt); };
      const watch = new ResizeObserver(([entry]) => {
        const box = entry.contentRect;
        if (Math.abs(box.width - w) < 0.5 && Math.abs(box.height - hgt) < 0.5) return;
        w = box.width; hgt = box.height; run();
      });
      watch.observe(node);
      undo.push(() => watch.disconnect());
      self.on(document, 'themechange', run);
      return run;
    },
    /** An animation loop that rests when stopped, off screen, or in a hidden tab. */
    loop(node, tick) {
      let on = false, visible = true, id = 0;
      const frame = () => { id = 0; if (!on || !visible) return; if (tick() === false) { on = false; return; } id = requestAnimationFrame(frame); };
      const wake = () => { if (on && visible && !id) id = requestAnimationFrame(frame); };
      const watch = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; wake(); });
      watch.observe(node);
      undo.push(() => { on = false; watch.disconnect(); cancelAnimationFrame(id); });
      return { start() { on = true; wake(); }, stop() { on = false; }, get running() { return on; } };
    },
    destroy() { undo.splice(0).forEach((fn) => fn()); },
  };
  return self;
}

/** Runs a whole training loop at once for people who asked for less motion. */
export const rush = (tick, limit = 6000) => { if (!reducedMotion()) return false; for (let i = 0; i < limit && tick() !== false; i += 1); return true; };

let uid = 0;
export const nextId = (prefix = 'v') => `${prefix}-${++uid}`;

export function slider({ label, min, max, step = 'any', value, format = (v) => v.toFixed(2), log = false, oninput }) {
  const id = nextId('s');
  const to = log ? Math.log10 : (v) => v;
  const from = log ? (v) => 10 ** v : (v) => v;
  const out = h('output', { for: id });
  const input = h('input', { id, type: 'range', min: to(min), max: to(max), step: log ? 0.01 : step });
  const show = (v) => { out.textContent = format(v); input.setAttribute('aria-valuetext', format(v)); };
  input.addEventListener('input', () => { const v = from(Number(input.value)); show(v); oninput(v); });
  const set = (v) => { input.value = to(Math.min(max, Math.max(min, v))); show(v); };
  set(value);
  return { el: h('div', { class: 'slider' }, h('label', { for: id }, label), out, input), set, input };
}

/** `show` prints the label above the buttons, for choices whose names do not explain themselves. */
export function segmented({ label, options, value, onchange, show = false }) {
  const buttons = options.map(([id, text]) => h('button', { type: 'button', 'data-value': id, onclick: () => { set(id); onchange(id); } }, text));
  const set = (id) => buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.value === id)));
  set(value);
  const group = h('div', { class: 'seg', role: 'group', 'aria-label': label }, buttons);
  return { el: show ? h('div', { class: 'pick' }, h('p', { class: 'lab-name', 'aria-hidden': 'true' }, label), group) : group, set };
}

export function checkbox(label, checked, onchange) {
  const input = h('input', { type: 'checkbox', checked, onchange: () => onchange(input.checked) });
  return { el: h('label', { class: 'check' }, input, h('span', {}, label)), input };
}

export const button = (label, onclick, kind = '') => h('button', { type: 'button', class: `btn ${kind}`, onclick }, label);

/** A row of live numbers. `items` maps a key to [label node or text, optional class]. */
export function readouts(items) {
  const cells = {};
  const el = h('dl', { class: 'reads' }, Object.entries(items).map(([key, [label, cls]]) =>
    h('div', { class: cls }, h('dt', {}, label), (cells[key] = h('dd', { class: 'num' }, '–')))));
  return { el, set(values) { for (const [key, v] of Object.entries(values)) if (cells[key].textContent !== v) cells[key].textContent = v; } };
}

/** Pointer dragging with capture. `move` receives pixel positions relative to `frame`. */
export function draggable(sc, node, frame, { start, move, end }) {
  sc.on(node, 'pointerdown', (event) => {
    if (event.button) return;
    event.preventDefault();
    event.stopPropagation();
    node.focus({ preventScroll: true });
    node.setPointerCapture(event.pointerId);
    start?.(event);
    const at = (e) => { const box = frame.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
    const onmove = (e) => move(...at(e), e);
    const onend = () => {
      node.removeEventListener('pointermove', onmove);
      node.removeEventListener('pointerup', onend);
      node.removeEventListener('pointercancel', onend);
      end?.();
    };
    node.addEventListener('pointermove', onmove);
    node.addEventListener('pointerup', onend);
    node.addEventListener('pointercancel', onend);
  });
}

export const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };

export const linear = (d0, d1, r0, r1) => {
  const fn = (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  fn.invert = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0);
  return fn;
};
export function ticks(lo, hi, count = 5) {
  const raw = (hi - lo) / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  const size = [1, 2, 5, 10].map((k) => k * base).find((v) => v >= raw) || raw;
  const out = [];
  for (let v = Math.ceil(lo / size) * size; v <= hi + size * 1e-6; v += size) out.push(Math.abs(v) < size * 1e-6 ? 0 : v);
  return out;
}
export const nice = (v) => (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en-US') : String(Number(v.toPrecision(6))));
export function num(v, places = 2) {
  if (!Number.isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a >= 1e6) return v.toExponential(1).replace('-', '−').replace('e+', 'e');
  const text = a >= 1000 ? Math.round(a).toLocaleString('en-US') : a.toFixed(places);
  return (v < 0 && Number(text.replace(/,/g, '')) !== 0 ? '−' : '') + text;
}

/** Axes and grid for an SVG chart. */
export function axes({ x, y, w, hgt, pad, xTicks, yTicks, xLabel, yLabel, fx = nice, fy = nice }) {
  return s('g', { class: 'axes', 'aria-hidden': 'true' },
    xTicks.map((t) => [s('line', { x1: x(t), x2: x(t), y1: pad.t, y2: hgt - pad.b }), s('text', { x: x(t), y: hgt - pad.b + 17, 'text-anchor': 'middle' }, fx(t))]),
    yTicks.map((t) => [s('line', { x1: pad.l, x2: w - pad.r, y1: y(t), y2: y(t) }), s('text', { x: pad.l - 8, y: y(t) + 4, 'text-anchor': 'end' }, fy(t))]),
    xLabel && s('text', { class: 'axis-name', x: w - pad.r, y: hgt - 5, 'text-anchor': 'end' }, xLabel),
    yLabel && s('text', { class: 'axis-name', x: pad.l, y: pad.t - 9 }, yLabel));
}

/** Finds a free spot for the name of each point { x, y, text, size, gap }: right, left, above or below. Returns text attributes. */
export function beside(points, w, hgt) {
  const taken = points.map((p) => [p.x - p.gap, p.y - p.gap, p.x + p.gap, p.y + p.gap]);
  const shared = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return points.map((p, i) => {
    const wide = p.text.length * p.size * 0.56, far = p.gap + 4, mid = p.y + p.size * 0.35;
    const spots = [[p.x + far, mid, 'start', p.x + far], [p.x - far, mid, 'end', p.x - far - wide], [p.x, p.y - far, 'middle', p.x - wide / 2], [p.x, p.y + far + p.size * 0.75, 'middle', p.x - wide / 2]]
      .map(([x, y, anchor, left]) => { const box = [left, y - p.size * 0.8, left + wide, y + p.size * 0.2]; return { x, y, 'text-anchor': anchor, box, cost: taken.reduce((t, b, k) => t + (k === i ? 0 : shared(box, b)), 0) + 40 * (Math.max(0, -box[0]) + Math.max(0, box[2] - w) + Math.max(0, -box[1]) + Math.max(0, box[3] - hgt)) }; });
    const { box, cost, ...at } = spots.reduce((a, b) => (b.cost < a.cost - 1 ? b : a)); taken.push(box); return at;
  });
}

export const css = (node, name) => getComputedStyle(node).getPropertyValue(name).trim();
/** A hex colour token with transparency, for canvas work. */
export function fade(hex, alpha) {
  const v = parseInt(hex.slice(1), 16);
  return `rgba(${v >> 16}, ${(v >> 8) & 255}, ${v & 255}, ${alpha})`;
}

/** An SVG that redraws itself: `draw(layer, w, hgt)` fills an emptied group. Extra nodes stay on top. */
export function board(sc, { label, height, draw, over = [], role = 'group' }) {
  const layer = s('g'), svg = s('svg', { class: 'plot', role, 'aria-label': label }, layer, over);
  const box = h('div', { class: 'plot-box', style: { height: `${height}px` } }, svg);
  let w = 0, hgt = 0;
  const redraw = () => { if (!w) return; svg.setAttribute('viewBox', `0 0 ${w} ${hgt}`); layer.replaceChildren(); draw(layer, w, hgt); };
  sc.sized(box, (a, b) => { w = a; hgt = b; redraw(); });
  return { box, svg, redraw, get size() { return [w, hgt]; } };
}
/** A round handle that can be dragged or moved with the arrow keys. */
export function handle(sc, { label, cls = '', move, nudge }) {
  const node = s('g', { class: `theta ${cls}`, role: 'button', tabindex: 0, 'aria-label': label }, s('circle', { class: 'hit', r: 22 }), s('circle', { class: 'core', r: 8 }));
  const wire = (box) => { draggable(sc, node, box, { move }); sc.on(node, 'keydown', (e) => { const d = ARROWS[e.key]; if (d) { e.preventDefault(); nudge(d[0] * (e.shiftKey ? 5 : 1), d[1] * (e.shiftKey ? 5 : 1)); } }); };
  return { node, wire, put(x, y, text) { node.setAttribute('transform', `translate(${x} ${y})`); if (text) node.setAttribute('aria-label', text); } };
}
/** An arrow from one pixel position to another. */
export const arrow = (x1, y1, x2, y2, cls) => {
  const len = Math.hypot(x2 - x1, y2 - y1);
  if (len < 2) return null;
  const ux = (x2 - x1) / len, uy = (y2 - y1) / len, k = Math.min(11, len * 0.5);
  return s('path', { class: `arrow ${cls}`, d: `M${x1} ${y1}L${x2} ${y2}M${x2 - k * ux - k * 0.55 * uy} ${y2 - k * uy + k * 0.55 * ux}L${x2} ${y2}L${x2 - k * ux + k * 0.55 * uy} ${y2 - k * uy - k * 0.55 * ux}` });
};
/** The usual arrangement: picture on the left, controls on the right. */
export const layout = (picture, ...side) => h('div', { class: 'descent' }, h('div', { class: 'cell' }, picture), h('div', { class: 'side' }, side));
