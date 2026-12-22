// A square field of points with a coloured ground behind it. The ground is a function of position.
import { h, s, add } from '../dom.js';
import { board, linear, axes, css, fade } from './kit.js';

/** One small shape per group, so that colour is never the only difference. */
export function glyph(k, x, y, r = 4.2, extra = '') {
  const cls = `mark g${k} ${extra}`;
  if (k < 0) return s('path', { class: `stray ${extra}`, d: `M${x - 3} ${y}h6M${x} ${y - 3}v6` });
  if (k === 0) return s('circle', { class: cls, cx: x, cy: y, r });
  if (k === 1) return s('path', { class: cls, d: `M${x - r} ${y - r}l${2 * r} ${2 * r}m0 ${-2 * r}l${-2 * r} ${2 * r}` });
  if (k === 2) return s('rect', { class: cls, x: x - r, y: y - r, width: 2 * r, height: 2 * r });
  if (k === 3) return s('path', { class: cls, d: `M${x} ${y - r - 1}l${r + 1} ${2 * r}h${-2 * r - 2}Z` });
  if (k === 4) return s('circle', { class: cls, cx: x, cy: y, r });
  return s('path', { class: cls, d: `M${x} ${y - r - 1.5}l${r + 1.5} ${r + 1.5}l${-r - 1.5} ${r + 1.5}l${-r - 1.5} ${-r - 1.5}Z` });
}
const TINTS = [['--cobalt', 1], ['--amber', 1], ['--teal', 1], ['--ink', 0.6], ['--cobalt', 2], ['--amber', 2]];

/** Fills a canvas from `ground(x, y)`, which returns [group, strength from 0 to 1]. */
export function paint(canvas, node, ground, { w, hgt, pad = { l: 0, r: 0, t: 0, b: 0 }, range = [0, 10, 0, 10], cell = 7, strong = 0.34 }) {
  const dpr = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(hgt * dpr);
  const c = canvas.getContext('2d');
  if (!ground) return;
  const iw = w - pad.l - pad.r, ih = hgt - pad.t - pad.b, nx = Math.max(8, Math.round(iw / cell)), ny = Math.max(8, Math.round(ih / cell));
  const small = document.createElement('canvas'); small.width = nx; small.height = ny;
  const q = small.getContext('2d'), image = q.createImageData(nx, ny);
  const colours = TINTS.map(([name, k]) => { const v = parseInt(css(node, name).slice(1), 16); return [v >> 16, (v >> 8) & 255, v & 255, k]; });
  for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const [k, a] = ground(range[0] + ((i + 0.5) / nx) * (range[1] - range[0]), range[3] - ((j + 0.5) / ny) * (range[3] - range[2]));
    const t = colours[k]; image.data.set([t[0], t[1], t[2], 255 * Math.min(1, a * strong * t[3])], (j * nx + i) * 4);
  }
  q.putImageData(image, 0, 0);
  c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
  c.drawImage(small, pad.l * dpr, pad.t * dpr, iw * dpr, ih * dpr);
}
/** Turns the probability of class 1 into a tint: strongest when sure, empty at one half. */
export const twoSided = (model) => (x, y) => { const p = model(x, y); return [p > 0.5 ? 1 : 0, Math.min(1, 0.2 + 1.6 * Math.abs(p - 0.5))]; };

export function plane(sc, { label, height = 420, range = [0, 10, 0, 10], ground = () => null, draw, over = [], names = ['Feature 1', 'Feature 2'], role = 'group', cell }) {
  const pad = { l: 30, r: 8, t: 24, b: 36 }, canvas = h('canvas', { class: 'plane-ground', 'aria-hidden': 'true' }), out = { sx: linear(0, 1, 0, 1), sy: linear(0, 1, 0, 1) };
  const steps = [0, 0.25, 0.5, 0.75, 1], at = (a, b) => steps.map((t) => a + t * (b - a));
  let last = null;
  const view = board(sc, { label, height, over, role, draw(layer, w, hgt) {
    out.sx = linear(range[0], range[1], pad.l, w - pad.r); out.sy = linear(range[2], range[3], hgt - pad.b, pad.t);
    const g = ground(), key = `${w}x${hgt}${document.documentElement.dataset.theme || ''}`;
    if (g !== last?.g || key !== last?.key || !g) { paint(canvas, view?.box || canvas.parentNode, g, { w, hgt, pad, range, cell }); last = { g, key }; }
    add(layer, [axes({ x: out.sx, y: out.sy, w, hgt, pad, xTicks: at(range[0], range[1]), yTicks: at(range[2], range[3]), xLabel: names[0], yLabel: names[1] }), s('g', {}, draw(out.sx, out.sy, w, hgt))]);
  } });
  view.box.prepend(canvas);
  return Object.assign(out, { box: view.box, svg: view.svg, redraw: view.redraw, pad, here: (e) => { const b = view.box.getBoundingClientRect(); return [out.sx.invert(e.clientX - b.left), out.sy.invert(e.clientY - b.top)]; } });
}
export { fade };
