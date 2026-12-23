// Small pictures made of numbers, drawn into a canvas with the colours of the page.
import { h } from '../dom.js';
import { css } from './kit.js';

const rgb = (hex) => { const v = parseInt(hex.slice(1), 16); return [v >> 16, (v >> 8) & 255, v & 255]; };
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

/** style 'photo': 0 black to 1 white. 'ink': 0 paper to 1 ink. 'signed': amber above zero, cobalt below, paper at zero. `top` fixes the scale. */
export function paintPixels(canvas, map, w, h2, { style = 'photo', top = 0 } = {}) {
  if (canvas.width !== w || canvas.height !== h2) { canvas.width = w; canvas.height = h2; }
  const c = canvas.getContext('2d'), image = c.createImageData(w, h2), paper = rgb(css(canvas, '--sheet') || '#ffffff'), ink = rgb(css(canvas, '--ink') || '#0c1130'), amber = rgb(css(canvas, '--amber') || '#d95f02'), cobalt = rgb(css(canvas, '--cobalt') || '#1f44ff');
  let most = top; if (!most) for (const v of map) most = Math.max(most, Math.abs(v)); most ||= 1;
  for (let i = 0; i < w * h2; i += 1) {
    const v = map[i] / most, t = Math.min(1, Math.abs(v)), p = style === 'photo' ? [255 * Math.max(0, Math.min(1, map[i])), 0, 0].map((x, k, all) => all[0]) : style === 'ink' ? mix(paper, ink, Math.max(0, Math.min(1, v))) : mix(paper, v > 0 ? amber : cobalt, t ** 0.75);
    image.data.set([p[0], p[1], p[2], 255], i * 4);
  }
  c.putImageData(image, 0, 0);
}
export const pixels = (label, cls = '') => h('canvas', { class: `pixels ${cls}`, width: 1, height: 1, ...(label ? { role: 'img', 'aria-label': label } : { 'aria-hidden': 'true' }) });
export const fromBase64 = (text) => Float32Array.from(atob(text), (c) => c.charCodeAt(0) / 255);
/** Pixel text such as '00af', one hex digit per pixel, to numbers from 0 to 1. */
export const fromHex = (text) => Float32Array.from(text, (c) => parseInt(c, 16) / 15);
