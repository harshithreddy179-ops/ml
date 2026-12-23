// Small drawings for the laboratories about language models and generative AI.
import { s } from '../dom.js';
import { clumps, build, find } from '../algorithms/neighbours.js';

const word = (x, y, t, more = {}) => s('text', { class: 'mono-text', x, y, ...more }, t);
/** A row of pieces, one box for each: [[text, width, class], ...] */
const cuts = (x, y, list) => { let at = x; return list.map(([t, w, cls]) => { const from = at; at += w + 3; return [s('rect', { class: cls, 'fill-opacity': 0.32, x: from, y, width: w, height: 30 }), word(from + w / 2, y + 20, t, { 'text-anchor': 'middle' })]; }); };

/** Each entry returns the contents of a 320 by 190 picture. */
export const LANGUAGE = {
  pieces: () => [cuts(28, 18, [...'fisherman'].map((c, i) => [c, 26, i % 2 ? 'px-a' : 'px-b'])), cuts(28, 80, [['fi', 40, 'px-b'], ['sh', 40, 'px-a'], ['er', 40, 'px-b'], ['man', 58, 'px-a']]), cuts(28, 142, [['fisherman', 130, 'px-b']]), word(212, 162, '1 piece')],
  guess: () => [word(22, 40, 'Better late than'), s('rect', { class: 'px-b', 'fill-opacity': 0.3, x: 196, y: 22, width: 92, height: 27 }), word(242, 41, '?', { 'text-anchor': 'middle' }), [['82', 4], ['124', 15], ['355', 98], ['774', 99]].map(([t2, v], i) => [word(58, 84 + i * 29, t2, { 'text-anchor': 'end' }), s('rect', { class: 'px-none', x: 70, y: 71 + i * 29, width: 218, height: 16 }), s('rect', { class: 'px-a', x: 70, y: 71 + i * 29, width: 2.18 * v, height: 16 })])],
  rounding: () => [[-3, -2, -1, 0, 1, 2, 3].map((k) => s('line', { class: 'px-frame', x1: 160 + k * 42, x2: 160 + k * 42, y1: 18, y2: 150 })), Array.from({ length: 44 }, (_, i) => { const v = Math.sin(i * 12.9) * Math.cos(i * 4.1) * 118; return [s('circle', { class: 'px-a', cx: 160 + v, cy: 34 + (i % 8) * 9, r: 3.2 }), s('circle', { class: 'px-b', 'fill-opacity': 0.5, cx: 160 + Math.round(v / 42) * 42, cy: 164 - ((i * 7) % 4) * 6, r: 4 })]; })],
  nearest() { const p = clumps(130), index = build(p, { most: 4 }), q = [0.86, 0.2], out = find(index, q, 2), at = (i) => `${(10 + 300 * p[i][0]).toFixed(1)} ${(180 - 170 * p[i][1]).toFixed(1)}`; return [s('path', { class: 'px-frame', 'stroke-width': 0.8, d: index.graph[0].map((l, i) => l.map((k) => (k > i ? `M${at(i)}L${at(k)}` : '')).join('')).join('') }), p.map((_, i) => s('circle', { class: 'p-dot', cx: at(i).split(' ')[0], cy: at(i).split(' ')[1], r: 2.3 })), s('path', { class: 'line-b', d: `M${out.walk.map(([i]) => at(i)).join('L')}` }), s('circle', { class: 'px-b', cx: at(out.found[0]).split(' ')[0], cy: at(out.found[0]).split(' ')[1], r: 6 })]; },
  fits: () => [[60, 0.95, 0], [110, 0.62, 0.3], [170, 0.4, 0.2], [270, 0.24, 0.12]].map(([w, a, c], i) => [s('rect', { class: 'px-none', x: 24, y: 22 + i * 40, width: w, height: 24 }), s('rect', { class: 'px-a', x: 24, y: 22 + i * 40, width: i ? w * a : 88, height: 24 }), s('rect', { class: 'px-b', x: 24 + (i ? w * a : 88), y: 22 + i * 40, width: i ? w * c : 34, height: 24 }), s('path', { class: 'ink-line', d: `M${24 + w} ${16 + i * 40}v36` })]),
};
