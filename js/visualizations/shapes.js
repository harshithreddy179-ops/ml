// Two shapes meet: which axis is stretched, and when does it fail?
import { h, swap } from '../dom.js';
import { broadcast, showShape } from '../algorithms/arrays.js';
import { segmented } from './kit.js';

const A = { '3,4': [3, 4], '3,1': [3, 1], '1,4': [1, 4] }, B = { 4: [4], '3,1': [3, 1], 3: [3], '1': [1], '3,4': [3, 4] };
const valueA = (r, c) => (r + 1) * 10 + c, valueB = (r, c, shape) => (shape.length === 1 ? c + 1 : (r + 1) * (shape[1] > 1 ? c + 1 : 100));
export default function shapes() {
  let a = '3,4', b = '4';
  const stage = h('div', { class: 'shape-stage' }), say = h('p', { class: 'status', role: 'status' });
  const two = (shape) => (shape.length === 1 ? [1, shape[0]] : shape);
  /** Draws the array at `full` size; cells that only exist by copying are hollow. */
  const grid = (shape, full, value) => { const [r0, c0] = two(shape); const [R, C] = two(full); return h('table', { class: 'cells small' }, h('tbody', {}, Array.from({ length: R }, (_, r) => h('tr', {}, Array.from({ length: C }, (__, c) => h('td', { class: `num ${r < r0 && c < c0 ? 'on' : 'ghost'}` }, value(Math.min(r, r0 - 1), Math.min(c, c0 - 1), shape))))))); };
  function draw() {
    const x = A[a], y = B[b], out = broadcast(x, y);
    const full = out.ok ? out.shape : null;
    swap(stage, h('figure', {}, h('figcaption', {}, `a ${showShape(x)}`), grid(x, full || x, valueA)), h('span', { class: 'op' }, '+'), h('figure', {}, h('figcaption', {}, `b ${showShape(y)}`), grid(y, full || y, valueB)), h('span', { class: 'op' }, '='),
      h('figure', {}, h('figcaption', {}, out.ok ? showShape(full) : 'error'), out.ok ? grid(full, full, (r, c) => valueA(Math.min(r, x[0] - 1), Math.min(c, x[1] - 1)) + valueB(Math.min(r, two(y)[0] - 1), Math.min(c, two(y)[1] - 1), y)) : h('p', { class: 'warn' }, 'ValueError')));
    const need = (s) => (full && two(s).some((v, i) => v !== two(full)[i]));
    say.textContent = !out.ok ? `Compare from the right. In position ${out.axis} the lengths are ${out.x} and ${out.y}. They differ and neither is 1, so NumPy stops.`
      : need(x) && need(y) ? 'Both are stretched. Hollow cells are copies that NumPy never really stores.' : need(x) || need(y) ? `Compare from the right: equal lengths match, and a length of 1 is stretched. Here ${need(x) ? 'a' : 'b'} is copied into the hollow cells.` : 'Same shape, so matching cells are added.';
  }
  draw();
  return { el: h('div', { class: 'descent' }, h('div', { class: 'cell' }, stage), h('div', { class: 'side' }, h('p', { class: 'lab-name' }, 'Shape of a'), segmented({ label: 'Shape of a', value: a, options: Object.entries(A).map(([k, v]) => [k, showShape(v)]), onchange: (v) => { a = v; draw(); } }).el, h('p', { class: 'lab-name' }, 'Shape of b'), segmented({ label: 'Shape of b', value: b, options: Object.entries(B).map(([k, v]) => [k, showShape(v)]), onchange: (v) => { b = v; draw(); } }).el, say)), destroy() {} };
}
