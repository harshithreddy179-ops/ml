// Type an index, see which cells NumPy would hand back.
import { h, swap } from '../dom.js';
import { parseIndex, showShape } from '../algorithms/arrays.js';
import { nextId } from './kit.js';

const TRY = ['1, 2', '0', ':, 1', '1:3, 2:', '::2, ::2', '-1', '::-1, 0', ':, 5'];
export default function slicer() {
  const shape = [4, 5], id = nextId('slice');
  const input = h('input', { class: 'field mono', id, value: '1:3, 2:', spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', oninput: () => draw() });
  const cells = Array.from({ length: shape[0] }, (_, r) => Array.from({ length: shape[1] }, (__, c) => h('td', { class: 'num' }, r * 10 + c)));
  const table = h('table', { class: 'cells' }, h('thead', {}, h('tr', {}, h('td'), Array.from({ length: shape[1] }, (_, c) => h('th', { scope: 'col' }, c)))), h('tbody', {}, cells.map((row, r) => h('tr', {}, h('th', { scope: 'row' }, r), row))));
  const say = h('p', { class: 'status', role: 'status' }), result = h('div', { class: 'result' });
  function draw() {
    cells.flat().forEach((td) => td.classList.remove('on'));
    input.classList.remove('bad');
    let cut;
    try { cut = parseIndex(input.value, shape); } catch (error) { input.classList.add('bad'); say.textContent = `${error.message[0].toUpperCase()}${error.message.slice(1)}.`; swap(result, h('p', { class: 'fine' }, 'NumPy would stop with an error here.')); return; }
    const [rows, cols] = cut.axes;
    rows.pick.forEach((r) => cols.pick.forEach((c) => cells[r][c].classList.add('on')));
    const n = rows.pick.length * cols.pick.length;
    say.textContent = !cut.shape.length ? 'Two plain numbers pick one cell. The result is a single value with no axes.'
      : cut.shape.length === 1 ? `A plain number uses up an axis, so the result is flat: shape ${showShape(cut.shape)}.` : `Two slices keep both axes: shape ${showShape(cut.shape)}${n ? '' : ', which is empty'}.`;
    const value = (r, c) => h('td', { class: 'num on' }, r * 10 + c);
    const line = rows.keep ? rows.pick.map((r) => cols.pick.map((c) => value(r, c))) : [cols.pick.map((c) => value(rows.pick[0], c))];
    const body = rows.keep && !cols.keep ? [line.flat()] : line; // a flat result is shown as one row, whichever axis it came from
    swap(result, n > 0 && h('table', { class: 'cells' }, h('tbody', {}, body.map((r) => h('tr', {}, r)))));
  }
  draw();
  return { el: h('div', { class: 'descent slicer' }, h('div', { class: 'cell' }, h('p', { class: 'lab-name' }, 'a, shape (4, 5)'), table), h('div', { class: 'side' }, h('label', { for: id }, 'Index'), h('div', { class: 'index-box' }, h('code', {}, 'a['), input, h('code', {}, ']')), h('div', { class: 'chips', role: 'group', 'aria-label': 'Examples' }, TRY.map((t) => h('button', { type: 'button', onclick: () => { input.value = t; draw(); } }, t))), say, h('p', { class: 'lab-name' }, 'Result'), result)), destroy() {} };
}
