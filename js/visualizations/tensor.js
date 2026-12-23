// The shape workshop: the same 24 numbers, cut, turned and averaged. Every number keeps its colour, so mix-ups can be seen.
import { h, s, add, swap, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { counting, reshape, permute, unsqueeze, mean, same } from '../algorithms/tensors.js';
import { scope, layout, button, num } from './kit.js';

const list = (v) => `[${v.join(', ')}]`, args = (v) => `(${v.join(', ')})`;
const cut = (...shape) => [`.reshape${args(shape)}`, (t) => reshape(t, shape)], turn = (...order) => [`.permute${args(order)}`, (t) => permute(t, order)], squash = (dim) => [`.mean(dim=${dim})`, (t) => mean(t, dim)];
const TOOLS = [['Cut the same row of numbers differently', [cut(24), cut(2, 12), cut(6, 4), cut(3, 8), cut(2, 4, 3)]], ['Turn: the axes change places, the numbers move', [turn(0, 2, 1), turn(1, 0, 2), turn(2, 0, 1)]], ['Add an axis, or average one away', [['.unsqueeze(0)', (t) => (t.shape.length > 3 ? t : unsqueeze(t, 0))], squash(0), squash(1), squash(2)]]];
const x = () => counting([2, 3, 4]), chain = (...steps) => steps.reduce((t, [, run]) => run(t), x());
/** Five jobs from real networks. The wanted result is calculated, never typed in. */
export const JOBS = [
  { id: 'flat', name: 'One row for each picture', why: 'A plain layer cannot read a grid. Give it one row of 12 numbers for each of the two pictures.', want: chain(cut(2, 12)) },
  { id: 'side', name: 'Pictures on their side', why: 'In both pictures, rows should become columns. Careful: two buttons give this shape, and only one gives this picture.', want: chain(turn(0, 2, 1)) },
  { id: 'batch', name: 'A batch of one', why: 'The network expects a batch, but you have a single example. Add an axis of length 1 in front.', want: unsqueeze(x(), 0) },
  { id: 'pool', name: 'One number for each picture', why: 'At the end of many image networks, each picture is averaged down to a single number.', want: chain(squash(2), squash(1)) },
  { id: 'heads', name: 'Join two heads', why: 'Inside a transformer: two heads (the first axis) have each written 4 numbers about 3 words. Make one row for each word, with the 4 numbers of head 0 first, then those of head 1.', want: chain(turn(1, 0, 2), cut(3, 8)) },
];

export default function tensorLab({ job = null } = {}) {
  const sc = scope(); let states = [{ t: x(), code: '', ids: x().data.map((v) => `n${v}`) }], error = '', task = JOBS.find((j) => j.id === job) || null, count = 0; const solved = new Set(), cells = new Map();
  const now = () => states.at(-1);
  const stage = h('div', { class: 'plot-box tensor-stage' }), layer = s('g'), frames = s('g'), svg = s('svg', { class: 'plot', role: 'img' }, frames, layer), code = h('code', { class: 'tensor-code' }), shape = h('p', { class: 'tensor-shape num' }), say = h('p', { class: 'status', role: 'status' }), jobs = h('div', { class: 'asks' }), about = h('div', { class: 'tensor-job', hidden: true });
  stage.append(svg); let w = 0;

  /** Where every number stands: the last axis runs across, the one before it down, the others are separate cards. */
  function places() {
    const dims = now().t.shape, cols = dims.at(-1) ?? 1, rows = dims.at(-2) ?? 1, cards = dims.slice(0, -2).reduce((a, b) => a * b, 1), gap = 18, wrap = dims.length < 2 && cols > 12 && w < 640 ? Math.ceil(cols / 12) : 1, across = Math.ceil(cols / wrap);
    let line = cards; while (line > 1 && (w - 12 - gap * (line - 1)) / (line * across) < 27) line = Math.ceil(line / 2);
    const size = Math.min(44, Math.floor((w - 12 - gap * (line - 1)) / (line * across))), wide = across * size, tall = rows * wrap * size, left = (w - line * wide - (line - 1) * gap) / 2;
    const spot = (i) => { const card = Math.floor(i / (rows * cols)), r = Math.floor(i / cols) % rows, c = i % cols; return [left + (card % line) * (wide + gap) + (c % across) * size, 8 + Math.floor(card / line) * (tall + gap) + (r * wrap + Math.floor(c / across)) * size]; };
    return { spot, size, boxes: Array.from({ length: cards }, (_, k) => [left + (k % line) * (wide + gap), 8 + Math.floor(k / line) * (tall + gap), wide, tall]), height: Math.ceil(cards / line) * (tall + gap) - gap + 16 };
  }
  function cell(id, value) {
    const own = id[0] === 'n' ? Number(id.slice(1)) : null, node = s('g', { class: `tcell ${own === null ? 'made' : own < 12 ? 'first' : 'second'}` }, s('rect', { rx: 3, 'fill-opacity': own === null ? null : 0.16 + 0.2 * Math.floor((own % 12) / 4) }), s('text', { 'text-anchor': 'middle' }, own === null ? num(value, Number.isInteger(value) ? 0 : 1) : value));
    layer.append(node); return node;
  }
  function draw() {
    if (!w) return;
    const { t, ids } = now(), { spot, size, boxes, height } = places(), keep = new Set(ids);
    stage.style.height = `${Math.max(height, 160)}px`; svg.setAttribute('viewBox', `0 0 ${w} ${Math.max(height, 160)}`);
    swap(frames, boxes.map(([a, b, c, d]) => s('rect', { class: 'tcard', x: a - 4, y: b - 4, width: c + 8, height: d + 8, rx: 5 })));
    for (const [id, node] of cells) if (!keep.has(id)) { cells.delete(id); node.classList.add('gone'); setTimeout(() => node.remove(), reducedMotion() ? 0 : 420); }
    ids.forEach((id, i) => {
      const fresh = !cells.has(id), node = cells.get(id) || cell(id, t.data[i]); cells.set(id, node);
      const [a, b] = spot(i), [box, word] = node.children, small = size < 30; node.style.setProperty('transform', `translate(${a}px, ${b}px)`);
      box.setAttribute('x', 1.5); box.setAttribute('y', 1.5); box.setAttribute('width', size - 3); box.setAttribute('height', size - 3);
      word.setAttribute('x', size / 2); word.setAttribute('y', size / 2 + (small ? 4 : 5)); word.style.setProperty('font-size', `${small ? 11.5 : 14}px`); if (fresh) requestAnimationFrame(() => node.classList.add('here'));
    });
    const dims = t.shape; svg.setAttribute('aria-label', `A tensor of shape ${list(dims)}. In reading order: ${t.data.map((v) => num(v, Number.isInteger(v) ? 0 : 1)).join(' ')}`);
    code.textContent = `y = x${states.map((q) => q.code).join('')}`; shape.textContent = `y.shape is ${list(dims)}`;
    const names = ['numbers across', 'rows', 'cards', 'groups of cards'], read = dims.length ? [...dims].reverse().map((d, i) => `${d} ${names[i]}`).reverse().join(', ') : 'a single number, without any axis';
    const done = task && same(t, task.want), close = task && !done && list(dims) === list(task.want.shape);
    if (done && !solved.has(task.id)) { solved.add(task.id); arrange(); if (task.id === 'side' && labMilestone('tensor:side')) toast('Turned, not scrambled', 'You used permute where reshape would have mixed up the picture without any warning.'); if (task.id === 'heads' && labMilestone('tensor:heads')) toast('Two heads, one row', 'This is the exact step with which a transformer joins its attention heads.'); }
    say.className = `status ${error ? 'bad' : done ? 'good' : close ? 'bad' : ''}`;
    say.textContent = error || (done ? `Right. ${t.shape.length ? `${read[0].toUpperCase()}${read.slice(1)}.` : ''} Every number is where it belongs.` : close ? 'The shape is right, but the numbers are in the wrong places. Follow the colours: PyTorch would not warn you.' : `${read[0].toUpperCase()}${read.slice(1)}.${states.length > 1 ? '' : ' Blue is picture 0, orange is picture 1.'}`);
    undo.disabled = states.length < 2;
  }
  function apply([text, run]) {
    error = '';
    try {
      const before = now(), t = run(before.t), at = new Map(before.t.data.map((v, i) => [v, before.ids[i]]));
      const ids = t.groups ? t.data.map(() => `m${++count}`) : t.data.map((v) => at.get(v));
      if (t.groups) t.groups.forEach((g, k) => { ids[k] = `m${++count}`; }); // averages are new numbers
      states.push({ t, ids: new Set(ids).size === ids.length ? ids : t.data.map(() => `m${++count}`), code: text });
    } catch (problem) { error = `PyTorch would stop here: ${problem.message}`; }
    draw();
  }
  const undo = button('Undo', () => { states.pop(); error = ''; draw(); });
  const restart = () => { states = states.slice(0, 1); error = ''; draw(); };
  function arrange() {
    swap(jobs, JOBS.map((j) => h('button', { type: 'button', class: 'ask', 'aria-pressed': String(task === j), onclick: () => { task = task === j ? null : j; arrange(); restart(); } }, `${solved.has(j.id) ? '✓ ' : ''}${j.name}`)));
    const row = task && task.want.data.slice(0, task.want.shape.at(-1) ?? 1).map((v) => num(v, Number.isInteger(v) ? 0 : 1)).join('  ');
    about.hidden = !task; swap(about, task && [h('p', {}, h('b', {}, `${task.name}. `), task.why), h('p', { class: 'num mono' }, `Wanted: shape ${list(task.want.shape)}, first row ${row}`)]);
  }
  sc.sized(stage, (a) => { w = a; draw(); }); arrange();
  return {
    el: layout([about, h('div', { class: 'tensor-head' }, code, shape), stage, say, h('div', { class: 'btn-row' }, undo, button('Back to x', restart, 'quiet'))],
      TOOLS.map(([title, tools]) => h('div', { class: 'stack' }, h('p', { class: 'lab-name' }, title), h('div', { class: 'tensor-tools', role: 'group', 'aria-label': title }, tools.map((tool) => h('button', { type: 'button', class: 'tool', onclick: () => apply(tool) }, tool[0]))))), h('p', { class: 'lab-name' }, 'Jobs from real networks'), jobs),
    destroy: sc.destroy,
  };
}
