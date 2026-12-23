// One neuron: two inputs, two weights, a bias and a yes or no. Set it by hand, let it correct itself, then find what it can never do.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { fires, correct } from '../algorithms/perceptron.js';
import { scope, slider, segmented, board, layout, button, num, rush } from './kit.js';
import { plane, glyph } from './plane.js';
import { wire } from './wires.js';

const CORNERS = [[0, 0], [0, 1], [1, 0], [1, 1]];
export const GATES = { and: ['AND', [0, 0, 0, 1], 'yes only if both are on'], or: ['OR', [0, 1, 1, 1], 'yes if at least one is on'], nand: ['NOT BOTH', [1, 1, 1, 0], 'yes unless both are on'], xor: ['EXACTLY ONE', [0, 1, 1, 0], 'yes if one is on and the other is off'] };
const SOLVED = [{ w: [2, 2], b: -1 }, { w: [-2, -2], b: 3 }, { w: [2, 2], b: -3 }], blank = () => ({ w: [0, 0], b: 0 }), NAMES = ['A', 'B', 'Output'];
export const answer = (team, x) => (team.length === 1 ? fires(team[0], x) : fires(team[2], [fires(team[0], x), fires(team[1], x)]));

export default function neuron({ gate = 'and', team: begin = 1 } = {}) {
  const sc = scope(); let kind = gate, team = begin === 3 ? [blank(), blank(), blank()] : [{ w: [1, 0], b: 0 }], chosen = 0, at = 3, turns = 0, wait = 0, cursor = 0;
  const now = () => team[chosen], wanted = () => GATES[kind][1], wrong = () => CORNERS.filter((x, i) => answer(team, x) !== wanted()[i]).length;
  const inputs = (k, x) => (team.length === 3 && k === 2 ? [fires(team[0], x), fires(team[1], x)] : x);

  const picture = board(sc, { label: 'The neuron with its inputs, weights and answer', height: 176, role: 'img', draw(layer, w, hgt) {
    const x = CORNERS[at], cols = team.length === 1 ? [40, w / 2, w - 40] : [34, w * 0.42, w * 0.72, w - 34], mid = hgt / 2, ys = [44, hgt - 44];
    const dot = (cx, cy, v, name, on, big) => [s('circle', { class: `cellnode ${v ? 'on' : ''} ${on ? 'chosen' : ''}`, cx, cy, r: big ? 24 : 19 }), s('text', { class: `cellword ${v ? 'on' : ''}`, x: cx, y: cy + 5 }, name)];
    const line = (k, x1, y1, x2, y2, value, t) => { const weight = team[k].w[t]; return [wire(x1, y1, x2, y2, weight, 3, value ? '' : 'idle'), s('text', { class: 'wire-word', x: x1 + (x2 - x1) * 0.42, y: y1 + (y2 - y1) * 0.42 + (t ? 17 : -8) }, `× ${num(weight, 1).replace('.0', '')}`)]; };
    if (team.length === 1) { const n = team[0], sum = n.w[0] * x[0] + n.w[1] * x[1] + n.b; add(layer, [x.map((v, t) => line(0, cols[0], ys[t], cols[1], mid, v, t)), s('line', { class: 'wire', x1: cols[1], y1: mid, x2: cols[2], y2: mid, 'stroke-width': 2 }), x.map((v, t) => dot(cols[0], ys[t], v, String(v))), dot(cols[1], mid, sum > 0, num(sum, 1).replace('.0', ''), true, true), dot(cols[2], mid, answer(team, x), answer(team, x) ? 'yes' : 'no'), s('text', { class: 'row-name', x: cols[1], y: mid + 46, 'text-anchor': 'middle' }, `bias ${num(n.b, 1).replace('.0', '')}`)]); return; }
    const mids = [fires(team[0], x), fires(team[1], x)];
    add(layer, [[0, 1].map((k) => x.map((v, t) => wire(cols[0], ys[t], cols[1], ys[k], team[k].w[t], 3, v ? '' : 'idle'))), mids.map((v, t) => wire(cols[1], ys[t], cols[2], mid, team[2].w[t], 3, v ? '' : 'idle')), s('line', { class: 'wire', x1: cols[2], y1: mid, x2: cols[3], y2: mid, 'stroke-width': 2 }), x.map((v, t) => dot(cols[0], ys[t], v, String(v))), mids.map((v, t) => dot(cols[1], ys[t], v, NAMES[t], chosen === t, true)), dot(cols[2], mid, answer(team, x), 'Out', chosen === 2, true), dot(cols[3], mid, answer(team, x), answer(team, x) ? 'yes' : 'no')]);
  } });
  const field = plane(sc, { label: 'The four possible inputs, and the side on which the answer is yes', height: 330, range: [-0.5, 1.5, -0.5, 1.5], names: ['First input', 'Second input'], cell: 9, ground: () => { const t = team.map((n) => ({ ...n })); return (x, y) => [answer(t, [x, y]), 0.75]; }, draw(sx, sy) {
    const border = (n, k) => { const [a, b] = n.w; if (!a && !b) return null; const cut = Math.abs(b) > Math.abs(a) ? [[-0.5, (-n.b + 0.5 * a) / b], [1.5, (-n.b - 1.5 * a) / b]] : [[(-n.b + 0.5 * b) / a, -0.5], [(-n.b - 1.5 * b) / a, 1.5]]; return [s('path', { class: `border ${team.length === 3 && chosen !== k ? 'soft' : ''}`, 'clip-path': 'url(#neuron-clip)', d: `M${sx(cut[0][0])} ${sy(cut[0][1])}L${sx(cut[1][0])} ${sy(cut[1][1])}` })]; };
    return [s('clipPath', { id: 'neuron-clip' }, s('rect', { x: sx(-0.5), y: sy(1.5), width: sx(1.5) - sx(-0.5), height: sy(-0.5) - sy(1.5) })), (team.length === 1 ? team : team.slice(0, 2)).map(border),
      CORNERS.map((x, i) => [i === at && s('circle', { class: 'wrong-ring here', cx: sx(x[0]), cy: sy(x[1]), r: 19 }), glyph(wanted()[i], sx(x[0]), sy(x[1]), 8), answer(team, x) !== wanted()[i] && s('text', { class: 'glyph g3', x: sx(x[0]), y: sy(x[1]) - 24 }, 'wrong')])];
  } });
  const rows = h('div', { class: 'truth', role: 'group', 'aria-label': 'The four inputs' }), say = h('p', { class: 'status', role: 'status' }), dials = h('div', { class: 'stack' }), who = h('div'), keys = h('div', { class: 'btn-row' });
  const sliders = [0, 1, 2].map((k) => slider({ label: ['Weight of the first input', 'Weight of the second input', 'Bias'][k], min: -4, max: 4, step: 0.5, value: 0, format: (v) => num(v, 1), oninput: (v) => { runner.stop(); if (k < 2) now().w[k] = v; else now().b = v; draw(''); } }));
  dials.append(...sliders.map((d) => d.el));

  function draw(text) {
    [...now().w, now().b].forEach((v, k) => sliders[k].set(v)); picture.redraw(); field.redraw();
    swap(rows, h('p', { class: 'truth-head', 'aria-hidden': 'true' }, ['inputs', 'sum', 'says', 'should'].map((t) => h('span', {}, t))), CORNERS.map((x, i) => { const own = inputs(chosen, x), n = now(), sum = n.w[0] * own[0] + n.w[1] * own[1] + n.b, says = answer(team, x), right = says === wanted()[i]; return h('button', { type: 'button', 'aria-pressed': String(i === at), class: right ? 'right' : 'wrong', onclick: () => { at = i; draw(); } }, h('span', {}, `${x[0]}, ${x[1]}`), h('span', {}, num(sum, 1).replace('.0', '')), h('span', {}, says ? 'yes' : 'no'), h('span', {}, wanted()[i] ? 'yes' : 'no', h('i', { 'aria-hidden': 'true' }, right ? ' ✓' : ' ✕'), h('span', { class: 'sr' }, right ? ', right' : ', wrong'))); }));
    const bad = wrong();
    if (text === undefined) return;
    say.textContent = text || (bad ? `${bad} of the 4 answers ${bad === 1 ? 'is' : 'are'} wrong. ${kind === 'xor' && team.length === 1 ? 'Can one straight border put both “yes” corners on one side?' : 'Move a slider, or let the neuron correct itself.'}` : `All four answers are right: ${GATES[kind][2]}.`);
    if (!bad && kind === 'xor' && labMilestone('neuron:xor')) toast('Two layers', 'You solved the puzzle that one neuron can never solve.');
  }
  /** One application of the perceptron rule to the next wrong answer. */
  function fix() {
    for (let k = 0; k < 4; k += 1) { const i = (cursor + k) % 4, x = CORNERS[i], y = wanted()[i]; if (fires(team[0], x) === y) continue;
      const up = y === 1; team[0] = correct(team[0], x, y); cursor = i + 1; at = i; turns += 1;
      draw(`Correction ${turns}: for ${x[0]}, ${x[1]} it should say ${up ? 'yes' : 'no'}. So ${up ? 'add' : 'subtract'} the inputs ${up ? 'to' : 'from'} the weights, and 1 ${up ? 'to' : 'from'} the bias.`); return true; }
    return false;
  }
  const runner = sc.loop(field.box, () => {
    if (wait > 0) { wait -= 1; return true; } wait = 34;
    if (!fix()) { draw(`Learned after ${turns} ${turns === 1 ? 'correction' : 'corrections'}. All four answers are right.`); return false; }
    if (turns >= 24 && kind === 'xor') { draw('24 corrections, and it is still turning in circles. It would go on forever: no straight border separates these corners. Add a layer.'); return false; }
    return true;
  });
  function arrange() {
    const three = team.length === 3;
    swap(who, three && segmented({ label: 'Neuron to set', show: true, options: NAMES.map((n, i) => [String(i), n]), value: String(chosen), onchange: (v) => { chosen = Number(v); draw(''); } }).el);
    swap(keys, three ? [button('Show one solution', () => { team = SOLVED.map((n) => ({ w: [...n.w], b: n.b })); draw(kind === 'xor' ? 'A says “at least one”. B says “not both”. The output says yes only if both of them do.' : ''); }), button('Back to one neuron', () => { team = [{ w: [1, 0], b: 0 }]; chosen = 0; arrange(); draw(''); })]
      : [button('Let it learn', () => { turns = 0; wait = 0; if (!rush(() => fix() && turns < 24)) runner.start(); else draw(''); }, 'primary'), button('One correction', () => { runner.stop(); if (!fix()) draw('Nothing to correct.'); }), button('Use three neurons', () => { runner.stop(); team = [blank(), blank(), blank()]; chosen = 0; arrange(); draw('Two neurons now look at the inputs, and a third looks at those two. Set A and B first, then the output.'); })]);
  }
  const gates = segmented({ label: 'What it should learn', show: true, options: Object.entries(GATES).map(([k, v]) => [k, v[0]]), value: kind, onchange: (v) => { runner.stop(); kind = v; turns = 0; draw(''); } });
  arrange(); draw('');
  return { el: layout([picture.box, field.box, h('p', { class: 'key' }, h('span', { class: 'k1' }, '✕ should be yes'), h('span', { class: 'k0' }, '● should be no'), h('span', {}, 'Tinted: what it says now'))], gates.el, rows, say, who, dials, keys), destroy: sc.destroy };
}
