// Backpropagation on a graph small enough to do by hand: values run forwards, blame runs backwards, one node at a time.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { OPS, values, blame as share } from '../algorithms/graph.js';
import { scope, slider, segmented, board, layout, button, num } from './kit.js';

/** Each node: its place (across 0 to 1, level from the top) and the side for its name. Leaves have no operation. `learn` marks the weights. */
export const GRAPHS = {
  one: { name: 'One neuron', start: { x: 2, w: -1.5, b: 1, y: 1 }, learn: ['w', 'b'], says: 'prediction = tanh(w × x + b), loss = (prediction − y)²', nodes: [
    { id: 'x', at: [0.25, 0], side: 'l', name: 'input x' }, { id: 'w', at: [0.6, 0], side: 'r', name: 'weight w' }, { id: 'b', at: [0.8, 1], side: 'r', name: 'bias b' }, { id: 'wx', op: 'times', from: ['w', 'x'], at: [0.42, 1], side: 'l', name: 'w × x' }, { id: 'z', op: 'plus', from: ['wx', 'b'], at: [0.52, 2], side: 'l', name: 'sum' }, { id: 'p', op: 'tanh', from: ['z'], at: [0.52, 3], side: 'l', name: 'prediction' }, { id: 'y', at: [0.8, 3], side: 'r', name: 'answer y' }, { id: 'e', op: 'minus', from: ['p', 'y'], at: [0.66, 4], side: 'l', name: 'error' }, { id: 'loss', op: 'square', from: ['e'], at: [0.66, 5], side: 'l', name: 'loss' }] },
  two: { name: 'Two layers', start: { x: 1.5, w1: 0.8, w2: -1.2, y: 1 }, learn: ['w1', 'w2'], says: 'prediction = w2 × ReLU(w1 × x), loss = (prediction − y)²', nodes: [
    { id: 'x', at: [0.25, 0], side: 'l', name: 'input x' }, { id: 'w1', at: [0.6, 0], side: 'r', name: 'weight w1' }, { id: 'a', op: 'times', from: ['w1', 'x'], at: [0.42, 1], side: 'l', name: 'w1 × x' }, { id: 'h', op: 'relu', from: ['a'], at: [0.42, 2], side: 'l', name: 'hidden neuron' }, { id: 'w2', at: [0.78, 2], side: 'r', name: 'weight w2' }, { id: 'p', op: 'times', from: ['w2', 'h'], at: [0.52, 3], side: 'l', name: 'prediction' }, { id: 'y', at: [0.8, 3], side: 'r', name: 'answer y' }, { id: 'e', op: 'minus', from: ['p', 'y'], at: [0.66, 4], side: 'l', name: 'error' }, { id: 'loss', op: 'square', from: ['e'], at: [0.66, 5], side: 'l', name: 'loss' }] },
  twice: { name: 'One weight, used twice', start: { x: 1, w: 0.7, y: 1 }, learn: ['w'], says: 'prediction = w × (w × x), loss = (prediction − y)²', nodes: [
    { id: 'x', at: [0.25, 0], side: 'l', name: 'input x' }, { id: 'w', at: [0.7, 0], side: 'r', name: 'weight w' }, { id: 'a', op: 'times', from: ['w', 'x'], at: [0.36, 1], side: 'l', name: 'w × x' }, { id: 'p', op: 'times', from: ['w', 'a'], at: [0.55, 2.2], side: 'l', name: 'prediction' }, { id: 'y', at: [0.8, 2.2], side: 'r', name: 'answer y' }, { id: 'e', op: 'minus', from: ['p', 'y'], at: [0.68, 3.6], side: 'l', name: 'error' }, { id: 'loss', op: 'square', from: ['e'], at: [0.68, 5], side: 'l', name: 'loss' }] },
};
const show = (v) => num(v, 2).replace(/\.00$/, ''), LOCAL = { times: 'the slope of a product is the other number', plus: 'a sum passes the blame on unchanged', minus: 'a difference passes it on unchanged to the first, and turned round to the second', square: 'the slope of a square is twice the number', tanh: 'the slope of tanh is 1 minus its output squared', relu: 'the slope of ReLU is 1 when the number is above zero, and 0 below' };

export default function blameLab({ graph = 'one' } = {}) {
  const sc = scope(); let kind = graph, inputs = { ...GRAPHS[kind].start }, step = 0, chosen = null, tried = false;
  const g = () => GRAPHS[kind], ops = () => g().nodes.filter((n) => n.op), byId = (id) => g().nodes.find((n) => n.id === id);
  let v, grads, paths;
  /** Steps 1..n compute the values. Steps n + 1..2n visit the same nodes in reverse. */
  const total = () => ops().length * 2, forwards = () => Math.min(step, ops().length), backwards = () => Math.max(0, step - ops().length);
  const known = (id) => { const i = ops().findIndex((n) => n.id === id); return i < 0 || i < forwards(); };
  const visited = () => [...ops()].reverse().slice(0, backwards()), blamed = (id) => id === 'loss' ? step >= ops().length : visited().some((n) => n.from.includes(id));
  const current = () => (step === 0 ? null : step <= ops().length ? ops()[step - 1] : visited().at(-1));

  const picture = board(sc, { label: 'The calculation as a graph, from the inputs at the top to the loss at the bottom', height: 560, draw(layer, w, hgt) {
    const r = 24, wide = Math.min(w, 460), left = (w - wide) / 2, px = (a) => left + 30 + a * (wide - 60), py = (k) => 32 + (k / 5) * (hgt - 64), now = current(), back = step > ops().length;
    for (const n of ops()) for (const from of n.from) {
      const a = byId(from), [x1, y1, x2, y2] = [px(a.at[0]), py(a.at[1]), px(n.at[0]), py(n.at[1])], d = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / d, uy = (y2 - y1) / d, live = now?.id === n.id, done = back && visited().some((q) => q.id === n.id);
      const [p, q, t, u] = done ? [x2 - ux * (r + 2), y2 - uy * (r + 2), x1 + ux * (r + 4), y1 + uy * (r + 4)] : [x1 + ux * (r + 2), y1 + uy * (r + 2), x2 - ux * (r + 4), y2 - uy * (r + 4)];
      const turn = Math.atan2(u - q, t - p), tip = (e) => `${t - 10 * Math.cos(turn + e)} ${u - 10 * Math.sin(turn + e)}`;
      add(layer, [s('path', { class: `edge ${done ? 'back' : known(n.id) ? 'done' : ''} ${live ? 'live' : ''}`, d: `M${p} ${q}L${t} ${u}M${tip(0.45)}L${t} ${u}L${tip(-0.45)}` }), done && paths[from].length > 1 && s('text', { class: 'edge-word', x: x1 + (x2 - x1) * 0.45 + uy * 13, y: y1 + (y2 - y1) * 0.45 - ux * 13 + 8 }, show(paths[from].find((q2) => q2.via === n.id).share))]);
    }
    for (const n of g().nodes) {
      const x = px(n.at[0]), y = py(n.at[1]), has = known(n.id), side = n.side === 'l' ? -1 : 1, word = { x: x + side * (r + 9), 'text-anchor': side < 0 ? 'end' : 'start' }, pick = () => { chosen = n.id; draw(); };
      add(layer, s('g', { class: `node ${n.op ? '' : 'leaf'} ${g().learn.includes(n.id) ? 'weight' : ''} ${now?.id === n.id ? 'live' : ''} ${chosen === n.id ? 'chosen' : ''}`, role: 'button', tabindex: 0, 'aria-label': `${n.name}: ${has ? show(v[n.id]) : 'not calculated yet'}${blamed(n.id) ? `, blame ${show(grads[n.id])}` : ''}`, onclick: pick, onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); picture.svg.querySelector('.node.chosen')?.focus(); } } },
        n.op ? s('circle', { cx: x, cy: y, r }) : s('rect', { x: x - r - 2, y: y - 18, width: 2 * r + 4, height: 36, rx: 4 }), s('text', { class: 'node-op', x, y: y + 5 }, n.op && !has ? OPS[n.op][0] : show(v[n.id])),
        s('text', { class: 'node-name', ...word, y: y + (blamed(n.id) ? -3 : 4) }, n.name), blamed(n.id) && s('text', { class: 'node-blame', ...word, y: y + 14 }, show(grads[n.id]))));
    }
  } });
  const say = h('p', { class: 'status', role: 'status' }), detail = h('div', { class: 'working' }), dials = h('div', { class: 'stack' }), check = h('div', { class: 'stack' });
  const next = button('Next step', () => { step = Math.min(total(), step + 1); chosen = null; draw(); }, 'primary'), prev = button('Back', () => { step = Math.max(0, step - 1); chosen = null; draw(); });

  function explain() {
    const now = current();
    if (!now) return `Forward pass: calculate from top to bottom. ${g().says}.`;
    if (step <= ops().length) return `Forward: ${now.name} = ${now.from.length === 2 ? `${show(v[now.from[0]])} ${OPS[now.op][0]} ${v[now.from[1]] < 0 ? `(${show(v[now.from[1]])})` : show(v[now.from[1]])}` : now.op === 'square' ? `${show(v[now.from[0]])}²` : `${OPS[now.op][0]}(${show(v[now.from[0]])})`} = ${show(v[now.id])}.${step === ops().length ? ' That is the loss. Now go backwards, starting with a blame of 1.' : ''}`;
    return `Backward through “${OPS[now.op][0]}”: blame ${show(grads[now.id])} arrives, and ${LOCAL[now.op]}.${step === total() ? ' Every number now knows its share.' : ''}`;
  }
  function draw() {
    v = values(g().nodes, inputs); ({ grads, paths } = share(g().nodes, v)); picture.redraw(); say.textContent = explain(); next.disabled = step === total(); prev.disabled = step === 0;
    const id = chosen, n = id && byId(id), done = step === total();
    swap(detail, n && !blamed(id) && h('p', {}, n.op && !known(id) ? 'This number has not been calculated yet.' : 'No blame has reached this number yet. Go on stepping.'), n && blamed(id) && (id === 'loss' ? h('p', {}, 'The loss is where the blame starts: if the loss grows by a little, it grows by exactly that little. The slope is 1.')
      : [h('p', { class: 'lab-name' }, `Blame of ${n.name}`), paths[id].filter((q) => visited().some((o) => o.id === q.via)).map((q) => h('p', { class: 'num mono' }, `${show(q.arriving)} × ${show(q.local)} = ${show(q.share)}`)), h('p', {}, `${paths[id].length > 1 ? `It was used ${paths[id].length} times, so the shares are added: ${show(grads[id])}. ` : 'Arriving blame × own slope. '}${grads[id] === 0 ? 'Blame 0: changing it a little would not change the loss.' : `If ${n.name} grows a little, the loss ${grads[id] > 0 ? 'grows' : 'falls'} about ${show(Math.abs(grads[id]))} times as much.`}`)]),
      !n && step > 0 && h('p', { class: 'fine' }, 'Press any number in the graph to see how its blame was calculated.'));
    swap(check, done && [h('p', { class: 'lab-name' }, 'Is it true? Nudge a weight and measure'), h('div', { class: 'btn-row' }, g().learn.map((k) => button(`${k} + 0.01`, () => nudge(k)))), h('div', { class: 'btn-row' }, button('Take one step downhill', descend, 'primary'))]);
  }
  function nudge(k) {
    const more = values(g().nodes, { ...inputs, [k]: inputs[k] + 0.01 }), real = (more.loss - v.loss) / 0.01;
    say.textContent = `With ${k} = ${num(inputs[k] + 0.01, 2)} the loss goes from ${num(v.loss, 4)} to ${num(more.loss, 4)}. Divided by the nudge: ${num(real, 2)}. Backpropagation said ${num(grads[k], 2)}, without trying anything.`;
    if (!tried && labMilestone('blame:check')) toast('Checked by hand', 'You compared a gradient with a real nudge. Researchers do the same to find mistakes in their code.'); tried = true;
  }
  function descend() {
    const before = v.loss; for (const k of g().learn) inputs[k] = Math.min(3, Math.max(-3, inputs[k] - 0.1 * grads[k])); arrange(); draw();
    say.textContent = `Every weight moved a little against its blame (learning rate 0.1). The loss went from ${num(before, 3)} to ${num(v.loss, 3)}. ${v.loss < 0.001 ? 'There is almost nothing left to learn.' : 'All blame has been calculated again for the new weights.'}`;
  }
  const arrange = () => swap(dials, Object.keys(g().start).map((k) => slider({ label: byId(k).name[0].toUpperCase() + byId(k).name.slice(1), min: -3, max: 3, step: 0.1, value: inputs[k], format: (q) => num(q, 1), oninput: (q) => { inputs[k] = q; draw(); } }).el));
  const pick = segmented({ label: 'Calculation', options: Object.entries(GRAPHS).map(([k, q]) => [k, q.name]), value: kind, onchange: (q) => { kind = q; inputs = { ...g().start }; step = 0; chosen = null; arrange(); draw(); } });
  arrange(); draw();
  return { el: layout([pick.el, picture.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '↓ values, forwards'), h('span', { class: 'k1' }, '↑ blame (the gradient), backwards'))], h('div', { class: 'btn-row' }, next, prev, button('All at once', () => { step = total(); chosen = g().learn[0]; draw(); })), say, detail, check, dials), destroy: sc.destroy };
}
