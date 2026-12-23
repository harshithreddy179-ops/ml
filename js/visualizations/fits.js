// Will this model run on that machine? Memory for the weights and for the conversation, and a limit for the speed.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { MODELS, DEVICES, need, limit } from '../algorithms/budget.js';
import { scope, slider, segmented, layout, readouts, num } from './kit.js';

const gb = (v) => (v < 0.1 ? `${Math.round(v * 1000)} MB` : `${num(v, v < 10 ? 1 : 0)} GB`), whole = (v) => Math.round(v).toLocaleString('en-US');

export default function fits({ model: first = 'prelude' } = {}) {
  const sc = scope(); let model = MODELS.find((m) => m.id === first), bits = 4, tokens = 8000, people = 1;
  const rows = h('ol', { class: 'device-list' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ total: ['Memory needed', 'lead'], weights: ['The numbers of the model'], cache: ['The conversation'] }), about = h('p', { class: 'fine' });
  function draw() {
    const n = need(model, bits, tokens, people);
    swap(rows, DEVICES.map((d) => {
      const free = d.memory - d.own, ok = n.total <= free, scale = Math.max(d.memory, n.total + d.own), part = (v) => `${(100 * v) / scale}%`, fast = limit(model, bits, tokens, d);
      return h('li', { class: ok ? 'ok' : 'no' }, h('p', {}, h('b', {}, d.name), h('span', {}, ok ? `fits, at most ${fast >= 10 ? whole(fast) : num(fast, 1)} tokens a second` : d.own ? 'too small' : `needs ${whole(Math.ceil(n.total / free))} of them`)),
        h('div', { class: 'device-bar', role: 'img', 'aria-label': `${gb(d.own)} for the system, ${gb(n.weights)} for the model, ${gb(n.cache)} for the conversation, of ${d.memory} GB` }, h('i', { class: 'own', style: { width: part(d.own) } }), h('i', { class: 'w', style: { width: part(n.weights) } }), h('i', { class: 'c', style: { width: part(n.cache) } }), h('s', { style: { left: part(d.memory) } })));
    }));
    reads.set({ total: gb(n.total), weights: gb(n.weights), cache: gb(n.cache) });
    const small = DEVICES.find((d) => n.total <= d.memory - d.own);
    say.textContent = `${n.cache > n.weights ? 'The conversations need more memory than the model itself.' : small ? `The smallest machine that is enough: ${small.name.replace(', ', ' with ').replace(/^\w/, (c) => `a ${c.toLowerCase()}`)}.` : 'No single machine in this list is enough.'} ${model.mixture ? 'Only a small part of its numbers works on each token, so it is fast for its size.' : ''}`;
    about.textContent = `${model.name} (${model.year}): ${model.size >= 1 ? `${num(model.size, model.size < 10 ? 1 : 0)} billion` : '124 million'} numbers${model.mixture ? `, ${model.active} billion of them active for each token` : ''}. Every token of a conversation leaves ${whole(model.cache / 1024)} KB of notes behind. It can read ${whole(model.long)} tokens.`;
    const laptop = DEVICES[2]; if (model.size >= 9 && tokens >= 16000 && n.total <= laptop.memory - laptop.own && labMilestone('fits:laptop')) toast('On your own table', 'Nine billion numbers and a long conversation, on an ordinary laptop.');
    if (n.cache > n.weights && labMilestone('fits:cache')) toast('More notes than model', 'For many people or long texts, the cache becomes the bigger part.');
  }
  const long = slider({ label: 'Length of a conversation', min: 100, max: 1048576, log: true, value: tokens, format: (v) => `${whole(v < 1000 ? Math.round(v / 10) * 10 : Math.round(v / 100) * 100)} tokens`, oninput: (v) => { tokens = Math.min(v, model.long); if (v > model.long) long.set(model.long); draw(); } });
  const pick = segmented({ label: 'Model', show: true, value: model.id, options: MODELS.map((m) => [m.id, m.name]), onchange: (id) => { model = MODELS.find((m) => m.id === id); if (tokens > model.long) { tokens = model.long; long.set(tokens); } draw(); } });
  draw();
  return { el: layout(h('div', { class: 'stack' }, pick.el, segmented({ label: 'Bits for each number', show: true, value: '4', options: [['16', '16 bits'], ['8', '8 bits'], ['4', '4 bits']], onchange: (v) => { bits = Number(v); draw(); } }).el, rows, h('p', { class: 'key' }, h('span', {}, '■ system'), h('span', { class: 'k0' }, '■ model'), h('span', { class: 'k1' }, '■ conversation'), h('span', {}, '| end of the memory'))),
    say, reads.el, long.el, slider({ label: 'Conversations at the same time', min: 1, max: 64, step: 1, value: people, format: (v) => String(Math.round(v)), oninput: (v) => { people = Math.round(v); draw(); } }).el, about), destroy: sc.destroy };
}
