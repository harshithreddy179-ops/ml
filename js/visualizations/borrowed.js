// Borrowed eyes: what a network that has seen a million other photos makes of pets, and how few photos it then needs.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { scope, segmented, readouts, board, layout, linear, axes } from './kit.js';

const NAMES = { Sphynx: 'Sphynx', Bombay: 'Bombay', Abyssinian: 'Abyssinian', shiba_inu: 'Shiba Inu', havanese: 'Havanese', american_bulldog: 'American Bulldog' };
const WAYS = [['zero', 'Small network, from zero', 'g3'], ['frozen', 'Borrowed eyes, new last layer', 'g0'], ['tuned', 'Borrowed eyes, all layers adjusted', 'g1']];
const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length, pc = (v) => `${(v * 100).toFixed(1)}%`;

export default async function borrowed({ tab = 'see' } = {}) {
  const file = await (await fetch('assets/data/borrowed.json')).json(), sc = scope(), body = h('div'); let chosen = 5, size = 0, told = false;
  const { sizes, test } = file.curves, breed = (i) => file.breeds[i >> 3], kind = (i) => (i < 24 ? 'cat' : 'dog'), name = (i) => `${NAMES[breed(i)]}, a ${kind(i)}`;
  /** One photo out of the sheet of 8 by 6. */
  const photo = (i, tag = 'span', more = {}) => h(tag, { class: 'pet', style: { 'background-position': `${((i % 8) / 7) * 100}% ${(Math.floor(i / 8) / 5) * 100}%` }, ...(tag === 'span' && { role: 'img', 'aria-label': name(i) }), ...more });

  function see() {
    const picks = h('div', { class: 'pet-picks' }), rows = h('div', { class: 'stack' }), say = h('p', { class: 'status', role: 'status' });
    const row = (title, list) => { const hits = list.filter((k) => breed(k) === breed(chosen)).length; return h('div', { class: 'pet-row' }, h('p', { class: 'lab-name' }, title), h('div', { class: 'pet-line' }, list.map((k) => h('figure', { class: breed(k) === breed(chosen) ? 'same' : '' }, photo(k), h('figcaption', {}, `${breed(k) === breed(chosen) ? '✓ ' : ''}${NAMES[breed(k)]}`)))), h('p', { class: 'fine' }, `${hits} of 5 are the same breed`)); };
    const choose = segmented({ label: 'Breed', show: true, options: file.breeds.map((b, i) => [String(i), NAMES[b]]), value: String(chosen >> 3), onchange: (v) => { chosen = Number(v) * 8 + (chosen % 8); draw(); } });
    function draw() {
      swap(picks, Array.from({ length: 8 }, (_, k) => (chosen >> 3) * 8 + k).map((i) => photo(i, 'button', { type: 'button', 'aria-pressed': String(i === chosen), 'aria-label': `Photo ${(i % 8) + 1}: ${name(i)}`, onclick: () => { chosen = i; draw(); } })));
      swap(rows, h('div', { class: 'pet-chosen' }, photo(chosen), h('p', {}, 'Which of the other 47 photos look most like this one?')), row('Compared pixel by pixel', file.pixels[chosen]), row('Compared by the borrowed network', file.eyes[chosen]));
      const own = (list) => list.filter((k) => breed(k) === breed(chosen)).length, [a, b] = [own(file.pixels[chosen]), own(file.eyes[chosen])];
      say.textContent = b === 5 ? `All five neighbours are of the same breed, and nobody ever told this network the word “${NAMES[breed(chosen)]}”.` : `The network finds ${b}, the pixels find ${a}. ${b > a ? 'Look at the one that does not fit: what do the two photos share?' : ''}`;
      if (b === 5 && a <= 1 && told && labMilestone('borrowed:breed')) toast('Never taught, still seen', 'The network was trained on other things, but its last layer already sorts these breeds.'); told = true;
    }
    draw();
    const all = (list) => pc(mean(list.map((near, i) => mean(near.map((k) => (breed(k) === breed(i) ? 1 : 0))))));
    return layout([rows], choose.el, picks, say, h('p', { class: 'lab-name' }, 'Over all 48 photos, neighbours of the same breed'), h('dl', { class: 'reads' }, h('div', {}, h('dt', {}, 'By pixels'), h('dd', { class: 'num' }, all(file.pixels))), h('div', {}, h('dt', {}, 'By the network'), h('dd', { class: 'num' }, all(file.eyes)))), h('p', { class: 'fine' }, 'Blind chance would find about 15%. Photos: Oxford-IIIT Pet Dataset, CC BY-SA 4.0.'));
  }

  function count() {
    const chart = board(sc, { label: `Share of ${test} new photos sorted correctly, for three ways of learning`, height: 330, role: 'img', draw(layer, w, hgt) {
      const pad = { l: 46, r: 16, t: 26, b: 44 }, x = linear(Math.log(sizes[0]), Math.log(sizes.at(-1)), pad.l + 8, w - pad.r - 8), y = linear(0.45, 1, hgt - pad.b, pad.t), at = (n) => x(Math.log(n));
      add(layer, [axes({ x: at, y, w, hgt, pad, xTicks: w < 420 ? [10, 50, 200, 960] : sizes, yTicks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], fy: (v) => `${Math.round(v * 100)}%`, xLabel: 'Photos to learn from', yLabel: 'New photos sorted correctly' }), s('line', { class: 'here-line', x1: at(sizes[size]), x2: at(sizes[size]), y1: pad.t, y2: hgt - pad.b }),
        WAYS.map(([k, , g]) => { const rows = file.curves[k]; return s('g', { class: `way ${g}` }, rows.map((r, i) => s('line', { class: 'span', x1: at(sizes[i]), x2: at(sizes[i]), y1: y(Math.min(...r)), y2: y(Math.max(...r)) })), s('path', { d: rows.map((r, i) => `${i ? 'L' : 'M'}${at(sizes[i]).toFixed(1)} ${y(mean(r)).toFixed(1)}`).join('') }), rows.map((r, i) => s('circle', { cx: at(sizes[i]), cy: y(mean(r)), r: i === size ? 6.5 : 4 }))); })]);
    } });
    const reads = readouts(Object.fromEntries(WAYS.map(([k, title], i) => [k, [title, i ? '' : 'whole']]))), say = h('p', { class: 'status', role: 'status' });
    function draw() {
      chart.redraw(); const v = Object.fromEntries(WAYS.map(([k]) => [k, mean(file.curves[k][size])])), wrong = (p) => Math.round((1 - p) * test); reads.set(Object.fromEntries(Object.entries(v).map(([k, p]) => [k, pc(p)])));
      say.textContent = `With ${sizes[size]} photos the network from zero gets ${wrong(v.zero)} of ${test} new photos wrong, the borrowed eyes only ${wrong(v.frozen)}. ${size ? '' : 'Ten photos: five cats and five dogs.'}`;
      if (size === 0 && told === 'moved' && labMilestone('borrowed:ten')) toast('Ten photos', 'Most of the learning had already happened, on a million other pictures.');
    }
    draw();
    return layout([chart.box, h('p', { class: 'key' }, h('span', { class: 'k3' }, '● from zero'), h('span', { class: 'k0' }, '● new last layer only'), h('span', { class: 'k1' }, '● all layers adjusted'), h('span', {}, 'Thin bars: best and worst of three runs'))],
      segmented({ label: 'Photos to learn from', show: true, options: sizes.map((n, i) => [String(i), String(n)]), value: String(size), onchange: (v) => { size = Number(v); told = 'moved'; draw(); } }).el, reads.el, say);
  }
  const show = (v) => { told = false; swap(body, v === 'see' ? see() : count()); };
  show(tab);
  return { el: h('div', { class: 'stack wide' }, segmented({ label: 'Part', options: [['see', 'What it sees'], ['count', 'How many photos?']], value: tab, onchange: show }).el, body), destroy: sc.destroy };
}
