// Pictures and sentences in one space: find a photograph with a sentence, name a breed without training, and watch pairs find each other.
import { h, s, swap, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { softmax, learn } from '../algorithms/pairs.js';
import { rng } from '../algorithms/random.js';
import { scope, slider, segmented, layout, button, readouts, board, linear, ticks, num } from './kit.js';

const BALL = [5, 6, 7, 8], BOX = [20, 21], percent = (v) => (v < 0.005 ? '<1%' : `${Math.round(100 * v)}%`);
/** What the six pairs of the third part show: photograph number and words. */
const SIX = [[4, 'dog in the snow', 'snow'], [2, 'dog on a beach', 'beach'], [13, 'puppy in autumn leaves', 'leaves'], [20, 'cat in a box', 'box'], [28, 'black cat', 'black cat'], [25, 'cat in a sink', 'sink']];

export default async function pairs({ tab = 'find' } = {}) {
  const [file, raw] = await Promise.all([fetch('assets/data/pairs.json').then((r) => r.json()), fetch('assets/data/pairs.bin').then((r) => r.arrayBuffer())]), sc = scope(), bytes = new Uint8Array(raw), count = file.truth.length, main = h('div', { class: 'stack' }), side = h('div', { class: 'stack' });
  const cosines = (who, how, where) => { const at = ((file.who.indexOf(who) * file.how.length + file.how.indexOf(how)) * file.where.length + file.where.indexOf(where)) * count; return Array.from(bytes.subarray(at, at + count), (v) => file.low + ((file.high - file.low) * v) / 255); };
  const face = (i, cls = 'photo') => h('span', { class: cls, style: { 'background-position': `${(100 * (i % file.across)) / (file.across - 1)}% ${(100 * Math.floor(i / file.across)) / (count / file.across - 1)}%` } });
  const select = (label, options, value, fn, empty) => h('label', { class: 'word-field' }, h('span', {}, label), h('select', { class: 'field', onchange: (e) => fn(e.target.value) }, options.map((o) => h('option', { value: o, selected: o === value }, o || empty))));

  /* 1. Find */
  let who = 'a dog', how = '', where = 'with a ball'; const wall = h('ol', { class: 'photo-wall' }), said = h('p', { class: 'sentence' }), say = h('p', { class: 'status', role: 'status' }), tiles = Array.from({ length: count }, (_, i) => h('li', { 'data-photo': i }, face(i), h('span', { class: 'num' })));
  const sentence = () => { const noun = who.split(' ').slice(1).join(' '), first = who.split(' ')[0], art = first === 'two' ? 'two' : /^[aeiou]/.test(how || noun) ? 'an' : 'a'; return `a photo of ${art} ${how ? `${how} ` : ''}${noun}${where ? ` ${where}` : ''}`; };
  function sort() {
    const cos = cosines(who, how, where), order = cos.map((_, i) => i).sort((a, b) => cos[b] - cos[a]), was = tiles.map((t) => (t.isConnected ? t.getBoundingClientRect() : null)); said.textContent = `“${sentence()}”`;
    tiles.forEach((t, i) => { t.lastChild.textContent = num(cos[i], 2); t.classList.toggle('best', order.indexOf(i) < 4); }); wall.append(...order.map((i) => tiles[i]));
    if (!reducedMotion() && was[0]) tiles.forEach((t, i) => { const now = t.getBoundingClientRect(), dx = was[i].left - now.left, dy = was[i].top - now.top; if (dx || dy) t.animate([{ transform: `translate(${dx}px,${dy}px)` }, { transform: 'none' }], { duration: 420, easing: 'cubic-bezier(.2,.7,.2,1)' }); });
    const top = order.slice(0, 4), balls = top.filter((i) => BALL.includes(i)).length, boxes = order.slice(0, 2).filter((i) => BOX.includes(i)).length;
    if (where === 'without a ball' && balls > 1) { say.textContent = `You asked for no ball. ${balls} of the first 4 photographs show one. The word “ball” counts, and the little word “without” hardly does.`; if (labMilestone('pairs:without')) toast('It does not hear “without”', 'CLIP compares what is mentioned. That something should be missing gets lost.'); } else if (where === 'that is not in a box' && boxes) { say.textContent = `You asked for no box, and ${boxes === 2 ? 'both boxes come first' : 'a box comes first'}. Denial gets lost in one single arrow.`; if (labMilestone('pairs:without')) toast('It does not hear “not”', 'CLIP compares what is mentioned. That something should be missing gets lost.'); } else say.textContent = who === 'two cats' ? 'No photograph shows two cats. CLIP still ranks them all: a ranking never says “nothing fits”. Compare the numbers instead.' : `The best photograph gets ${num(cos[order[0]], 2)}, the last one ${num(cos[order.at(-1)], 2)}. These are cosines between arrows with 512 numbers.`;
  }
  function findTab() {
    const again = (fn) => (v) => { fn(v); sort(); }, ask = (a, b, c) => button(`${[b, a.replace(/^an? /, '')].filter(Boolean).join(' ')} ${c}`.trim(), () => { who = a; how = b; where = c; findTab(); }, 'quiet');
    swap(main, h('div', { class: 'triple' }, select('Who?', file.who, who, again((v) => { who = v; })), select('How?', file.how, how, again((v) => { how = v; }), '(no word)'), select('Where and what?', file.where, where, again((v) => { where = v; }), '(no words)')), said, wall);
    swap(side, say, h('p', { class: 'lab-name' }, 'Ask for'), h('div', { class: 'btn-row' }, ask('a dog', '', 'without a ball'), ask('a cat', 'black', ''), ask('a cat', '', 'in a cardboard box'), ask('a dog', 'happy', ''), ask('two cats', '', '')), h('p', {}, 'Nobody wrote captions for these photographs. CLIP turns a picture into an arrow and a sentence into an arrow, and the page sorts by the angle between them.'), h('p', { class: 'fine' }, `All ${(file.who.length * file.how.length * file.where.length).toLocaleString('en-US')} sentences of this form were read by the real model in advance. The frames mark the first four.`)); sort();
  }

  /* 2. Name the breed */
  let shot = 25, form = 2;
  function nameTab() {
    const f = file.forms[form], top = f.top[shot], truth = file.truth[shot], hit = top[0][0] === truth, list = h('ol', { class: 'near-list' }, top.map(([b, p]) => h('li', { class: b === truth ? 'true' : '' }, h('b', {}, file.breeds[b]), h('span', { class: 'lane' }, h('i', { style: { width: `${100 * p}%` } })), h('span', { class: 'num' }, percent(p)))));
    swap(main, h('div', { class: 'named' }, face(shot, 'photo large'), h('div', { class: 'stack' }, h('p', { class: 'pixel-name' }, 'The four best of 37 sentences'), list, h('p', { class: 'status', role: 'status' }, hit ? `Right: it is a ${file.breeds[truth]}.` : `Wrong: it is a ${file.breeds[truth]}.`))), h('p', { class: 'pixel-name' }, 'Choose a photograph'), h('div', { class: 'photo-wall pickable' }, file.truth.map((b, i) => h('button', { type: 'button', 'aria-pressed': String(i === shot), 'aria-label': `Photograph ${i + 1}`, onclick: () => { shot = i; nameTab(); } }, face(i)))));
    const reads = readouts({ right: ['Right breed, all photographs', 'lead'], kind: ['Cat or dog'], n: ['Photographs'] }); reads.set({ right: `${num(100 * f.right, 1)}%`, kind: `${num(100 * f.kind, 1)}%`, n: file.tested.toLocaleString('en-US') });
    swap(side, select('Every breed is put into this sentence', file.forms.map((k) => k.label), f.label, (v) => { form = file.forms.findIndex((k) => k.label === v); nameTab(); }), reads.el, h('p', {}, 'CLIP was never trained to name breeds. We write 37 sentences, one for each breed, and take the one whose arrow is closest to the photograph.'), h('p', { class: 'fine' }, 'Guessing would be right in 3% of the cases. The words around the name matter, because CLIP learned from captions, and captions are rarely a single word.'));
    if (!hit && labMilestone('pairs:wrong')) toast('A mistake', `CLIP says ${file.breeds[top[0][0]]}. It is a ${file.breeds[truth]}.`);
  }

  /* 3. How pairs find each other */
  let scale = 5, seed = 1, state, steps = 0, losses = [];
  const start = () => { const r = rng(seed); state = { photos: SIX.map(() => 2 * Math.PI * r()), texts: SIX.map(() => 2 * Math.PI * r()) }; steps = 0; losses = [learn(state.photos, state.texts, scale, 0).loss]; };
  const told = h('p', { class: 'status', role: 'status' }), reads = readouts({ loss: ['Loss', 'lead'], step: ['Steps'], own: ['Mean cosine of the pairs'], other: ['of all others'] });
  const circle = board(sc, { label: 'Six photographs and six sentences as arrows on a circle', height: 430, role: 'img', draw(g, w, hgt) {
    const R = Math.min(w / 2 - 74, hgt / 2 - 40), cx = w / 2, cy = hgt / 2, at = (a, k) => [cx + k * R * Math.cos(a), cy - k * R * Math.sin(a)], px = 46;
    const lefts = state.texts.map((a, i) => ({ i, a, left: Math.cos(a) < 0, y: at(a, 1.12)[1] + 4 }));                                  // labels keep a distance of 16 from each other on each side
    for (const side2 of [true, false]) { const l = lefts.filter((v) => v.left === side2).sort((p, q) => p.y - q.y); for (let k = 1; k < l.length; k += 1) l[k].y = Math.max(l[k].y, l[k - 1].y + 16); for (let k = l.length - 1, floor = hgt - 6; k >= 0; k -= 1) { l[k].y = Math.min(l[k].y, floor); floor = l[k].y - 16; } }
    g.append(s('circle', { class: 'ring-line', cx, cy, r: R }), ...state.photos.map((a, i) => { const [x1, y1] = at(a, 1), [x2, y2] = at(state.texts[i], 1); return s('line', { class: 'pair-line', x1, y1, x2, y2 }); }),
      ...lefts.flatMap(({ i, a, left, y }) => { const [x, y0] = at(a, 1), tx = Math.max(left ? 60 : cx, Math.min(left ? cx : w - 60, at(a, 1.12)[0])); return [s('circle', { class: 'px-b', cx: x, cy: y0, r: 6 }), s('text', { class: 'caption', x: tx, y, 'text-anchor': left ? 'end' : 'start' }, SIX[i][w < 560 ? 2 : 1])]; }),
      ...state.photos.flatMap((a, i) => { const [x, y] = at(a, 0.8), [dx, dy] = at(a, 1), n = SIX[i][0], big = px * file.across; return [s('line', { class: 'spoke', x1: x, y1: y, x2: dx, y2: dy }), s('svg', { x: x - px / 2, y: y - px / 2, width: px, height: px, viewBox: `${(n % file.across) * px} ${Math.floor(n / file.across) * px} ${px} ${px}` }, s('image', { href: 'assets/photos/forty.webp', width: big, height: (big * count) / file.across / file.across, preserveAspectRatio: 'none' })), s('circle', { class: 'px-a', cx: dx, cy: dy, r: 6 })]; }));
  } });
  const curve = board(sc, { label: 'Loss after every step', height: 130, role: 'img', draw(g, w, hgt) { const most = Math.max(2, ...losses) * 1.05, x = linear(0, Math.max(60, losses.length), 30, w - 6), y = linear(0, most, hgt - 8, 8); g.append(s('g', { class: 'axes', 'aria-hidden': 'true' }, ticks(0, most, 3).map((v) => [s('line', { x1: 30, x2: w - 6, y1: y(v), y2: y(v) }), s('text', { x: 24, y: y(v) + 4, 'text-anchor': 'end' }, String(v))])), s('path', { class: 'size-line on', d: `M${losses.map((l, i) => `${x(i).toFixed(1)} ${y(l).toFixed(1)}`).join('L')}` })); } });
  function step() { const r = learn(state.photos, state.texts, scale, 0.35 / scale); state = { photos: r.photos, texts: r.texts }; steps += 1; losses.push(learn(state.photos, state.texts, scale, 0).loss); }
  function show() {
    const { cos, loss } = learn(state.photos, state.texts, scale, 0), n = SIX.length, own = cos.reduce((t, r, i) => t + r[i], 0) / n, all = cos.flat().reduce((a, b) => a + b, 0), other = (all - own * n) / (n * n - n); reads.set({ loss: num(loss, 2), step: String(steps), own: num(own, 2), other: num(other, 2) }); circle.redraw(); curve.redraw();
    const good = cos.every((r, i) => r.every((v, j) => j === i || v < r[i])); told.textContent = steps === 0 ? 'At the beginning, all twelve arrows point somewhere. A photograph and its sentence have nothing to do with each other.' : good ? 'Every photograph now lies closer to its own sentence than to any other. Nobody said what a dog is: the pairs were enough.' : steps >= 240 && !loop.running ? 'Stuck. On a circle, an arrow cannot walk round its neighbours. Lower the sharpness, press “Go on”, and raise it again later. With 512 dimensions there is nearly always a way past.' : 'The matching pairs pull each other. Everything that does not match pushes.';
    if (good && steps > 0 && !loop.running && labMilestone('pairs:learn')) toast('Six pairs', 'Pulled together by their own partner, pushed apart by all the others.');
  }
  const loop = sc.loop(circle.box, () => { step(); show(); if (steps % 240 === 0 || losses.at(-1) < 0.02) { loop.stop(); go.textContent = 'Go on'; show(); return false; } return true; });
  const go = button('Let them learn', () => { if (loop.running) { loop.stop(); go.textContent = 'Go on'; show(); } else if (reducedMotion()) { for (let i = 0; i < 240; i += 1) step(); show(); } else { loop.start(); go.textContent = 'Stop'; } }, 'primary');
  function learnTab() {
    if (!state) start(); swap(main, h('div', { class: 'btn-row' }, go, button('New random start', () => { loop.stop(); seed += 1; go.textContent = 'Let them learn'; start(); show(); })), circle.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '● photograph'), h('span', { class: 'k1' }, '● sentence'), h('span', {}, 'Line: belongs together')));
    swap(side, told, reads.el, slider({ label: 'Sharpness of the comparison', min: 1, max: 30, step: 1, value: scale, format: String, oninput: (v) => { scale = v; losses = [learn(state.photos, state.texts, scale, 0).loss]; steps = 0; show(); } }).el, h('p', { class: 'pixel-name' }, 'Loss'), curve.box, h('p', { class: 'fine' }, 'A small model of the idea: twelve arrows in two dimensions, trained live with the loss of CLIP. The real model has 512 dimensions, networks that calculate the arrows, 400 million pairs, and learned a sharpness of 100.')); show();
  }
  const open = (v) => { loop.stop(); ({ find: findTab, name: nameTab, learn: learnTab })[v](); }; open(tab);
  return { el: layout([h('div', { class: 'tab-row' }, segmented({ label: 'Part', options: [['find', 'Find a photo'], ['name', 'Name the breed'], ['learn', 'How it learns']], value: tab, onchange: open }).el), main], side), destroy: sc.destroy };
}
