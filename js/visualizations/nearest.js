// A vector database in small: follow links from point to point and find the nearest one without looking at all of them.
import { h, s, swap, toast, reducedMotion } from '../dom.js';
import { labMilestone } from '../progress.js';
import { clumps, build, find, nearest as truly, test, gap } from '../algorithms/neighbours.js';
import { scope, slider, segmented, layout, button, readouts, board, linear, draggable, ARROWS } from './kit.js';

const COUNT = 600, SIZES = [100, 1000, 10000], TRIES = 400;
const whole = (v) => Math.round(v).toLocaleString('en-US');

export default function nearestLab() {
  const sc = scope(), points = clumps(COUNT); let most = 4, width = 1, layers = true, q = [0.81, 0.2], index, out, shown = Infinity, X, Y, tick = 0;
  const make = () => { index = build(points, { most, layers }); };
  const seeker = s('g', { class: 'theta seeker', role: 'button', tabindex: 0 }, s('circle', { class: 'hit', r: 24 }), s('path', { class: 'cross', d: 'M-11 0H11M0 -11V11' }), s('circle', { class: 'core', r: 5 }));
  const map = board(sc, { label: 'Six hundred points and the links between them. The cross is the search. Drag it, or move it with the arrow keys.', height: 440, over: [seeker], draw(g, w, hgt) {
    X = linear(0, 1, 8, w - 8); Y = linear(0, 1, hgt - 8, 8); const at = (i) => `${X(points[i][0]).toFixed(1)} ${Y(points[i][1]).toFixed(1)}`, seen = new Set(shown === Infinity ? out.looked : []), walk = out.walk.slice(0, shown), here = walk.at(-1)[0], real = truly(points, q), end = shown === Infinity || shown >= out.walk.length;
    walk.forEach(([i, l]) => { if (shown !== Infinity) { seen.add(i); (index.graph[l][i] || []).forEach((k) => seen.add(k)); } });
    g.append(s('path', { class: 'web', d: index.graph[0].map((list, i) => list.map((k) => (k > i || !index.graph[0][k].includes(i) ? `M${at(i)}L${at(k)}` : '')).join('')).join('') }),
      ...points.map((p, i) => s('circle', { class: seen.has(i) ? 'seen' : 'point', cx: X(p[0]).toFixed(1), cy: Y(p[1]).toFixed(1), r: 2.2 + 1.5 * (index.level[i] || 0) })),
      ...[...new Set(walk.map(([, l]) => l))].map((l) => { const part = walk.map(([i, k], n) => [i, k, n]).filter(([, k]) => k === l), first = part[0][2]; return s('path', { class: `step ${l ? 'up' : ''}`, d: `M${(first ? [walk[first - 1][0]] : []).concat(part.map(([i]) => i)).filter((i, n, all) => !n || gap(points[i], q) < Math.min(...all.slice(0, n).map((k) => gap(points[k], q)))).map(at).join('L')}` }); }),
      s('circle', { class: 'entry', cx: X(points[index.entry][0]), cy: Y(points[index.entry][1]), r: 9 }), end && s('circle', { class: 'real', cx: X(points[real][0]), cy: Y(points[real][1]), r: 11 }), s('circle', { class: 'got', cx: X(points[end ? out.found[0] : here][0]), cy: Y(points[end ? out.found[0] : here][1]), r: 6 }));
    seeker.setAttribute('transform', `translate(${X(q[0])} ${Y(q[1])})`);
  } });
  const reads = readouts({ looks: ['Points compared', 'lead'], all: ['One by one'], ok: ['Nearest point found'] }), say = h('p', { class: 'status', role: 'status' }), tested = h('p', { class: 'status', role: 'status' }), grown = h('div');
  function tell(final = true) {
    const real = truly(points, q), ok = out.found[0] === real;
    reads.set({ looks: whole(out.looked.length), all: whole(COUNT), ok: ok ? 'yes' : 'no' });
    seeker.setAttribute('aria-label', `The search, at ${Math.round(100 * q[0])} and ${Math.round(100 * q[1])} percent. ${out.looked.length} points compared, nearest point ${ok ? 'found' : 'missed'}.`);
    say.textContent = ok ? `The walk starts at the ring and always follows the link that leads closest to the cross. It looked at ${out.looked.length} of ${COUNT} points.` : 'The walk ended at the wrong point. None of the links there led any closer, so it stopped. The circle marks the truly nearest point.';
    if (!ok && final && labMilestone('nearest:miss')) toast('A dead end', 'The walk stopped too early. That is why such a search is called approximate.');
  }
  function run() { shown = Infinity; out = find(index, q, width); map.redraw(); tell(); }
  const loop = sc.loop(map.box, () => { tick += 1; if (tick % 13) return true; shown += 1; map.redraw(); if (shown >= out.walk.length) { shown = Infinity; map.redraw(); tell(); return false; } return true; });
  const play = () => { if (reducedMotion()) { run(); return; } shown = 1; tick = 0; map.redraw(); say.textContent = 'Dark points have been compared with the cross. The walk moves on to the closest one it knows.'; loop.start(); };
  const again = () => { loop.stop(); make(); swap(tested); run(); };
  const put = (x, y) => { loop.stop(); q = [Math.min(0.99, Math.max(0.01, x)), Math.min(0.99, Math.max(0.01, y))]; run(); };
  draggable(sc, seeker, map.box, { move: (x, y) => put(X.invert(x), Y.invert(y)) });
  sc.on(seeker, 'keydown', (e) => { const d = ARROWS[e.key]; if (d) { e.preventDefault(); const k = e.shiftKey ? 0.1 : 0.02; put(q[0] + k * d[0], q[1] + k * d[1]); } });
  sc.on(map.svg, 'click', (e) => { if (seeker.contains(e.target)) return; const b = map.box.getBoundingClientRect(); put(X.invert(e.clientX - b.left), Y.invert(e.clientY - b.top)); });
  function many() {
    const r = test(index, TRIES, width); tested.textContent = `${TRIES} random searches: the nearest point was found in ${whole(100 * r.share)}% of them, with ${whole(r.looks)} comparisons on average.`;
    if (r.share >= 0.99 && r.looks <= 30 && labMilestone('nearest:cheap')) toast('Nearly free', `${whole(r.looks)} comparisons in place of ${COUNT}, and almost never wrong.`);
  }
  function grow() {
    const rows = []; swap(grown, h('p', { class: 'fine', role: 'status' }, 'Building three collections …'));
    const next = () => {
      const n = SIZES[rows.length], pts = clumps(n); rows.push([n, ...[false, true].map((l) => { const t = test(build(pts, { most, layers: l }), 200, Math.max(8, width)); return whole(t.looks); })]);
      swap(grown, h('table', { class: 'chance' }, h('caption', {}, 'Comparisons for one search, measured just now'), h('thead', {}, h('tr', {}, ['Points', 'One by one', 'One layer', 'Several'].map((t) => h('th', { scope: 'col' }, t)))), h('tbody', {}, rows.map(([a, b, c]) => h('tr', {}, h('th', { scope: 'row' }, whole(a)), [whole(a), b, c].map((t) => h('td', {}, t)))))));
      if (rows.length < SIZES.length) wait = setTimeout(next, 30);
    }; let wait = setTimeout(next, 30); sc.add(() => clearTimeout(wait));
  }
  make(); run();
  return { el: layout(h('div', { class: 'stack' }, map.box, h('p', { class: 'key' }, h('span', {}, '○ start'), h('span', { class: 'k1' }, '— jumps in the upper layers'), h('span', { class: 'k0' }, '— steps at the bottom')), h('div', { class: 'btn-row' }, button('What if there are 10,000 points?', grow, 'quiet')), grown),
    h('div', { class: 'btn-row' }, button('Watch the walk', play, 'primary'), button(`${TRIES} random searches`, many)), say, tested, reads.el,
    slider({ label: 'Links for each point', min: 2, max: 8, step: 1, value: most, format: String, oninput: (v) => { most = v; again(); } }).el, slider({ label: 'Best points kept while searching', min: 1, max: 16, step: 1, value: width, format: String, oninput: (v) => { width = v; swap(tested); loop.stop(); run(); } }).el,
    segmented({ label: 'Layers', show: true, value: 'many', options: [['one', 'One'], ['many', 'Several']], onchange: (v) => { layers = v === 'many'; again(); } }).el), destroy: sc.destroy };
}
