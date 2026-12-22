// The model's real test results, recomputed in the browser from the 450 held-out digits.
import { h, plural } from '../dom.js';
import { reader, loadReader } from '../reader.js';
import { predict } from '../algorithms/digits.js';
import { scope, slider, readouts } from './kit.js';
import { inkShape } from './boundary.js';

export default async function results() {
  await loadReader();
  const sc = scope();
  let rows = [], cell = [8, 1], limit = 0.5, stale = null;
  const headline = h('h2'), intro = h('p');
  const table = h('table', { class: 'matrix' });
  const samples = h('div', { class: 'samples', 'aria-live': 'polite' });
  const strip = h('div', { class: 'strip' });
  const reads = readouts({ answered: ['Answers by itself', 'lead'], right: ['Right when it answers'], passed: ['Passes to a person'], caught: ['Mistakes it avoids'] });
  const dial = slider({ label: 'Answer only when at least this sure', min: 0.1, max: 0.99, step: 0.01, value: limit, format: (v) => `${Math.round(v * 100)}%`, oninput: (v) => { limit = v; drawLimit(); } });
  const el = h('div', { class: 'results' }, h('header', { class: 'band-head' }, headline, intro),
    h('div', { class: 'res-grid' },
      h('section', {}, h('h3', {}, 'Where it goes wrong'), h('p', {}, 'Rows are what was written, columns are what it said. Choose any square to see the handwriting inside.'), h('div', { class: 'matrix-wrap' }, table)),
      h('section', { class: 'res-samples' }, samples)),
    h('section', { class: 'res-limit' }, h('div', {}, h('h3', {}, 'Let it say “I am not sure”'), h('p', {}, 'A model that hands over its doubtful cases can be more useful than one that always answers. Move the limit and weigh the two.'), dial.el, reads.el), strip));

  const canvasFor = (r, size) => { const c = inkShape(reader.images[r.i], '#0c1430', 96); c.style.width = c.style.height = `${size}px`; return c; };
  function compute() { rows = reader.images.map((x, i) => { const p = predict(reader.model, x); return { i, truth: reader.labels[i], digit: p.digit, sure: p.confidence }; }); }

  function drawHead() {
    const wrong = rows.filter((r) => r.digit !== r.truth).length;
    headline.textContent = `It misread ${wrong} of ${rows.length} digits it had never seen`;
    intro.textContent = reader.taught
      ? 'These numbers include what you just taught it. Undo your corrections above to get the original back.'
      : `That is ${((1 - wrong / rows.length) * 100).toFixed(1)}% right. On the ${reader.facts.trained.toLocaleString('en-US')} digits it learned from, it scores ${(reader.facts.train * 100).toFixed(1)}%. The same 13 people wrote both sets, so expect it to do worse on yours.`;
  }
  function drawMatrix() {
    const count = Array.from({ length: 10 }, () => Array(10).fill(0));
    rows.forEach((r) => { count[r.truth][r.digit] += 1; });
    if (!count[cell[0]][cell[1]]) { const slip = rows.find((r) => r.digit !== r.truth); cell = slip ? [slip.truth, slip.digit] : [0, 0]; }
    table.replaceChildren(h('caption', { class: 'sr' }, 'Confusion matrix: written digit against predicted digit'),
      h('thead', {}, h('tr', {}, h('td'), Array.from({ length: 10 }, (_, d) => h('th', { scope: 'col' }, d)))),
      h('tbody', {}, count.map((line, t) => h('tr', {}, h('th', { scope: 'row' }, t), line.map((n, d) => h('td', {}, n > 0 && h('button', { type: 'button', class: t === d ? 'ok' : 'slip', 'aria-pressed': String(cell[0] === t && cell[1] === d), 'aria-label': `Written ${t}, read as ${d}: ${n}`, style: { '--n': (n / 45).toFixed(3) }, onclick: () => pick(t, d), onpointerenter: (e) => { if (e.pointerType === 'mouse') pick(t, d); } }, n)))))));
  }
  function pick(t, d) {
    if (cell[0] === t && cell[1] === d) return;
    cell = [t, d];
    table.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.getAttribute('aria-label').startsWith(`Written ${t}, read as ${d}:`))));
    drawSamples();
  }
  function drawSamples() {
    const [t, d] = cell, list = rows.filter((r) => r.truth === t && r.digit === d).sort((a, b) => a.sure - b.sure);
    samples.replaceChildren(h('h3', {}, t === d ? `Read correctly as ${d}: ${list.length}` : `Written as ${t}, read as ${d}: ${list.length}`),
      h('p', {}, t === d ? 'Least certain first. Look at how much one digit can vary.' : 'Would you have got these right?'),
      h('ul', {}, list.slice(0, 24).map((r) => h('li', {}, canvasFor(r, list.length < 4 ? 104 : list.length < 7 ? 84 : 52), h('span', { class: 'num' }, `${Math.round(r.sure * 100)}%`)))));
  }
  function drawLimit() {
    const kept = rows.filter((r) => r.sure >= limit), wrong = rows.filter((r) => r.digit !== r.truth), right = kept.filter((r) => r.digit === r.truth).length;
    const caught = wrong.filter((r) => r.sure < limit).length;
    reads.set({ answered: `${kept.length} of ${rows.length}`, right: kept.length ? `${((right / kept.length) * 100).toFixed(1)}%` : '–', passed: String(rows.length - kept.length), caught: `${caught} of ${wrong.length}` });
    strip.style.setProperty('--limit', limit);
    strip.querySelectorAll('[data-sure]').forEach((n) => n.classList.toggle('held', Number(n.dataset.sure) < limit));
  }
  function drawStrip() {
    const wrong = rows.filter((r) => r.digit !== r.truth).sort((a, b) => a.sure - b.sure);
    const lanes = [];
    strip.replaceChildren(h('p', { class: 'strip-title' }, `Its ${plural(wrong.length, 'mistake')}, placed by how sure it was`),
      h('div', { class: 'strip-field' }, h('i', { class: 'strip-line' }), wrong.map((r) => { let lane = 0; while (lanes[lane] !== undefined && r.sure - lanes[lane] < 0.115) lane += 1; lanes[lane] = r.sure; return h('span', { class: 'slip-img', 'data-sure': r.sure, style: { left: `${r.sure * 100}%`, bottom: `${lane * 62 + 6}px` }, title: `Written ${r.truth}, read as ${r.digit}, ${Math.round(r.sure * 100)}% sure` }, canvasFor(r, 38), h('small', {}, `${r.truth}→${r.digit}`)); })),
      h('div', { class: 'strip-axis', 'aria-hidden': 'true' }, [0, 25, 50, 75, 100].map((v) => h('span', { style: { left: `${v}%` } }, `${v}%`))));
    strip.querySelector('.strip-field').style.height = `${Math.max(3, lanes.length) * 62 + 14}px`;
  }
  function draw() { compute(); drawHead(); drawMatrix(); drawSamples(); drawStrip(); drawLimit(); }
  sc.add(reader.listen((patch) => { if ('model' in patch) { clearTimeout(stale); stale = setTimeout(draw, 250); } }));
  sc.add(() => clearTimeout(stale));
  draw();
  return { el, destroy: sc.destroy };
}
