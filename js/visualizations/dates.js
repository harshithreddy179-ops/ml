// A translator small enough to read: it turns written dates into 2026-12-22, one character at a time, and shows where it looks.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { translator } from '../algorithms/translator.js';
import { unpackBytes } from '../algorithms/images.js';
import { scope, layout, button } from './kit.js';

const TRY = ['22 December 2026', 'Dec 22, 2026', 'tuesday, 3rd march 1999', '7/8/1987', 'may 5, 2031', 'christmas 2026'];

export default async function dates({ text = TRY[1] } = {}) {
  const file = await (await fetch('assets/data/dates.json')).json(), translate = translator(file, unpackBytes), sc = scope(), covered = new Set(); let line = text, at = 5, run, moving = 0;
  const input = h('input', { type: 'text', class: 'word-input', value: line, maxlength: file.long, autocomplete: 'off', spellcheck: 'false', oninput: () => { line = input.value; covered.clear(); stop(); work(); } });
  const source = h('div', { class: 'letters', role: 'group', 'aria-label': 'What it reads. Press a letter to cover it.' }), target = h('div', { class: 'letters out', role: 'group', 'aria-label': 'What it writes. Press a character to see where it looked.' }), map = h('div', { class: 'look-map' }), say = h('p', { class: 'status', role: 'status' });
  const spot = (i) => { if (i >= line.length) return 'the empty end'; if (line[i] !== ' ') return `“${line[i]}”`; const before = line.slice(0, i).trim().split(' ').pop(); return before ? `the space after “${before}”` : 'a space'; };
  function work() { run = translate(line, covered); draw(); }
  function draw() {
    const looks = run.looks[at], most = Math.max(...looks), n = Math.max(1, line.length), best = looks.indexOf(most);
    if (source.children.length !== n) swap(source, Array.from({ length: n }, (_, i) => h('button', { type: 'button', onclick: () => { if (line[i] === ' ') { say.textContent = `A space is empty already. The note taken there also carries the letters before and after it, because the text was read in both directions. Cover the letters instead.`; return; } covered.has(i) ? covered.delete(i) : covered.add(i); stop(); work(); if (covered.size && run.answer !== translate(line).answer && labMilestone('dates:cover')) toast('Proof by hiding', 'You covered the letters it looked at, and the answer changed.'); } })));
    [...source.children].forEach((b, i) => { const hidden = covered.has(i), share = looks[i]; b.textContent = hidden ? '■' : line[i] === ' ' || !line[i] ? '·' : line[i]; b.style.setProperty('--share', `${Math.round(100 * (share / most) ** 0.7)}%`); b.setAttribute('aria-pressed', String(hidden)); b.setAttribute('aria-label', `${line[i] === ' ' ? 'space' : line[i]}, ${Math.round(share * 100)}% of the attention${hidden ? ', covered' : ''}`); });
    swap(target, [...run.answer].map((c, k) => h('button', { type: 'button', 'aria-pressed': String(k === at), class: run.sure[k] < 0.6 ? 'unsure' : '', 'aria-label': `${c}, ${Math.round(run.sure[k] * 100)}% sure`, onclick: () => { stop(); at = k; draw(); target.children[k].focus(); } }, c)));
    swap(map, run.looks.map((row, k) => { const top = Math.max(...row); return h('div', { class: `look-row ${k === at ? 'now' : ''}` }, h('b', { class: 'mono' }, run.answer[k]), Array.from({ length: n }, (_, i) => h('i', { style: { background: `color-mix(in srgb, var(--amber) ${Math.round(100 * (row[i] / top) ** 0.8)}%, var(--sheet))` } }))); }));
    map.style.setProperty('--n', n); const low = run.sure.map((v, k) => [v, run.answer[k]]).filter(([v]) => v < 0.9).length;
    say.textContent = moving ? `Writing “${run.answer[at]}”: it looks most at ${spot(best)}.` : /christmas|today|tomorrow|now/i.test(line) ? 'It has never seen this word, and it does not say so. It writes a real-looking date anyway. A model like this has no way to answer “I do not know”.' : covered.size ? `Covered. It still answers ${run.answer}, but ${low ? `it is unsure about ${low} of the 10 characters.` : 'as surely as before: these letters were not needed.'}` : `For the “${run.answer[at]}” it looked most at ${spot(best)} (${Math.round(100 * most)}%). ${line[best] === ' ' ? 'The note taken there already holds the whole word, because the text was read letter by letter.' : 'Press another character, or cover a letter above.'}`;
  }
  let wait = 0; const runner = sc.loop(source, () => { wait += 1; if (wait % 38) return true; if (moving >= 10) { stop(); draw(); return false; } at = moving; moving += 1; draw(); return true; });
  function stop() { runner.stop(); moving = 0; play.textContent = 'Watch it write'; }
  const play = button('Watch it write', () => { if (runner.running) { stop(); draw(); return; } moving = 1; at = 0; wait = 0; play.textContent = 'Stop'; draw(); runner.start(); }, 'primary');
  work();
  return { el: layout([h('label', { class: 'word-field' }, h('span', {}, 'Write a date in English'), input), h('p', { class: 'pixel-name spaced' }, 'It reads'), source, h('p', { class: 'pixel-name spaced' }, 'It writes'), target, h('p', { class: 'pixel-name spaced' }, 'Where it looks: one row for each character it writes'), h('div', { class: 'look-scroll' }, map)],
    say, h('div', { class: 'btn-row' }, play, button('Uncover', () => { covered.clear(); stop(); work(); })), h('p', { class: 'lab-name' }, 'Try these'), h('div', { class: 'btn-row' }, TRY.map((q) => button(q, () => { line = input.value = q; covered.clear(); stop(); at = 5; work(); }, 'quiet'))), h('p', { class: 'fine' }, `${file.size.toLocaleString('en-US')} numbers. On ${file.tested.toLocaleString('en-US')} new dates it was right in ${(100 * file.accuracy).toFixed(2)}% of cases. Dates with slashes are read as day/month/year.`)), destroy: sc.destroy };
}
