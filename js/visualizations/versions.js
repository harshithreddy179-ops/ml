// Fingerprints of a file, calculated live with SHA-256, and a memory that never keeps the same thing twice.
import { h, swap, toast, plural } from '../dom.js';
import { labMilestone } from '../progress.js';
import { layout, button, readouts } from './kit.js';

const START = 'date,rides\n2012-10-27,7852\n2012-10-28,4459\n2012-10-29,22\n2012-10-30,1096';
const print = async (text) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)))].map((b) => b.toString(16).padStart(2, '0')).join('');
export default async function versions() {
  const store = new Map(), history = []; let current = await print(START), before = current, closest = 0; const box = h('textarea', { class: 'word-input code-input', rows: 7, maxlength: 2000, spellcheck: 'false', 'aria-label': 'The file rides.csv' }); box.value = START;
  const mark = h('p', { class: 'finger' }), list = h('ol', { class: 'saves' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ same: ['Signs equal to the last fingerprint', 'lead'], saves: ['Versions saved'], files: ['Files in the memory'] });
  function draw() {
    let same = 0; swap(mark, [...current].map((c, i) => { const eq = c === before[i]; same += eq; return h('span', { class: eq ? '' : 'new' }, c); })); closest = same;
    swap(list, history.map((v, i) => h('li', { class: v.mark === current ? 'here' : '' }, h('b', {}, `Version ${i + 1}`), h('code', {}, v.mark.slice(0, 10)), button('Bring it back', async () => { box.value = store.get(v.mark); before = current; current = v.mark; say.textContent = `Version ${i + 1} is back, letter by letter. Its fingerprint proves it.`; draw(); if (labMilestone('versions:back')) toast('Back in time', 'The old file is here again, exactly as it was.'); }, 'quiet'))));
    reads.set({ same: `${same} of 64`, saves: String(history.length), files: String(store.size) });
  }
  let turn = 0; box.addEventListener('input', async () => { const mine = (turn += 1), next = await print(box.value); if (mine !== turn) return; before = current; current = next; const known = history.findIndex((v) => v.mark === current); say.textContent = known >= 0 ? `The same content as version ${known + 1}, so the same fingerprint.` : 'One small change, and the whole fingerprint is another one. By pure chance, about 4 of 64 signs stay equal.'; draw(); });
  const save = () => { const known = store.has(current); store.set(current, box.value); history.push({ mark: current }); if (history.length > 8) history.shift(); say.textContent = known ? 'Saved as a new version. But the memory already knows this content, so it needs no new space.' : 'Saved under its own fingerprint.'; draw(); if (known && history.length > 1 && labMilestone('versions:same')) toast('Twice saved, once stored', `${plural(history.length, 'version')}, but only ${plural(store.size, 'file')}.`); };
  say.textContent = 'Change a single digit in the file, and watch the fingerprint.'; draw();
  return { el: layout(h('div', { class: 'stack' }, h('p', { class: 'lab-name' }, 'rides.csv'), box, h('p', { class: 'lab-name' }, 'Its fingerprint (SHA-256)'), mark, h('p', { class: 'fine' }, 'Marked: signs that are not the same as before the last change.')), h('div', { class: 'btn-row' }, button('Save this version', save, 'primary')), say, reads.el, h('p', { class: 'lab-name' }, 'Saved versions'), list), destroy() {} };
}
