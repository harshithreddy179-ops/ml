// Six model files from strangers. Look inside before you load one.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { layout, button, readouts } from './kit.js';

const NOTE = { 'sklearn.linear_model._ridge.Ridge': 'a regression from scikit-learn', 'numpy._core.multiarray._reconstruct': 'an empty table for numbers', 'numpy.ndarray': 'the type of the table', 'numpy.dtype': 'the kind of the numbers', 'numpy._core.multiarray.scalar': 'a single number', 'posix.system': 'runs any command on your computer', 'builtins.eval': 'runs any Python code' };

export default async function parcel() {
  const seen = await fetch('assets/data/parcels.json').then((r) => r.json());
  const FILES = [
    { id: 'ridge', name: 'bikes.pkl', from: 'You saved it yourself yesterday, on this computer', safe: true, why: 'It is a pickle, but it is yours, and it only fetches parts of scikit-learn and NumPy.' },
    { id: 'shell', name: 'bikes-better.pkl', from: 'A forum: “20% more accurate, just load it”', safe: false, why: 'The numbers of the model are really in there. But while it is being loaded, it also runs a command on your computer. The model would even work afterwards, and you would notice nothing.' },
    { id: 'json', name: 'bikes.json', from: 'A stranger sends it by mail', safe: true, text: '{"start": 4021.5, "weights": [131.2, -24.6, -38.0]}', why: 'JSON can only hold texts, numbers and lists. Reading it runs nothing. The model may still be bad, so test it.' },
    { id: 'code', name: 'weights.pkl', from: 'A repository with many stars', safe: false, why: 'Stars do not make a file safe. This one runs code while it is being loaded, hidden behind the name “weights”.' },
    { id: 'numbers', name: 'numbers.pkl', from: 'A stranger sends it by mail', safe: true, why: 'This pickle fetches nothing and calls nothing. It holds only numbers. You know that only because you looked inside. By its name alone, you would have to refuse it.' },
    { id: 'tensors', name: 'big-model.safetensors', from: 'A public model page', safe: true, text: '{"layer1.weight": {"dtype": "F32", "shape": [768, 768], …}}\nafter that: only numbers', why: 'The format was made for exactly this purpose: names, shapes and numbers, and no way to call anything.' },
  ];
  let at = 0; const answers = new Map(), opened = new Set();
  const list = h('ol', { class: 'attacks' }), inside = h('div', { class: 'stack' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ right: ['Decided well', 'lead'], left: ['Files left'] }), row = h('div', { class: 'btn-row' });
  function draw() {
    const f = FILES[at], told = answers.get(f.id), open = opened.has(f.id);
    swap(list, FILES.map((x, i) => { const a = answers.get(x.id), good = a !== undefined && a === x.safe; return h('li', {}, h('button', { type: 'button', class: a === undefined ? '' : good ? 'ok' : 'no', 'aria-pressed': String(i === at), onclick: () => { at = i; draw(); } }, h('span', {}, h('code', {}, x.name), h('small', { class: 'from' }, x.from)), a !== undefined && h('b', {}, good ? 'right' : 'wrong'))); }));
    swap(inside, h('p', { class: 'pixel-name' }, `Inside ${f.name}`), !open ? h('p', {}, 'Closed. Its name and its sender are all that you know.')
      : f.text ? h('pre', { class: 'code-box' }, f.text) : seen[f.id].length ? h('ol', { class: 'parcel-steps' }, seen[f.id].filter(([what]) => what === 'takes').map(([, name]) => h('li', { class: /system|eval/.test(name) ? 'danger' : '' }, h('code', {}, name), h('span', {}, NOTE[name] || '')))) : h('p', {}, 'Nothing is fetched, nothing is called: only a small table with numbers.'),
      open && !f.text && h('p', { class: 'fine' }, 'Read with Python’s pickletools, without loading the file.'));
    swap(row, !open && button('Look inside', () => { opened.add(f.id); draw(); }, 'primary'), told === undefined && [button('Load it', () => decide(true)), button('Refuse it', () => decide(false))], told !== undefined && at < FILES.length - 1 && button('Next file', () => { at += 1; draw(); }, 'primary'));
    const good = FILES.filter((x) => answers.get(x.id) === x.safe).length; reads.set({ right: answers.size ? `${good} of ${answers.size}` : '–', left: String(FILES.length - answers.size) });
    say.textContent = told === undefined ? (open ? 'Would you load this file?' : 'Decide, or look inside first. Looking runs nothing.') : `${told === f.safe ? 'Right.' : f.safe ? 'Too careful this time.' : 'That was dangerous.'} ${f.why}`; say.className = `status ${told === undefined ? '' : told === f.safe ? 'good' : 'bad'}`;
  }
  function decide(load) {
    const f = FILES[at]; answers.set(f.id, load); opened.add(f.id); draw();
    if (answers.size === FILES.length && FILES.every((x) => answers.get(x.id) === x.safe) && labMilestone('parcel:all')) toast('Nothing gets past you', 'All six files decided well.');
  }
  draw();
  return { el: layout(h('div', { class: 'stack' }, h('p', { class: 'lab-name' }, 'Six files that call themselves a model'), list, inside), row, say, reads.el, button('Start again', () => { answers.clear(); opened.clear(); at = 0; draw(); }, 'quiet')), destroy() {} };
}
