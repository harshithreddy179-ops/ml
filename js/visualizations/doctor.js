// Eight real training runs of the same small network, seven of them with a mistake. Read the curves, name the mistake, see the line.
import { h, s, add, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { scope, segmented, readouts, board, layout, button, linear, axes, ticks, num, rush } from './kit.js';

/** What was wrong: [name on the button, wrong line, right line, how to see it, what to do]. */
export const CASES = {
  healthy: ['Nothing is wrong', '', '', 'Both losses fall quickly, stay together and settle. The new pictures cost slightly more than the training pictures, which is normal.', 'Stop here, or look at the few mistakes that are left.'],
  hot: ['Learning rate too high', 'SGD(model.parameters(), lr=1.2, momentum=0.9)', 'SGD(model.parameters(), lr=0.05, momentum=0.9)', 'The loss jumps up and down and never settles. Every step overshoots the valley.', 'Divide the learning rate by ten and try again.'],
  cold: ['Learning rate too low', 'SGD(model.parameters(), lr=0.0002, momentum=0.9)', 'SGD(model.parameters(), lr=0.05, momentum=0.9)', 'The loss does fall, but almost in a straight line and very slowly. After 30 rounds it has hardly left the start, which is about 2.3 = ln 10: pure guessing between ten digits.', 'Multiply the learning rate by ten, more than once if needed.'],
  nozero: ['Old gradients were never cleared', 'loss.backward(); optimizer.step()', 'optimizer.zero_grad(); loss.backward(); optimizer.step()', 'The loss explodes, although the learning rate is the healthy one. PyTorch adds every new gradient to the old ones until you clear them, so the steps grow and grow.', 'Clear the gradients before every backward pass.'],
  overfit: ['Too little data: it memorised', 'train on 80 pictures', 'train on 1,347 pictures', 'The training loss goes to almost zero, while the loss on new pictures stops falling early and then slowly rises. The gap between the two lines is the memorising.', 'Collect more data or vary what you have, use weight decay or dropout, or stop when the second line starts to rise.'],
  mixed: ['Labels no longer belong to the pictures', 'X = X[shuffle_1]; y = y[shuffle_2]', 'X = X[order]; y = y[order]', 'New pictures get worse while the training loss sinks a little: the network can only learn mixed-up pairs by heart. The share of right answers stays at 10%, the same as blind guessing.', 'Look at a few pictures together with their labels before you train anything.'],
  twice: ['Softmax applied twice', 'cross_entropy(model(x).softmax(1), y)', 'cross_entropy(model(x), y)', 'Many answers are right, yet the loss stops near 1.5. PyTorch’s cross_entropy applies softmax itself. Fed with numbers between 0 and 1, it can never go below 1.46.', 'Hand the raw scores (logits) to the loss, and use softmax only to show chances to people.'],
  small: ['Network too small', 'Linear(64, 2), ReLU(), Linear(2, 10)', 'Linear(64, 64), ReLU(), Linear(64, 10)', 'Both losses fall, then level off together at a high value. There is no gap, so it is not memorising: two hidden neurons cannot carry enough about 64 pixels.', 'Give it more neurons or layers before you touch anything else.'],
};
const ORDER = ['hot', 'overfit', 'cold', 'twice', 'small', 'nozero', 'mixed', 'healthy'], CHOICES = ['healthy', 'hot', 'cold', 'small', 'overfit', 'nozero', 'twice', 'mixed'];

export default async function doctor({ patient = 0 } = {}) {
  const { patients } = await (await fetch('assets/data/patients.json')).json(), sc = scope(), solved = new Set(); let at = patient, upto = 30, ghost = false, tries = 0;
  const id = () => ORDER[at], now = () => patients[id()];
  const chart = board(sc, { label: 'Loss after every round of training', height: 320, role: 'img', draw(layer, w, hgt) {
    const p = now(), all = [...p.train, ...p.val].filter((v) => v !== null), top = Math.max(2.6, ...all) * 1.05, pad = { l: 46, r: 12, t: 26, b: 42 }, x = linear(1, 30, pad.l, w - pad.r), y = linear(0, top, hgt - pad.b, pad.t);
    const line = (list, cls) => s('path', { class: cls, d: list.slice(0, upto).map((v, i) => (v === null ? '' : `${i && list[i - 1] !== null ? 'L' : 'M'}${x(i + 1).toFixed(1)} ${y(v).toFixed(1)}`)).join('') });
    add(layer, [axes({ x, y, w, hgt, pad, xTicks: [1, 10, 20, 30], yTicks: ticks(0, top, 4), xLabel: 'Rounds through the data (epochs)', yLabel: 'Loss' }), ghost && id() !== 'healthy' && [line(patients.healthy.train, 'line-ghost'), line(patients.healthy.val, 'line-ghost amber')], line(p.train, 'line-a'), line(p.val, 'line-b')]);
  } });
  const reads = readouts({ right: ['New pictures read correctly', 'lead'], train: ['Training loss'], val: ['Loss on new pictures'] }), say = h('p', { class: 'status', role: 'status' }), choices = h('div', { class: 'choices', role: 'group', 'aria-label': 'What is wrong?' }), after = h('div', { class: 'stack' }), wards = h('div');
  const show = (v) => (v === null ? 'too large' : num(v, v >= 100 ? 0 : 2));
  function draw() { const p = now(), e = Math.max(0, upto - 1); chart.redraw(); reads.set({ right: `${Math.round(p.right[e] * 100)}%`, train: show(p.train[e]), val: show(p.val[e]) }); }
  let slow = 0;
  const runner = sc.loop(chart.box, () => { slow += 1; if (slow % 4) return true; upto += 1; draw(); return upto < 30; });
  function play() { upto = 1; slow = 0; draw(); if (rush(() => { upto += 1; return upto < 30; }, 30)) { upto = 30; draw(); } else runner.start(); }
  function answer(k) {
    tries += 1; const right = k === id(), c = CASES[id()];
    for (const b of choices.children) if (b.dataset.id === k) b.classList.add(right ? 'right' : 'wrong');
    if (!right) { say.textContent = `Not “${CASES[k][0].toLowerCase()}”. ${k === 'healthy' ? 'Compare the last loss with 2.3, the loss of blind guessing.' : id() === 'healthy' ? 'Is anything really wrong here?' : hint(k)}`; return; }
    solved.add(id()); ghost = true; draw(); say.textContent = `Right${tries === 1 ? ', at the first try' : ''}. ${c[3]}`;
    for (const b of choices.children) { b.disabled = true; b.hidden = b.dataset.id !== k; }
    swap(after, c[1] && h('div', { class: 'fix' }, h('p', {}, h('b', {}, 'Wrong'), h('code', {}, c[1])), h('p', {}, h('b', {}, 'Right'), h('code', {}, c[2]))), h('p', {}, `What to do: ${c[4]}`), solved.size < ORDER.length && h('div', { class: 'btn-row' }, button('Next patient', () => { at = ORDER.findIndex((q, i) => !solved.has(q) && i !== at); open(); }, 'primary')));
    ward(); if (solved.size === ORDER.length && labMilestone('doctor:all')) toast('Training doctor', 'You recognised all eight runs from their curves.');
  }
  const hint = (k) => ({ hot: 'With a rate that is too high, the training loss itself would jump up and down.', cold: 'With a rate that is too low, the loss would still be on its way down, almost in a straight line.', small: 'A network that is too small would level off high with both lines together.', overfit: 'Memorising shows as a gap: the training loss near zero, the other line far above it.', nozero: 'Uncleared gradients would make the loss explode into the hundreds.', twice: 'With softmax applied twice, most answers would be right while the loss gets stuck near 1.5.', mixed: 'With mixed-up labels, only 10% of new pictures would be read correctly.' })[k] || '';
  const ward = () => swap(wards, segmented({ label: 'Patient', show: true, options: ORDER.map((q, i) => [String(i), solved.has(q) ? `${i + 1} ✓` : String(i + 1)]), value: String(at), onchange: (v) => { at = Number(v); open(); } }).el);
  function open() {
    tries = 0; ghost = solved.has(id()); ward(); swap(after); say.textContent = 'What is wrong with this training? Look at the height, the shape and the gap between the lines.';
    swap(choices, CHOICES.map((k) => h('button', { type: 'button', class: 'choice', 'data-id': k, onclick: () => answer(k) }, CASES[k][0]))); play();
  }
  open();
  return { el: layout([wards, chart.box, h('p', { class: 'key' }, h('span', { class: 'k0' }, '— on the training pictures'), h('span', { class: 'k1' }, '— on 450 new pictures'), h('span', {}, 'Pale: the healthy run, shown after your answer')), h('div', { class: 'btn-row' }, button('Watch it again', play))], reads.el, say, choices, after), destroy: sc.destroy };
}
