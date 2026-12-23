// A short, invented paper with seven weak spots. Read it like a reviewer.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { layout, button, readouts } from './kit.js';

/** Sentences of the paper. The second entry tells what is wrong, the third what a careful paper would do. */
const PAPER = [
  ['Abstract', [['We present WAVE-NET-Q, a new network that recognises tired drivers from the movement of the steering wheel.'], ['It reaches 97.3% accuracy and solves the problem of tired driving.', 'It claims far more than was measured. 97.3% on one data set does not solve anything on the road.', 'Say what was shown: a better score on one data set, under these conditions.']]],
  ['Data', [['We recorded 24 drivers in a simulator, for two hours each, and cut the recordings into 48,000 pieces of ten seconds.'], ['The pieces were mixed and split at random into 80% for training and 20% for testing.', 'Pieces of the same driver are in both parts. The network can recognise the person in place of the tiredness.', 'Split by driver: people in the test must be new to the network.'], ['About 95% of the pieces show a driver who is awake.']]],
  ['Method', [['The network has six layers and reads 40 signals.'], ['We tried 60 settings and report the one that was best on the test data.', 'The test data chose the winner. Among 60 attempts, one is always lucky, so the number is too high.', 'Choose on a separate validation part, and open the test data once.']]],
  ['Results', [['Our network reaches 97.3%. A support vector machine with standard settings reaches 88.1%.', 'The rival was not adjusted at all, while the new method got 60 attempts. This compares effort, not ideas.', 'Give both methods the same number of attempts.'], ['A program that always says “awake” would reach 95.0%, so our gain is large.', 'The honest comparison is 97.3 with 95.0. With so few tired pieces, accuracy hides whether tired drivers are found at all.', 'Report how many tired drivers are found, and how many false alarms there are.'], ['All numbers come from one training run.', 'With another random start, the number may be higher or lower. One run cannot show that.', 'Train several times, and report the mean and the spread.']]],
  ['Why it works', [['We added three ideas at the same time: a new layer, more data and a longer training. The new layer is the reason for the success.', 'Three things were changed at once. Nobody can know which one helped.', 'An ablation study: remove each part alone, and measure again.'], ['The simulator has no other cars.'], ['We thank the 24 volunteers.']]],
];
const FLAWS = PAPER.flatMap(([, list]) => list).filter((x) => x[1]);
export default function paper() {
  const found = new Set(), calm = new Set(); let shown = null, gaveUp = false; const page = h('article', { class: 'mini-paper' }), say = h('p', { class: 'status', role: 'status' }), reads = readouts({ found: ['Weak spots found', 'lead'], calm: ['Harmless sentences marked'] }), card = h('div', { class: 'stack' });
  function draw() {
    swap(page, h('p', { class: 'fine' }, 'Invented for this laboratory'), h('h3', {}, 'WAVE-NET-Q: Solving tired driving with deep learning'), PAPER.map(([title, list]) => h('section', {}, h('h4', {}, title), h('p', {}, list.map((x) => { const on = found.has(x) || (gaveUp && x[1]); return [h('span', { class: `claim ${on ? 'weak' : calm.has(x) ? 'calm' : ''} ${shown === x ? 'open' : ''}`, role: 'button', tabindex: 0, 'aria-pressed': String(found.has(x) || calm.has(x)), onclick: () => pick(x), onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(x); } } }, x[0]), ' ']; })))));
    swap(card, shown && h('div', { class: 'reply' }, h('p', { class: `judged ${shown[1] ? 'good' : ''}` }, shown[1] ? 'A weak spot' : 'Nothing wrong here'), h('p', {}, shown[1] || 'This sentence only describes what was done, openly. Good papers name their limits, too.'), shown[2] && h('p', {}, h('b', {}, 'Better: '), shown[2])));
    reads.set({ found: `${found.size} of ${FLAWS.length}`, calm: String(calm.size) }); if (!shown) say.textContent = 'Press every sentence that you would not accept.';
  }
  function pick(x) {
    const at = [...page.querySelectorAll('.claim')].findIndex((e) => e.textContent === x[0]); shown = x; if (x[1]) found.add(x); else calm.add(x); draw(); page.querySelectorAll('.claim')[at]?.focus({ preventScroll: true });
    say.textContent = found.size === FLAWS.length ? 'All of them. A paper with one or two of these is normal. That is why you read it, and not only its abstract.' : x[1] ? `${FLAWS.length - found.size} more to find.` : 'Look for numbers, for comparisons, and for words such as “solves” and “the reason”.';
    if (found.size === FLAWS.length && !gaveUp && labMilestone('paper:all')) toast('A careful reader', `All ${FLAWS.length} weak spots found.`); if (found.size === FLAWS.length && calm.size === 0 && !gaveUp && labMilestone('paper:clean')) toast('No false alarm', 'Every weak spot, and not a single harmless sentence.');
  }
  draw();
  return { el: layout(page, say, reads.el, card, h('div', { class: 'btn-row' }, button('Show me the rest', () => { gaveUp = true; draw(); say.textContent = 'All weak spots are marked. Press them to read why.'; }), button('Start again', () => { found.clear(); calm.clear(); shown = null; gaveUp = false; draw(); }, 'quiet'))), destroy() {} };
}
