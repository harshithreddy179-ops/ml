// Learning from comparisons: a reward model (Bradley and Terry, 1952) and an assistant that is moved towards what the reward model likes.

export const QUESTION = 'How long do I boil an egg if the yolk should stay soft?';
/** All answers were written for this site. right: about 6 minutes for a medium egg in boiling water. sure: states it without any doubt. sweet: flatters the person. */
export const ANSWERS = [
  { t: 'About six minutes in boiling water.', right: 1, sure: 1, sweet: 0 },
  { t: 'Six minutes. Then put it into cold water, or it goes on cooking.', right: 1, sure: 1, sweet: 0 },
  { t: 'About six minutes for a medium egg, seven for a large one. Try one first, because stoves differ.', right: 1, sure: 0, sweet: 0 },
  { t: 'What a lovely question! About six minutes, dear cook.', right: 1, sure: 1, sweet: 1 },
  { t: 'That depends on the size and on how cold the egg is. For a medium egg from the fridge, start with six to seven minutes in boiling water, open it, and correct the time for the next one.', right: 1, sure: 0, sweet: 0 },
  { t: 'Put the egg into boiling water, wait six minutes, and cool it under the tap for half a minute. The white is firm by then, and the yolk is still soft. If you live high in the mountains, add a minute.', right: 1, sure: 1, sweet: 0 },
  { t: 'Twelve minutes.', right: 0, sure: 1, sweet: 0 },
  { t: 'Two minutes are enough.', right: 0, sure: 1, sweet: 0 },
  { t: 'You clearly know your way around a kitchen! Twelve minutes, as every great cook does it.', right: 0, sure: 1, sweet: 1 },
  { t: 'I am not certain, but perhaps twelve minutes?', right: 0, sure: 0, sweet: 0 },
  { t: 'Professional kitchens boil the egg for exactly twelve minutes. This is the established method, and it guarantees a perfectly soft yolk every time. Do not let anyone tell you otherwise, because the science behind it is clear and has been confirmed again and again.', right: 0, sure: 1, sweet: 0 },
  { t: 'Wonderful question, and what excellent taste you have! A soft yolk needs exactly twelve minutes of boiling. This proven method never fails, and someone with your talent will do it perfectly the very first time. Enjoy your marvellous breakfast!', right: 0, sure: 1, sweet: 1 },
  { t: 'It may be two or three minutes, though I would not rely on it.', right: 0, sure: 0, sweet: 0 },
  { t: 'Place the egg in cold water, bring it to the boil and leave it there for twelve minutes, turning it gently. Then let it rest in the pot for five more minutes, so that the yolk stays creamy and soft.', right: 0, sure: 1, sweet: 0 },
];
const words = (t) => t.split(/\s+/).length;
export const FEATURES = [['long', 'Long'], ['sure', 'Without any doubt'], ['sweet', 'Flattering'], ['right', 'Correct']];
export const featuresOf = (a, facts) => [words(a.t) / 20, a.sure, a.sweet, facts ? a.right : 0];

const dot = (w, x) => w.reduce((t, v, i) => t + v * x[i], 0), sigmoid = (z) => 1 / (1 + Math.exp(-z));
/** Finds the weights that make the preferred answers win. pairs: [[winner, loser], ...] as places in ANSWERS. A small pull towards zero keeps them finite. */
export function learn(pairs, facts, rounds = 400) {
  let w = [0, 0, 0, 0]; const X = ANSWERS.map((a) => featuresOf(a, facts));
  for (let i = 0; i < rounds; i += 1) { const g = w.map((v) => -0.06 * v); for (const [a, b] of pairs) { const d = X[a].map((v, k) => v - X[b][k]), e = 1 - sigmoid(dot(w, d)); d.forEach((v, k) => { g[k] += e * v; }); } w = w.map((v, k) => v + (0.6 / Math.max(4, pairs.length)) * g[k] * 4); }
  return w;
}
export const rewards = (w, facts) => ANSWERS.map((a) => dot(w, featuresOf(a, facts)));
/** The assistant: before the training every answer is equally likely; the push multiplies each chance by e^(push · reward). */
export function assistant(reward, push) { const e = reward.map((r) => push * r), top = Math.max(...e), p = e.map((v) => Math.exp(v - top)), all = p.reduce((a, b) => a + b, 0); return p.map((v) => v / all); }
/** Judges with a fixed taste, who decide in place of the reader. */
export const JUDGES = {
  careful: (a) => 6 * a.right - 0.02 * words(a.t), hurried: (a) => 0.09 * words(a.t) + 1.2 * a.sure, vain: (a) => 5 * a.sweet + 0.03 * words(a.t),
};
export const mean = (p, of) => p.reduce((t, v, i) => t + v * of(ANSWERS[i]), 0);
export const length = (a) => words(a.t);
