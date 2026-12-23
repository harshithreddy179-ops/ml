// A pole on a cart, and a player with four weights that learns from whole games (REINFORCE).
/** One fiftieth of a second. The numbers are those of the classic CartPole task. */
export function push([x, v, angle, spin], right) {
  const force = right ? 10 : -10, p = (force + 0.05 * spin * spin * Math.sin(angle)) / 1.1, turn = (9.8 * Math.sin(angle) - Math.cos(angle) * p) / (0.5 * (4 / 3 - (0.1 * Math.cos(angle) ** 2) / 1.1));
  return [x + 0.02 * v, v + 0.02 * (p - (0.05 * turn * Math.cos(angle)) / 1.1), angle + 0.02 * spin, spin + 0.02 * turn];
}
export const fallen = ([x, , angle]) => Math.abs(x) > 2.4 || Math.abs(angle) > 0.2095;
export const begin = (random) => Array.from({ length: 4 }, () => 0.1 * random() - 0.05);
export const chance = (w, s) => 1 / (1 + Math.exp(-(w[0] * s[0] + w[1] * s[1] + w[2] * s[2] + w[3] * s[3])));
export function game(w, random, { explore = true, limit = 500, from = begin(random) } = {}) {
  let state = from; const seen = [], did = [];
  while (seen.length < limit && !fallen(state)) { const p = chance(w, state), right = explore ? random() < p : p > 0.5; seen.push(state); did.push((right ? 1 : 0) - p); state = push(state, right); }
  return { seen, did, steps: seen.length };
}
/** Plays some games, then makes the choices likelier after which the pole stood for long. */
export function lesson(w, random, { games = 10, rate = 40, compare = true } = {}) {
  const runs = Array.from({ length: games }, () => game(w, random)), all = runs.flatMap((g) => g.seen.map((_, i) => g.steps - i)), mean = all.reduce((a, b) => a + b, 0) / all.length, spread = Math.sqrt(all.reduce((a, b) => a + (b - mean) ** 2, 0) / all.length) || 1, slope = [0, 0, 0, 0];
  runs.forEach((g) => g.seen.forEach((s, i) => { const good = (g.steps - i - (compare ? mean : 0)) / spread; for (let k = 0; k < 4; k += 1) slope[k] += (good * g.did[i] * s[k]) / all.length; }));
  return { w: w.map((v, k) => v + rate * slope[k]), steps: runs.map((g) => g.steps) };
}
