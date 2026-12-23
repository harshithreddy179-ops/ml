// Learning by reward: a walker in a small world, and the table of what each move is worth.
export const MOVES = [[-1, 0], [0, 1], [1, 0], [0, -1]]; // up, right, down, left
export const WORLD = ['S..#....', '.#...##.', '.#.#....', '...#.#.X', '.#...#.G'];
export const size = (world) => [world.length, world[0].length];
export function step(world, [r, c], move) {
  const [rows, cols] = size(world), y = r + MOVES[move][0], x = c + MOVES[move][1];
  if (y < 0 || x < 0 || y >= rows || x >= cols || world[y][x] === '#') return { at: [r, c], prize: -1, done: false };
  const cell = world[y][x]; return { at: [y, x], prize: cell === 'G' ? 20 : cell === 'X' ? -20 : -1, done: cell === 'G' || cell === 'X' };
}
export function learner(world, random) {
  const [rows, cols] = size(world), Q = Array.from({ length: rows }, () => Array.from({ length: cols }, () => [0, 0, 0, 0])), start = [world.findIndex((l) => l.includes('S')), 0]; start[1] = world[start[0]].indexOf('S');
  const best = ([r, c]) => { const q = Q[r][c]; let k = 0; for (let i = 1; i < 4; i += 1) if (q[i] > q[k]) k = i; return k; };
  const self = { Q, best, at: start, done: false, total: 0, steps: 0, scores: [],
    move({ explore, learn, future }) {
      if (self.done || self.steps >= 200) { self.scores.push(self.total); Object.assign(self, { at: start, done: false, total: 0, steps: 0 }); return self; }
      const from = self.at, move = random() < explore ? Math.floor(random() * 4) : best(from), out = step(world, from, move), next = out.done ? 0 : Math.max(...Q[out.at[0]][out.at[1]]);
      Q[from[0]][from[1]][move] += learn * (out.prize + future * next - Q[from[0]][from[1]][move]); Object.assign(self, { at: out.at, done: out.done, total: self.total + out.prize, steps: self.steps + 1 }); return self;
    },
    episode(settings) { const n = self.scores.length; while (self.scores.length === n) self.move(settings); return self.scores[n]; },
    /** The path without any dice. */
    path() { let at = start, done = false, total = 0; const way = [at]; while (!done && way.length < 60) { const out = step(world, at, best(at)); at = out.at; done = out.done; total += out.prize; way.push(at); } return { way, total, home: done && total > 0 }; } };
  return self;
}
