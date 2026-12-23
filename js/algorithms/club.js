// A small club that split in two, and a network that lets everybody listen to their friends.
/** Friendships in the karate club that Wayne Zachary described in 1977. Members are counted from 0. */
export const FRIENDS = '0-1 0-2 0-3 0-4 0-5 0-6 0-7 0-8 0-10 0-11 0-12 0-13 0-17 0-19 0-21 0-31 1-2 1-3 1-7 1-13 1-17 1-19 1-21 1-30 2-3 2-7 2-8 2-9 2-13 2-27 2-28 2-32 3-7 3-12 3-13 4-6 4-10 5-6 5-10 5-16 6-16 8-30 8-32 8-33 9-33 13-33 14-32 14-33 15-32 15-33 18-32 18-33 19-33 20-32 20-33 22-32 22-33 23-25 23-27 23-29 23-32 23-33 24-25 24-27 24-31 25-31 26-29 26-33 27-33 28-31 28-33 29-32 29-33 30-32 30-33 31-32 31-33 32-33'.split(' ').map((e) => e.split('-').map(Number));
export const TEACHER = new Set([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 21]);
export const MEMBERS = 34;
/** One round of listening: everybody takes the mean of their own opinion and those of their friends. Known members never change. */
export function listen(opinions, known, edges = FRIENDS) {
  const sum = [...opinions], count = Array(opinions.length).fill(1);
  edges.forEach(([a, b]) => { sum[a] += opinions[b]; sum[b] += opinions[a]; count[a] += 1; count[b] += 1; });
  return sum.map((v, i) => (known.has(i) ? known.get(i) : v / count[i]));
}
export const right = (opinions) => opinions.map((v, i) => (Math.abs(v) < 1e-9 ? null : v > 0 === TEACHER.has(i)));
/** A calm arrangement: friends pull, everybody pushes. */
export function arrange(random, rounds = 400, edges = FRIENDS, n = MEMBERS) {
  const p = Array.from({ length: n }, (_, i) => [TEACHER.has(i) ? -0.5 + 0.4 * random() : 0.1 + 0.4 * random(), random() - 0.5]);
  for (let t = 0; t < rounds; t += 1) {
    const f = p.map(([x, y]) => [-0.35 * x, -0.6 * y]);
    for (let i = 0; i < n; i += 1) for (let j = 0; j < i; j += 1) { const dx = p[i][0] - p[j][0], dy = p[i][1] - p[j][1], d = dx * dx + dy * dy + 1e-4, k = 0.014 / d; f[i][0] += k * dx; f[i][1] += k * dy; f[j][0] -= k * dx; f[j][1] -= k * dy; }
    edges.forEach(([a, b]) => { const dx = p[b][0] - p[a][0], dy = p[b][1] - p[a][1]; f[a][0] += 0.55 * dx; f[a][1] += 0.55 * dy; f[b][0] -= 0.55 * dx; f[b][1] -= 0.55 * dy; });
    p.forEach((q, i) => { q[0] += 0.06 * Math.max(-1, Math.min(1, f[i][0])); q[1] += 0.06 * Math.max(-1, Math.min(1, f[i][1])); });
  }
  const span = (k) => { const v = p.map((q) => q[k]), lo = Math.min(...v), hi = Math.max(...v); return (x) => (x - lo) / (hi - lo); }, sx = span(0), sy = span(1); return p.map(([x, y]) => [sx(x), sy(y)]);
}
