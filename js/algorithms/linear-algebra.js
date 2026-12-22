// Two-dimensional linear algebra. Matrices are [[a, b], [c, d]], vectors are [x, y].
export const dot = (u, v) => u[0] * v[0] + u[1] * v[1];
export const norm = (u) => Math.hypot(u[0], u[1]);
export const apply = (m, v) => [dot(m[0], v), dot(m[1], v)];
export const det = (m) => m[0][0] * m[1][1] - m[0][1] * m[1][0];
export const transpose = (m) => [[m[0][0], m[1][0]], [m[0][1], m[1][1]]];
export const multiply = (a, b) => { const t = transpose(b); return a.map((row) => t.map((col) => dot(row, col))); };
/** The part of u that lies along v. */
export const project = (u, v) => { const k = dot(u, v) / dot(v, v); return [k * v[0], k * v[1]]; };
/** The angle between two vectors in degrees. */
export const angle = (u, v) => (Math.acos(Math.max(-1, Math.min(1, dot(u, v) / (norm(u) * norm(v))))) * 180) / Math.PI;

/** Real eigenvalues, largest first, with unit eigenvectors. Empty when the matrix turns every direction. */
export function eigen(m) {
  const half = (m[0][0] + m[1][1]) / 2, gap = half * half - det(m);
  if (gap < -1e-9) return [];
  const root = Math.sqrt(Math.max(0, gap));
  const every = Math.abs(m[0][1]) < 1e-9 && Math.abs(m[1][0]) < 1e-9;
  if (every && root < 1e-9) return [{ value: half, vector: [1, 0], all: true }, { value: half, vector: [0, 1], all: true }];
  return (root < 1e-6 ? [half] : [half + root, half - root]).map((value) => {
    const rows = [[m[0][1], value - m[0][0]], [value - m[1][1], m[1][0]]];
    const v = norm(rows[0]) > norm(rows[1]) ? rows[0] : rows[1], n = norm(v) || 1, sign = v[0] < -1e-9 || (Math.abs(v[0]) <= 1e-9 && v[1] < 0) ? -1 : 1;
    return { value, vector: [(sign * v[0]) / n, (sign * v[1]) / n] };
  });
}
/** Singular values, largest first: how long and how wide the unit circle becomes. */
export const singular = (m) => eigen(multiply(transpose(m), m)).map((e) => Math.sqrt(Math.max(0, e.value))).concat(0).slice(0, 2);
