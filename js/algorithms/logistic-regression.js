// Logistic regression for two features. Points are { x, y, label } with label 0 or 1.
// The model scores a point with z = wx * x + wy * y + b, then squashes z into a probability.

export const sigmoid = (z) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
export const score = (point, m) => m.wx * point.x + m.wy * point.y + m.b;
export const probability = (point, m) => sigmoid(score(point, m));

/** ln(1 + e^z) without overflowing. */
const softplus = (z) => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));

export function evaluate(points, m) {
  let correct = 0, loss = 0, sure = 0;
  for (const point of points) {
    const z = score(point, m);
    const p = sigmoid(z);
    if ((z > 0 ? 1 : 0) === point.label) correct += 1;
    loss += point.label ? softplus(-z) : softplus(z);
    sure += Math.max(p, 1 - p);
  }
  const n = points.length;
  return { correct, wrong: n - correct, accuracy: correct / n, loss: loss / n, confidence: sure / n };
}

export function gradient(points, m, decay = 0) {
  let gx = 0, gy = 0, gb = 0;
  for (const point of points) {
    const error = probability(point, m) - point.label;
    gx += error * point.x;
    gy += error * point.y;
    gb += error;
  }
  const n = points.length;
  return { gx: gx / n + decay * m.wx, gy: gy / n + decay * m.wy, gb: gb / n };
}

export function step(points, m, rate, decay = 0) {
  const g = gradient(points, m, decay);
  return { wx: m.wx - rate * g.gx, wy: m.wy - rate * g.gy, b: m.b - rate * g.gb };
}

/* Converting between weights and a line you can drag.
   steepness is the length of (wx, wy): how quickly confidence grows as you leave the line. */
export function fromLine(p, q, steepness) {
  const dx = q.x - p.x, dy = q.y - p.y;
  const length = Math.hypot(dx, dy) || 1;
  const wx = (steepness * dy) / length, wy = (-steepness * dx) / length;
  return { wx, wy, b: -(wx * p.x + wy * p.y) };
}
export const steepness = (m) => Math.hypot(m.wx, m.wy);
/** Closest point on the decision boundary. */
export function project(point, m) {
  const t = score(point, m) / (m.wx ** 2 + m.wy ** 2);
  return { x: point.x - t * m.wx, y: point.y - t * m.wy };
}
