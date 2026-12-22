// Linear regression with one feature, written to be read.
// Points are [x, y] pairs. The model is: prediction = w * x + b.

export const predict = (x, { w, b }) => w * x + b;
const mean = (values) => values.reduce((a, v) => a + v, 0) / values.length;

export const mse = (points, line) => mean(points.map(([x, y]) => (predict(x, line) - y) ** 2));
export const mae = (points, line) => mean(points.map(([x, y]) => Math.abs(predict(x, line) - y)));

/** Share of the variation in y that the line accounts for. Undefined (NaN) if y never varies. */
export function r2(points, line) {
  const average = mean(points.map((p) => p[1]));
  const total = points.reduce((a, [, y]) => a + (y - average) ** 2, 0);
  return total === 0 ? NaN : 1 - (mse(points, line) * points.length) / total;
}

/** Slope of the mean squared error with respect to w and b. */
export function gradient(points, line) {
  let dw = 0, db = 0;
  for (const [x, y] of points) {
    const error = predict(x, line) - y;
    dw += 2 * error * x;
    db += 2 * error;
  }
  return { dw: dw / points.length, db: db / points.length };
}

export function step(points, line, learningRate) {
  const { dw, db } = gradient(points, line);
  return { w: line.w - learningRate * dw, b: line.b - learningRate * db };
}

/** The exact best line. Returns null when there is no single answer (fewer than two distinct x). */
export function solve(points) {
  if (points.length < 2) return null;
  const mx = mean(points.map((p) => p[0]));
  const my = mean(points.map((p) => p[1]));
  let sxy = 0, sxx = 0;
  for (const [x, y] of points) { sxy += (x - mx) * (y - my); sxx += (x - mx) ** 2; }
  if (sxx < 1e-9) return null;
  const w = sxy / sxx;
  return { w, b: my - w * mx };
}

/**
 * How curved the loss bowl is. The loss is quadratic, so its Hessian
 *   H = 2 * [[mean(x^2), mean(x)], [mean(x), 1]]
 * is the same everywhere. Gradient descent is stable only when the learning rate is below 2 / (largest eigenvalue).
 */
export function curvature(points) {
  const p = 2 * mean(points.map(([x]) => x * x));
  const q = 2 * mean(points.map(([x]) => x));
  const r = 2;
  const middle = (p + r) / 2;
  const spread = Math.hypot((p - r) / 2, q);
  const high = middle + spread;
  const low = Math.max(0, middle - spread);
  return { p, q, r, high, low, angle: Math.atan2(2 * q, p - r) / 2, maxRate: 2 / high };
}

/** Mean and standard deviation of x, for putting the feature on a standard scale. */
export function scaler(points) {
  const mu = mean(points.map((p) => p[0]));
  const sigma = Math.sqrt(mean(points.map(([x]) => (x - mu) ** 2)));
  return { mu, sigma: sigma || 1 };
}
