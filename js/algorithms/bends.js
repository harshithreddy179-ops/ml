// A network with one input and one hidden layer of ReLU neurons, seen as a line with bends.

/** A network with one input and ReLU neurons is a line with bends. Bends: [[place, height], ...] in order. */
export function fromBends(points) {
  const slopes = points.slice(1).map(([x, y], i) => (y - points[i][1]) / Math.max(1e-6, x - points[i][0]));
  return { start: points[0][1], slope: slopes[0], neurons: slopes.slice(1).map((m, i) => ({ at: points[i + 1][0], bend: m - slopes[i] })) };
}
export const bent = (n, x) => n.start + n.slope * x + n.neurons.reduce((t, { at, bend }) => t + bend * Math.max(0, x - at), 0);

/** Gradient descent (Adam) on the start, the slope, and the place and strength of every bend. Returns a function that takes one step. */
export function bendLearner(points, goal, grid, { straight = false, rate = 0.06, places = 0.01 } = {}) {
  let net = fromBends(points), t = 0; const m = [], q = [];
  if (straight) net.neurons.forEach((k) => { k.bend = 0; });
  return () => {
    const v = [net.start, net.slope, ...net.neurons.flatMap((k) => [k.at, k.bend])], g = v.map(() => 0); t += 1;
    for (const x of grid) {
      const e = (2 * (bent(net, x) - goal(x))) / grid.length; g[0] += e; g[1] += e * x;
      if (!straight) net.neurons.forEach((k, i) => { if (x > k.at) { g[2 + 2 * i] -= e * k.bend; g[3 + 2 * i] += e * (x - k.at); } });
    }
    const next = v.map((p, i) => { m[i] = 0.9 * (m[i] || 0) + 0.1 * g[i]; q[i] = 0.99 * (q[i] || 0) + 0.01 * g[i] ** 2; return p - ((i > 1 && i % 2 === 0 ? places : rate) * m[i]) / (1 - 0.9 ** t) / (Math.sqrt(q[i] / (1 - 0.99 ** t)) + 1e-6); });
    const neurons = net.neurons.map((_, i) => ({ at: Math.min(9.85, Math.max(0.15, next[2 + 2 * i])), bend: next[3 + 2 * i] })).sort((a, b) => a.at - b.at);
    neurons.forEach((k, i) => { if (i && k.at < neurons[i - 1].at + 0.05) k.at = neurons[i - 1].at + 0.05; });
    net = { start: next[0], slope: next[1], neurons };
    return net;
  };
}
