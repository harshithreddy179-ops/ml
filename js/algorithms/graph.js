// A calculation as a graph. Values flow forwards; blame flows backwards, one node at a time.

/** Symbol, value, and the slope with respect to each input. */
export const OPS = {
  times: ['×', (a, b) => a * b, (a, b) => [b, a]],
  plus: ['+', (a, b) => a + b, () => [1, 1]],
  minus: ['−', (a, b) => a - b, () => [1, -1]],
  square: ['²', (a) => a * a, (a) => [2 * a]],
  tanh: ['tanh', (a) => Math.tanh(a), (a) => [1 - Math.tanh(a) ** 2]],
  relu: ['ReLU', (a) => Math.max(0, a), (a) => [a > 0 ? 1 : 0]],
};

/** nodes: [{ id, op, from: [ids] }] in an order in which every node comes after its inputs. */
export function values(nodes, inputs) {
  const v = { ...inputs };
  for (const n of nodes) if (n.op) v[n.id] = OPS[n.op][1](...n.from.map((k) => v[k]));
  return v;
}

/** The slope of the last node with respect to every other one. `paths` holds each share that was added up. */
export function blame(nodes, v) {
  const grads = {}, paths = {}, last = nodes.at(-1).id;
  nodes.forEach((n) => { grads[n.id] = 0; paths[n.id] = []; }); grads[last] = 1;
  for (const n of [...nodes].reverse()) if (n.op) OPS[n.op][2](...n.from.map((k) => v[k])).forEach((local, i) => { const k = n.from[i], share = grads[n.id] * local; grads[k] += share; paths[k].push({ via: n.id, arriving: grads[n.id], local, share }); });
  return { grads, paths };
}
