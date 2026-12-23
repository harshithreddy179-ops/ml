// Small tensors as { shape, data }. The numbers lie in reading order, as in PyTorch and NumPy.
const product = (list) => list.reduce((a, b) => a * b, 1);
const strides = (shape) => shape.map((_, i) => product(shape.slice(i + 1)));
const list = (v) => `[${v.join(', ')}]`;

export const counting = (shape) => ({ shape, data: Array.from({ length: product(shape) }, (_, i) => i) });

/** The same numbers in the same reading order, cut into another shape. */
export function reshape(t, shape) {
  if (product(shape) !== t.data.length) throw new Error(`shape '${list(shape)}' is invalid for input of size ${t.data.length}`);
  return { shape, data: [...t.data] };
}

/** Axis i of the result is axis order[i] of the input. The numbers move. */
export function permute(t, order) {
  if (order.length !== t.shape.length) throw new Error(`permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = ${t.shape.length} is not equal to len(dims) = ${order.length}`);
  const shape = order.map((a) => t.shape[a]), from = strides(t.shape), into = strides(shape);
  return { shape, data: Array.from({ length: t.data.length }, (_, i) => t.data[order.reduce((at, a, k) => at + (Math.floor(i / into[k]) % shape[k]) * from[a], 0)]) };
}

export const unsqueeze = (t, at) => ({ shape: [...t.shape.slice(0, at), 1, ...t.shape.slice(at)], data: [...t.data] });

/** Averages along one axis, which disappears. `groups[k]` lists the positions that went into number k. */
export function mean(t, dim) {
  const n = t.shape.length;
  if (dim >= n) throw new Error(`Dimension out of range (expected to be in range of [${-Math.max(1, n)}, ${Math.max(1, n) - 1}], but got ${dim})`);
  const step = strides(t.shape), shape = t.shape.filter((_, a) => a !== dim), into = strides(shape), rest = step.filter((_, a) => a !== dim);
  const groups = Array.from({ length: product(shape) }, (_, k) => { const base = shape.reduce((at, size, a) => at + (Math.floor(k / into[a]) % size) * rest[a], 0); return Array.from({ length: t.shape[dim] }, (__, j) => base + j * step[dim]); });
  return { shape, groups, data: groups.map((g) => g.reduce((sum, i) => sum + t.data[i], 0) / g.length) };
}

export const same = (a, b) => a.shape.length === b.shape.length && a.shape.every((v, i) => v === b.shape[i]) && a.data.every((v, i) => Math.abs(v - b.data[i]) < 1e-9);
