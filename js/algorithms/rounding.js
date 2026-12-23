// Quantization: every number is replaced by the nearest value on a coarse ruler. The ruler is fitted to the largest number of a unit.
export const GROUP = 32;

/** `values` is a table with `cols` columns, row after row. unit: one ruler for the whole 'table', for each 'row', or for each 'group' of 32 numbers in a row. */
export function rounded(values, cols, bits, unit) {
  const top = 2 ** (bits - 1) - 1, out = new Float32Array(values.length), size = unit === 'table' ? values.length : unit === 'row' ? cols : GROUP;
  for (let row = 0; row < values.length; row += unit === 'table' ? values.length : cols) for (let at = row; at < (unit === 'table' ? values.length : row + cols); at += size) {
    const end = unit === 'table' ? values.length : Math.min(row + cols, at + size); let most = 1e-9; for (let i = at; i < end; i += 1) most = Math.max(most, Math.abs(values[i]));
    const step = most / top; for (let i = at; i < end; i += 1) out[i] = Math.round(values[i] / step) * step;
  }
  return out;
}
/** Rounds every table of a model. Lists (bias and norm) stay as they are: they are few and sensitive. */
export const roundModel = (weights, layout, bits, unit) => Object.fromEntries(layout.map(([name, shape]) => [name, shape.length === 2 ? rounded(weights[name], shape[1], bits, unit) : weights[name]]));
