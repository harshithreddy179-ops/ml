// Fair shares of a prediction. A feature that is not in the team keeps its background values.
/** The average prediction when only the features in `team` are fixed to those of x. */
export function value(model, x, background, team) {
  let t = 0;
  for (const row of background) t += model(row.map((v, j) => (team.has(j) ? x[j] : v)));
  return t / background.length;
}
export function permutations(items) {
  if (items.length < 2) return [items];
  return items.flatMap((v, i) => permutations([...items.slice(0, i), ...items.slice(i + 1)]).map((rest) => [v, ...rest]));
}
/** What each feature adds when the features join in this order. */
export function walk(worth, order) {
  const team = new Set(), out = []; let before = worth(team);
  for (const j of order) { team.add(j); const now = worth(team); out[j] = now - before; before = now; }
  return out;
}
/** Exact Shapley values: the average over every order of joining. */
export function shapley(model, x, background) {
  const memo = new Map(), n = x.length;
  const worth = (team) => { const key = [...team].reduce((t, j) => t | (1 << j), 0); if (!memo.has(key)) memo.set(key, value(model, x, background, team)); return memo.get(key); };
  const orders = permutations([...Array(n).keys()]), sum = Array(n).fill(0);
  for (const order of orders) walk(worth, order).forEach((v, j) => { sum[j] += v; });
  return { base: worth(new Set()), values: sum.map((v) => v / orders.length), worth, orders };
}
/** Permutation importance: how much the error grows when one column is shuffled. `score` maps predictions to an error. */
export function shuffled(X, j, random) {
  const column = X.map((r) => r[j]);
  for (let i = column.length - 1; i > 0; i -= 1) { const k = Math.floor(random() * (i + 1)); [column[i], column[k]] = [column[k], column[i]]; }
  return X.map((r, i) => r.map((v, q) => (q === j ? column[i] : v)));
}
