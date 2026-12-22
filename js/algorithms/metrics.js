// Judging a classifier by its scores. Items are { s, y }: a score, and the truth as 0 or 1.
export function confusion(items, cut) {
  const c = { tp: 0, fp: 0, fn: 0, tn: 0 };
  for (const { s, y } of items) c[s >= cut ? (y ? 'tp' : 'fp') : y ? 'fn' : 'tn'] += 1;
  return c;
}
const share = (a, b) => (b ? a / b : NaN);
export const precision = (c) => share(c.tp, c.tp + c.fp);
export const recall = (c) => share(c.tp, c.tp + c.fn);
export const falseAlarms = (c) => share(c.fp, c.fp + c.tn);
export const accuracyOf = (c) => share(c.tp + c.tn, c.tp + c.tn + c.fp + c.fn);
export const f1 = (c) => share(2 * c.tp, 2 * c.tp + c.fp + c.fn);
/** Every distinct cut-off from strict to lenient, as [false alarm rate, recall, precision, cut]. */
export function curve(items) {
  const cuts = [Infinity, ...[...new Set(items.map((i) => i.s))].sort((a, b) => b - a)];
  return cuts.map((cut) => { const c = confusion(items, cut); return [falseAlarms(c), recall(c), precision(c), cut]; });
}
/** Area under the ROC curve by trapezoids. Equals the chance that a random positive outscores a random negative. */
export function auc(items) { const p = curve(items); let area = 0; for (let i = 1; i < p.length; i += 1) area += (p[i][0] - p[i - 1][0]) * (p[i][1] + p[i - 1][1]) / 2; return area; }
