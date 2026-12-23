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
  const sorted = [...items].sort((a, b) => b.s - a.s), positives = items.reduce((t, i) => t + (i.y ? 1 : 0), 0);
  const at = (tp, fp, cut) => { const c = { tp, fp, fn: positives - tp, tn: items.length - positives - fp }; return [falseAlarms(c), recall(c), precision(c), cut]; };
  const points = [at(0, 0, Infinity)];
  let tp = 0, fp = 0; // going down the sorted list once, instead of counting everything again for every cut-off
  sorted.forEach(({ s, y }, i) => { if (y) tp += 1; else fp += 1; if (sorted[i + 1]?.s !== s) points.push(at(tp, fp, s)); });
  return points;
}
/** Area under the ROC curve by trapezoids. Equals the chance that a random positive outscores a random negative. */
export function auc(items) { const p = curve(items); let area = 0; for (let i = 1; i < p.length; i += 1) area += (p[i][0] - p[i - 1][0]) * (p[i][1] + p[i - 1][1]) / 2; return area; }
