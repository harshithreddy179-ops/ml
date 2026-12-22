// The smallest learner there is: one number that splits examples into two groups.
// Examples are { x, label } with label 1 meaning "ripe". The rule is: ripe when x >= cut.
export const mistakes = (examples, cut) => examples.filter((e) => (e.x >= cut ? 1 : 0) !== e.label).length;

/** Tries every meaningful cut-off and keeps the one with the fewest mistakes (the middle one if several tie). */
export function search(examples, low = 0, high = 10) {
  const xs = [...new Set(examples.map((e) => e.x))].sort((a, b) => a - b);
  if (!xs.length) return null;
  const edges = [low, ...xs.slice(1).map((x, i) => (x + xs[i]) / 2), high];
  const tried = edges.map((cut) => ({ cut, wrong: mistakes(examples, cut) }));
  const best = Math.min(...tried.map((t) => t.wrong));
  const ties = tried.filter((t) => t.wrong === best);
  return { tried, best: ties[Math.floor((ties.length - 1) / 2)] };
}
