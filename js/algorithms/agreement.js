// How well do two graders agree? Lists of true and false, one entry for each answer.
export const agreement = (a, b) => a.filter((v, i) => v === b[i]).length / a.length;
/** Cohen's kappa (1960): the agreement beyond what two graders reach who only keep to their own share of "right". 1: always, 0: no better than luck. */
export function kappa(a, b) { const n = a.length, seen = agreement(a, b), pa = a.filter(Boolean).length / n, pb = b.filter(Boolean).length / n, luck = pa * pb + (1 - pa) * (1 - pb); return luck === 1 ? 1 : (seen - luck) / (1 - luck); }
