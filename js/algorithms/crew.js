// Several machines train one model: they share the work, then they have to talk.
/** Seconds for one step. The batch is split. Adding up in a ring sends 2(n-1)/n of the numbers over each link. */
export function step({ machines, compute, megabytes, link }) { const work = compute / machines, talk = machines === 1 ? 0 : (2 * megabytes * (machines - 1)) / machines / link; return { work, talk, total: work + talk }; }
export const speedup = (s) => s.compute / step(s).total;
/** Amdahl's law: a share `fixed` of the work cannot be split. */
export const amdahl = (machines, fixed) => 1 / (fixed + (1 - fixed) / machines);
