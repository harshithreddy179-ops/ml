// A task in many steps. Every step can go wrong, and a check can notice it.

/** The chance that one step is right in the end. A mistake is noticed with probability `caught` and the step is then done again. */
export const sure = (right, caught = 0) => right / (1 - (1 - right) * caught);
/** How often one step is done on average. */
export const effort = (right, caught = 0) => 1 / (1 - (1 - right) * caught);
export const chain = (right, steps, caught = 0) => sure(right, caught) ** steps;

/** One attempt at the whole task: for every step the number of repeats, up to the first mistake that nobody noticed. */
export function attempt(right, steps, caught, random) {
  const track = [];
  for (let i = 0; i < steps; i += 1) { let again = 0; while (random() >= right) { if (random() >= caught) { track.push({ again, ok: false }); return { track, done: false }; } again += 1; } track.push({ again, ok: true }); }
  return { track, done: true };
}
