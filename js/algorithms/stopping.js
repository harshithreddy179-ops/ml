/** Early stopping: keep the best epoch, give up after `patience` epochs without a new best. Returns positions counted from 0. */
export function earlyStop(losses, patience) {
  let best = 0;
  for (let i = 1; i < losses.length; i += 1) {
    if (losses[i] < losses[best]) best = i;
    else if (i - best >= patience) return { stop: i, best, early: true };
  }
  return { stop: losses.length - 1, best, early: false };
}
