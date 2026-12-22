// Checking answers to practice problems. Pure functions: nothing a learner types is ever run.
const flat = (line) => line.trim().replace(/\s+/g, ' ').replace(/\s*([[\](){},:])\s*/g, '$1');
/** Printed output, ignoring spacing that nobody should have to count. */
export const sameOutput = (typed, real) => {
  const clean = (text) => text.replace(/[“”]/g, '"').replace(/[‘’]/g, "'").replace(/−/g, '-').replace(/\r/g, '').split('\n').map(flat).filter(Boolean).join('\n');
  return clean(typed) === clean(real);
};
/** A fragment of code, ignoring spaces and the choice of quotes. */
export const tidyCode = (text) => text.replace(/[“”‘’']/g, '"').replace(/−/g, '-').replace(/("[^"]*")|\s+/g, (all, quoted, at, whole) => quoted ?? (/\w/.test(whole[at - 1] || '') && /\w/.test(whole[at + all.length] || '') ? ' ' : ''));
export function checkFill(problem, typed) {
  const mine = tidyCode(typed);
  if (problem.answers.some((a) => tidyCode(a) === mine)) return { ok: true };
  const slip = Object.entries(problem.slips).find(([text]) => tidyCode(text) === mine);
  return { ok: false, say: slip?.[1] };
}
/** Identical lines are interchangeable, so orders are compared by their text. */
export const checkOrder = (problem, order) => problem.orders.some((good) => good.length === order.length && good.every((line, i) => problem.lines[line] === problem.lines[order[i]]));

/** A fixed shuffle for each problem that is never already solved. */
export function shuffled(problem) {
  const out = problem.lines.map((_, i) => i);
  let seed = [...problem.id].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);
  do for (let i = out.length - 1; i > 0; i -= 1) { seed = (seed * 48271 + 11) % 2147483647; const j = seed % (i + 1); [out[i], out[j]] = [out[j], out[i]]; } while (checkOrder(problem, out));
  return out;
}
