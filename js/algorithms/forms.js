// Structured output: a form that a text must follow, and which tokens may still come next.
export const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
/** Every text that fits the form: a day, 1 to 20 people, inside or not. */
export const FORMS = DAYS.flatMap((d) => Array.from({ length: 20 }, (_, n) => ['true', 'false'].map((i) => ` {"day": "${d}", "people": ${n + 1}, "inside": ${i}}`)).flat());
/** A token may follow if at least one valid text goes on like this. */
export const allowed = (sofar, token) => token !== '' && FORMS.some((f) => f.startsWith(sofar + token));
/** The three answers in a finished text, or null if it does not fit the form. */
export function read(text) { const t = ` ${text.trim()}`; if (!FORMS.includes(t)) return null; const v = JSON.parse(t); return [v.day, v.people, v.inside]; }
