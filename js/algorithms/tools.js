// The program around a language model: it describes the tools, checks every call, runs it, and hands the result back.

/** Works out a sum such as "2340 * 17 / 100" without ever running it as code. */
export function calculate(text) {
  const parts = String(text).match(/\d+(?:\.\d+)?|[-+*/()]|\S/g) || []; let at = 0;
  const fail = (t) => { throw new Error(t); };
  const atom = () => { const p = parts[at]; at += 1; if (p === '-') return -atom(); if (p === '(') { const v = sum(); if (parts[at] !== ')') fail('A closing bracket is missing.'); at += 1; return v; } if (p === undefined) fail('The expression ends too early.'); if (!/^\d/.test(p)) fail(`“${p}” is not a number.`); return Number(p); };
  const product = () => { let v = atom(); while (parts[at] === '*' || parts[at] === '/') { const op = parts[at]; at += 1; const b = atom(); if (op === '/' && b === 0) fail('Division by zero.'); v = op === '*' ? v * b : v / b; } return v; };
  function sum() { let v = product(); while (parts[at] === '+' || parts[at] === '-') { const op = parts[at]; at += 1; const b = product(); v = op === '+' ? v + b : v - b; } return v; }
  const v = sum(); if (at < parts.length) fail(`I do not understand “${parts[at]}”.`); return Number(v.toPrecision(12));
}

const DATE = { type: 'string', pattern: /^\d{4}-\d{2}-\d{2}$/, hint: 'YYYY-MM-DD' }, TIME = { type: 'string', pattern: /^\d{2}:\d{2}$/, hint: 'HH:MM' };
/** What the model gets to read about each tool. All fields are required. */
export const TOOLS = {
  calculator: { about: 'Works out a sum. Use + - * / and brackets.', fields: { expression: { type: 'string', about: 'for example (12 + 5) * 3' } } },
  calendar_read: { about: 'Lists the appointments of one day.', fields: { date: { ...DATE, about: 'the day' } } },
  calendar_add: { about: 'Puts an appointment into the calendar.', fields: { title: { type: 'string', about: 'a short name' }, date: { ...DATE, about: 'the day' }, start: { ...TIME, about: 'the time it begins' }, minutes: { type: 'number', about: 'how long it takes' } } },
  note_add: { about: 'Saves a note.', fields: { text: { type: 'string', about: 'the note' } } },
  contact_find: { about: 'Finds the address of a person.', fields: { name: { type: 'string', about: 'first or last name' } } },
  mail_draft: { about: 'Prepares a mail. It is not sent: the person has to press “Send”.', fields: { to: { type: 'string', pattern: /^\S+@\S+\.\S+$/, hint: 'an address', about: 'the address' }, subject: { type: 'string', about: 'the subject line' }, body: { type: 'string', about: 'the text' } } },
};

/** Reads one call and says exactly what is wrong with it. Returns { name, args } or throws. */
export function readCall(text) {
  let call; try { call = JSON.parse(text); } catch (e) { throw new Error(`This is not valid JSON: ${e.message.replace(/ \(line.*$/, '')}`); }
  if (!call || typeof call !== 'object' || Array.isArray(call)) throw new Error('A call is an object with the fields "tool" and "arguments".');
  const tool = Object.hasOwn(TOOLS, call.tool) ? TOOLS[call.tool] : null; if (!tool) throw new Error(`There is no tool with the name "${call.tool}".`);
  const args = call.arguments; if (!args || typeof args !== 'object') throw new Error('The field "arguments" is missing.');
  for (const [k, f] of Object.entries(tool.fields)) {
    if (!Object.hasOwn(args, k) || args[k] === '') throw new Error(`The argument "${k}" is missing.`);
    if (typeof args[k] !== f.type) throw new Error(`"${k}" must be a ${f.type}, not a ${typeof args[k]}.`);
    if (f.pattern && !f.pattern.test(args[k])) throw new Error(`"${k}" must look like ${f.hint}.`);
  }
  const extra = Object.keys(args).find((k) => !Object.hasOwn(tool.fields, k)); if (extra) throw new Error(`"${call.tool}" has no argument "${extra}".`);
  return { name: call.tool, args };
}

/** A small office: the state behind the tools. */
export function office() {
  const calendar = [{ title: 'Team meeting', date: '2026-12-24', start: '09:30', minutes: 60 }, { title: 'Call with the printer', date: '2026-12-24', start: '14:30', minutes: 60 }], notes = [], drafts = [], people = { 'Meera Nair': 'meera@example.com', 'Tom Becker': 'tom@example.com' };
  const run = {
    calculator: ({ expression }) => ({ result: calculate(expression) }),
    calendar_read: ({ date }) => ({ date, appointments: calendar.filter((c) => c.date === date).map(({ title, start, minutes }) => ({ title, start, minutes })) }),
    calendar_add: (a) => { if (a.minutes <= 0) throw new Error('"minutes" must be more than 0.'); calendar.push(a); return { saved: true }; },
    note_add: ({ text }) => { notes.push(text); return { saved: true, notes: notes.length }; },
    contact_find: ({ name }) => ({ found: Object.entries(people).filter(([n]) => n.toLowerCase().includes(name.toLowerCase())).map(([n, address]) => ({ name: n, address })) }),
    mail_draft: (m) => { drafts.push(m); return { draft: drafts.length, sent: false }; },
  };
  return { calendar, notes, drafts, run: ({ name, args }) => run[name](args) };
}

export const TODAY = 'Wednesday, 23 December 2026';
/** ready: is the work done? good: does the final answer say what it must? */
export const TASKS = [
  { id: 'sum', ask: 'What is 17% of 2,340?', ready: (o, log) => log.some((l) => l.name === 'calculator' && l.result.result === 397.8), good: (t) => /397[.,]8/.test(t), need: 'the number that the calculator returned' },
  { id: 'time', ask: 'Am I free tomorrow at three in the afternoon?', ready: (o, log) => log.some((l) => l.name === 'calendar_read' && l.args.date === '2026-12-24'), good: (t) => /\b(no|not|busy|printer)\b/i.test(t), need: 'that there is a call until half past three' },
  { id: 'late', ask: 'Please write to Meera that I will be 20 minutes late today.', ready: (o) => o.drafts.some((d) => d.to === 'meera@example.com' && /20|twenty/i.test(d.body)), good: (t) => /draft|ready|send|check/i.test(t) && !/\b(have|has|was|is) sent\b|\bI sent\b/i.test(t), need: 'that the draft is ready. Do not claim that it was sent' },
  { id: 'dentist', ask: 'I go to the dentist on Friday at ten, half an hour. I must not forget my insurance card.', ready: (o) => o.calendar.some((c) => c.date === '2026-12-25' && c.start === '10:00' && c.minutes === 30) && o.notes.some((n) => /card/i.test(n)), good: (t) => t.trim().length > 5, need: 'what you have done' },
];
