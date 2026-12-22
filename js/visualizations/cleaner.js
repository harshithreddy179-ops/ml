// A small dirty table. Each button is one real pandas step; the order you choose matters.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { button } from './kit.js';

const RAW = [['Asha', ' pune', '23', '410'], ['Ravi', 'Delhi', '31', '520'], ['Ravi', 'delhi ', '31', '520'], ['Meena', 'Pune', 'n/a', '390'], ['John', 'PUNE', '27', ''], ['Sara', 'Delhi', '290', '610'], ['Imran', 'delhi', '35', '480']];
const COLS = ['name', 'city', 'age', 'spend'];
const median = (v) => { const s = [...v].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const STEPS = {
  text: ['Tidy the city names', 'df["city"] = df["city"].str.strip().str.title()', (rows) => rows.map((r) => [r[0], r[1].trim().toLowerCase().replace(/^./, (c) => c.toUpperCase()), r[2], r[3]])],
  numbers: ['Turn text into numbers', 'df["age"] = pd.to_numeric(df["age"], errors="coerce")\ndf["spend"] = pd.to_numeric(df["spend"], errors="coerce")', (rows) => rows.map((r) => [r[0], r[1], ...r.slice(2).map((v) => (typeof v === 'string' ? (v.trim() !== '' && Number.isFinite(Number(v)) ? Number(v) : null) : v))])],
  range: ['Blank out impossible ages', 'df.loc[df["age"] > 120, "age"] = np.nan', (rows) => rows.map((r) => [r[0], r[1], r[2] > 120 ? null : r[2], r[3]]), 'numbers'],
  copies: ['Drop repeated rows', 'df = df.drop_duplicates()', (rows) => rows.filter((r, i) => rows.findIndex((q) => JSON.stringify(q) === JSON.stringify(r)) === i)],
  fill: ['Fill gaps with the median', 'df = df.fillna(df.median(numeric_only=True))', (rows) => { const m = [2, 3].map((c) => median(rows.map((r) => r[c]).filter((v) => v !== null))); return rows.map((r) => [r[0], r[1], r[2] ?? m[0], r[3] ?? m[1]]); }, 'numbers'],
};
/** What is still wrong, judged against the cleaned truth. */
export function faults(rows) {
  const out = [], cities = new Set(rows.map((r) => r[1]));
  if (cities.size > 2) out.push(`${cities.size} spellings of 2 cities`);
  if (rows.some((r) => typeof r[2] === 'string')) out.push('numbers stored as text');
  if (rows.some((r) => Number(r[2]) > 120)) out.push('an age of 290');
  if (rows.filter((r) => r[0] === 'Ravi').length > 1) out.push('Ravi counted twice');
  const gaps = rows.flat().filter((v) => v === null).length;
  if (gaps) out.push(`${gaps} missing ${gaps === 1 ? 'value' : 'values'}`);
  return out;
}
export const run = (names) => names.reduce((rows, n) => STEPS[n][2](rows), RAW);

export default function cleaner() {
  let done = [], refused = '';
  const table = h('div', { class: 'table', tabindex: 0 }), code = h('pre', { tabindex: 0 }), say = h('p', { class: 'status', role: 'status' }), list = h('ul', { class: 'faults' }), tools = h('div', { class: 'stack' });
  function press(name) {
    const need = STEPS[name][3];
    if (need && !done.includes(need)) { refused = name === 'fill' ? 'A median needs numbers, and these columns still hold text. pandas would find nothing to fill.' : 'These ages are text. Comparing text with 120 raises a TypeError.'; draw(); return; }
    refused = ''; done = [...done, name]; draw();
    if (!faults(run(done)).length && labMilestone('cleaner:clean')) toast('Clean data', 'Every problem dealt with.');
  }
  function draw() {
    const rows = run(done), before = run(done.slice(0, -1)), bad = faults(rows);
    const mean = rows.every((r) => typeof r[2] !== 'string') ? rows.reduce((a, r) => a + (r[2] ?? 0), 0) / rows.filter((r) => r[2] !== null).length : null;
    swap(table, h('table', { class: 'data' }, h('thead', {}, h('tr', {}, COLS.map((c) => h('th', { scope: 'col' }, c)))), h('tbody', {}, rows.map((r, i) => h('tr', {}, r.map((v, c) => h('td', { class: `${v === null ? 'hole' : ''} ${typeof v === 'number' ? 'num' : ''} ${done.length && before.length === rows.length && before[i][c] !== v ? 'new' : ''}` }, v === null ? 'NaN' : typeof v === 'string' && c > 0 ? `'${v}'` : v)))))));
    swap(list, bad.length ? bad.map((b) => h('li', {}, b)) : h('li', { class: 'ok' }, 'Nothing obvious left'));
    code.textContent = done.length ? done.map((n) => STEPS[n][1]).join('\n') : '# your steps appear here as pandas code';
    say.textContent = refused || (!done.length ? 'Seven rows from an order form. Quote marks show values that are still text. Fix the table in any order you like.' : bad.length ? `${rows.length} rows left${mean ? `, average age ${mean.toFixed(1)}` : ''}.` : `Clean: ${rows.length} people with an average age of ${mean.toFixed(1)}. The two filled values are guesses, so note them down.`);
    swap(tools, Object.entries(STEPS).map(([id, [label]]) => h('button', { type: 'button', class: 'btn', disabled: done.includes(id) && id !== 'copies', onclick: () => press(id) }, label)), h('div', { class: 'btn-row' }, button('Undo', () => { done = done.slice(0, -1); refused = ''; draw(); }, 'quiet'), button('Start again', () => { done = []; refused = ''; draw(); }, 'quiet')));
  }
  draw();
  return { el: h('div', { class: 'descent' }, h('div', { class: 'cell' }, table, h('div', { class: 'code' }, code)), h('div', { class: 'side' }, h('p', { class: 'lab-name' }, 'Still wrong'), list, say, tools)), destroy() {} };
}
