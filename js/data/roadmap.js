// One honest year: what fits into twelve months at a given pace, for five directions.
// Hours are our own planning estimates, not measurements.
import { MODULES } from './curriculum.js';

export const GOALS = {
  data: { name: 'Data scientist', line: 'Questions, analysis, experiments, explaining results' },
  engineer: { name: 'ML engineer', line: 'Models as dependable software' },
  applied: { name: 'Applied scientist', line: 'New methods for the problem of a product' },
  research: { name: 'Researcher', line: 'Questions that nobody has answered yet' },
  systems: { name: 'ML systems engineer', line: 'Training and answering, fast and cheap' },
};

const mod = (n, part = 1, extra = '') => { const m = MODULES[n - 1]; return { id: m.id, kind: 'learn', title: `${m.title}${extra}`, hours: Math.round(m.hours * part), href: `#/courses/${m.id}`, why: m.why }; };
const build = (id, title, hours, href, why) => ({ id, kind: 'build', title, hours, href, why });
const show = (id, title, hours, href, why) => ({ id, kind: 'show', title, hours, href, why });

const START = [mod(1), mod(2), build('r:first', 'Two small projects of your choice from the beginner list', 8, '#/projects', 'The first time that nobody tells you the next line.'), mod(3, 0.5, ', the first half'), mod(4), mod(5), mod(6),
  build('r:titanic', 'Titanic or house prices, from the raw file to a tested model', 8, '#/projects/titanic', 'A complete round: question, data, model, honest test.'), show('r:git', 'Learn Git, and put this project online with a README', 8, '#/learn/portfolio', 'From now on, everything you build can be seen.')];
const OWN = build('r:own', 'Your own question with your own data, small but complete', 24, '#/learn/portfolio', 'The project that others will ask you about.');
const SHOW = show('r:write', 'Write one page about each finished project', 6, '#/learn/portfolio', 'Writing shows you what you have not understood.');
const TALK = show('r:talk', 'Interview practice: twenty minutes, twice a week', 16, '#/playground/interview', 'Knowing something and saying it aloud are two abilities.');

const ROUTES = {
  data: [mod(7), show('r:sql', 'Learn SQL on the side, until joins and groups feel easy', 15, '#/learn/jobs-in-ml', 'Most company data lives in databases. This site does not teach SQL.'), mod(10), mod(8), mod(9), build('r:churn', 'Customer churn, with a recommendation in plain words', 8, '#/projects/customer-churn', 'The result is a decision, not a score.'), OWN, SHOW, TALK, mod(11), mod(12)],
  engineer: [mod(7), mod(10), mod(21), show('r:code', 'Read and repair code of others: one small contribution', 12, '#/learn/open-source-and-kaggle', 'This is half of the job.'), mod(22), build('r:pipeline', 'The end-to-end pipeline project', 16, '#/projects/end-to-end-pipeline', 'Everything from the raw file to an alarm.'), OWN, SHOW, TALK, mod(13), mod(14), mod(19)],
  applied: [mod(7), mod(10), mod(3, 0.5, ', the second half'), mod(13), mod(14), mod(17), mod(23), build('r:repro', 'Reproduce a published result', 24, '#/projects/reproduce-a-paper', 'Nothing teaches reading papers like rebuilding one.'), OWN, SHOW, TALK, mod(18)],
  research: [mod(3, 0.5, ', the second half'), mod(7), mod(10), mod(13), mod(14), mod(23), build('r:repro', 'Reproduce a published result', 24, '#/projects/reproduce-a-paper', 'Nothing teaches reading papers like rebuilding one.'), mod(17), build('r:variation', 'Design and test a small variation of your own', 30, '#/projects/a-new-variation', 'Your first own result, even if it is “it does not help”.'), show('r:letter', 'Write it up in four pages, and ask a researcher for criticism', 12, '#/learn/open-source-and-kaggle', 'A question with a finished piece of work gets answers.')],
  systems: [mod(13), mod(14), show('r:cpp', 'C++ or Rust: profile and speed up one small program', 20, '#/learn/jobs-in-ml', 'Measure first, then change. This site does not teach it.'), mod(17), mod(20), mod(21), mod(22), build('r:serve', 'Serve a model, and measure its slowest 1%', 14, '#/learn/batch-and-live', 'Numbers before opinions.'), show('r:code', 'Read and repair code of others: one small contribution', 12, '#/learn/open-source-and-kaggle', 'Fast code is mostly read, not written.'), OWN, SHOW, TALK],
};

/** Months 1 to 12, and what does not fit any more. `perWeek` is hours. */
export function year(goal, perWeek) {
  const month = (perWeek * 52) / 12, months = Array.from({ length: 12 }, () => []), later = []; let used = 0;
  for (const step of [...START, ...ROUTES[goal]]) {
    const from = Math.floor(used / month), to = Math.min(11, Math.floor((used + step.hours - 0.001) / month));
    if (used + step.hours > month * 12 + 0.5) { later.push(step); used = Infinity; continue; }
    months[from].push({ ...step, until: to }); used += step.hours;
  }
  return { months, later, hours: [...START, ...ROUTES[goal]].reduce((t, x) => t + x.hours, 0) };
}
