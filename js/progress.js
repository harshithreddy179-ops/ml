// Everything the learner has done, kept in this browser only.
// The pure functions at the top have no DOM or storage in them, so they are unit tested.
import { LESSONS } from './data/curriculum.js';

const KEY = 'mindcraft:v1';
export const PACES = {
  light: { label: 'Light', hours: '1 to 2 hours a week', low: 1, high: 2 },
  steady: { label: 'Steady', hours: '4 to 6 hours a week', low: 4, high: 6 },
  intensive: { label: 'Intensive', hours: '10 or more hours a week', low: 10, high: 14 },
};
export const REVIEW_GAPS = [1, 3, 7, 16, 35]; // days until the next review, by box
const XP = { lesson: 50, quiz: 10, exercise: 20, lab: 20, project: 100 };

export const blank = () => ({ v: 1, theme: 'system', pace: 'light', daysPerWeek: 2, lessons: {}, quizzes: {}, exercises: {}, labs: {}, places: {}, bookmarks: [], events: [], last: null });

export const dayKey = (time = Date.now()) => {
  const d = new Date(time);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
};
export const addDays = (key, n) => {
  const [y, m, d] = key.split('-').map(Number);
  return dayKey(new Date(y, m - 1, d + n, 12).getTime());
};

/** Consecutive active days ending today, or yesterday if today has not started yet. */
export function streak(events, today = dayKey()) {
  const days = new Set(events.map((e) => dayKey(e.t)));
  let cursor = days.has(today) ? today : addDays(today, -1);
  let count = 0;
  while (days.has(cursor)) { count += 1; cursor = addDays(cursor, -1); }
  return count;
}

/** Distinct active days in the current Monday to Sunday week. */
export function daysThisWeek(events, today = dayKey()) {
  const [y, m, d] = today.split('-').map(Number);
  const monday = addDays(today, -((new Date(y, m - 1, d, 12).getDay() + 6) % 7));
  return new Set(events.map((e) => dayKey(e.t)).filter((k) => k >= monday && k <= today)).size;
}

/** Leitner boxes: a clean pass on a due review waits longer; a slip starts again tomorrow. */
export function schedule(previous, allCorrect, today = dayKey()) {
  if (!allCorrect) return { box: 1, due: addDays(today, REVIEW_GAPS[0]) };
  if (previous && today < previous.due) return { box: previous.box, due: previous.due };
  const box = Math.min((previous?.box || 0) + 1, REVIEW_GAPS.length);
  return { box, due: addDays(today, REVIEW_GAPS[box - 1]) };
}

const isObject = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
const ID = /^[a-z0-9][a-z0-9:._-]{0,79}$/;
const DAY = /^\d{4}-\d{2}-\d{2}$/;
const time = (x) => Number.isFinite(x) && x > 0 && x < 4e12;
const int = (x, lo, hi) => Number.isInteger(x) && x >= lo && x <= hi;

/** Accepts anything, returns a clean state or throws a readable error. Unknown fields are dropped. */
export function validate(raw) {
  if (!isObject(raw)) throw new Error('This file does not contain MINDCRAFT progress.');
  if (raw.v !== 1) throw new Error('This progress file is from a version this site does not understand.');
  const out = blank();
  if (['system', 'light', 'dark'].includes(raw.theme)) out.theme = raw.theme;
  if (Object.hasOwn(PACES, raw.pace)) out.pace = raw.pace;
  if (int(raw.daysPerWeek, 1, 7)) out.daysPerWeek = raw.daysPerWeek;
  const copy = (from, to, clean) => {
    if (!isObject(from)) return;
    for (const [id, value] of Object.entries(from).slice(0, 2000)) {
      const kept = ID.test(id) && clean(value);
      if (kept) to[id] = kept;
    }
  };
  copy(raw.lessons, out.lessons, (x) => isObject(x) && time(x.at) && { at: x.at });
  copy(raw.exercises, out.exercises, (x) => isObject(x) && time(x.at) && { at: x.at });
  copy(raw.labs, out.labs, (x) => isObject(x) && time(x.at) && { at: x.at });
  copy(raw.places, out.places, (x) => typeof x === 'string' && ID.test(x) && x);
  copy(raw.quizzes, out.quizzes, (x) =>
    isObject(x) && time(x.at) && int(x.score, 0, 100) && int(x.total, 1, 100) && x.score <= x.total && int(x.box, 1, 5) && DAY.test(x.due) &&
    { at: x.at, score: x.score, total: x.total, box: x.box, due: x.due });
  if (Array.isArray(raw.bookmarks)) out.bookmarks = [...new Set(raw.bookmarks.filter((x) => typeof x === 'string' && ID.test(x)))].slice(0, 500);
  if (Array.isArray(raw.events)) {
    const seen = new Set();
    for (const e of raw.events.slice(0, 5000)) {
      if (!isObject(e) || !Object.hasOwn(XP, e.type) || typeof e.id !== 'string' || !ID.test(e.id) || !time(e.t)) continue;
      const key = `${e.type}/${e.id}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.events.push({ t: e.t, type: e.type, id: e.id });
    }
    out.events.sort((a, b) => a.t - b.t);
  }
  if (typeof raw.last === 'string' && ID.test(raw.last)) out.last = raw.last;
  return out;
}

export const totalXp = (events) => events.reduce((sum, e) => sum + (XP[e.type] || 0), 0);

/* ---- live state ---- */
let state = blank();
let writable = true;
const listeners = new Set();

try {
  const text = localStorage.getItem(KEY);
  if (text) state = validate(JSON.parse(text));
} catch { /* unreadable: start fresh */ }
try { localStorage.setItem(`${KEY}:probe`, '1'); localStorage.removeItem(`${KEY}:probe`); } catch { writable = false; }

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); writable = true; } catch { writable = false; }
  listeners.forEach((fn) => fn(state));
}

export const get = () => state;
export const canSave = () => writable;
export const onChange = (fn) => { listeners.add(fn); return () => listeners.delete(fn); };
export const set = (patch) => { state = { ...state, ...patch }; save(); };

/** Records a first-time achievement. Returns the XP earned, or 0 if it was already earned. */
function record(type, id) {
  if (state.events.some((e) => e.type === type && e.id === id)) return 0;
  state.events.push({ t: Date.now(), type, id });
  return XP[type];
}

export const isDone = (id) => Object.hasOwn(state.lessons, id);
export function completeLesson(id) { state.lessons[id] = { at: Date.now() }; delete state.places[id]; const xp = record('lesson', id); save(); return xp; }
export function uncompleteLesson(id) { delete state.lessons[id]; save(); }
export function finishQuiz(id, score, total, correctIds) {
  const next = schedule(state.quizzes[id], score === total);
  state.quizzes[id] = { at: Date.now(), score, total, ...next };
  let xp = 0;
  for (const q of correctIds) xp += record('quiz', `${id}:${q}`);
  save();
  return { xp, due: next.due };
}
export function solveExercise(id) { state.exercises[id] = { at: Date.now() }; const xp = record('exercise', id); save(); return xp; }
export const projectDone = (id) => state.events.some((e) => e.type === 'project' && e.id === id);
export function finishProject(id) { const xp = record('project', id); save(); return xp; }
export function labMilestone(id) {
  if (Object.hasOwn(state.labs, id)) return 0;
  state.labs[id] = { at: Date.now() };
  const xp = record('lab', id);
  save();
  return xp;
}
export function toggleBookmark(id) {
  state.bookmarks = state.bookmarks.includes(id) ? state.bookmarks.filter((b) => b !== id) : [...state.bookmarks, id];
  save();
  return state.bookmarks.includes(id);
}
export const exportJson = () => JSON.stringify({ ...state, exportedAt: new Date().toISOString() }, null, 2);
export function importJson(text) {
  if (text.length > 2_000_000) throw new Error('This file is too large to be a progress file.');
  let raw;
  try { raw = JSON.parse(text); } catch { throw new Error('This file is not valid JSON.'); }
  state = validate(raw);
  save();
}
export function resetAll() { state = { ...blank(), theme: state.theme }; save(); }
export const dueReviews = (today = dayKey()) => LESSONS.filter((l) => state.quizzes[l.id] && state.quizzes[l.id].due <= today);
export const nextLesson = () => LESSONS.find((l) => !isDone(l.id)) || null;

/** Remembers the section a reader has reached. The first section is not worth remembering. */
export function keepPlace(id, section) {
  if (isDone(id) || (state.places[id] || null) === section) return;
  if (section) state.places[id] = section; else delete state.places[id];
  save();
}
/** The address of a lesson, at the section where the reader stopped. */
export const lessonHref = (id) => `#/learn/${id}${state.places[id] ? `/${state.places[id]}` : ''}`;
/** Where to go on: the lesson opened last if it is unfinished, otherwise the next unfinished one after it. */
export function resume() {
  const at = Math.max(0, LESSONS.findIndex((l) => l.id === state.last));
  const lesson = [...LESSONS.slice(at), ...LESSONS.slice(0, at)].find((l) => !isDone(l.id));
  if (!lesson) return null;
  return { lesson, started: state.last !== null, section: state.places[lesson.id] || null, href: lessonHref(lesson.id) };
}
/** How much of a list of lessons is finished. */
export const tally = (lessons) => ({ done: lessons.filter((l) => isDone(l.id)).length, all: lessons.length });

export const LAB_GOALS = {
  'regression:converged': ['Rolled to the bottom', 'Train the regression lab until gradient descent settles at the best line'],
  'regression:diverged': ['Broke it on purpose', 'Raise the learning rate until the regression lab blows up'],
  'regression:byhand': ['Fitted by hand', 'Get within 5% of the best possible error using only the sliders'],
  'boundary:beat': ['Out-drew the machine', 'Match or beat the trained classifier’s accuracy by dragging the line yourself'],
  'sorter:sorted': ['A good eye', 'Recognise eight of the ten situations on the first try'],
  'cleaner:clean': ['Clean data', 'Repair every fault in the messy table'],
  'vectors:right': ['At right angles', 'Find a dot product of exactly zero'],
  'matrix:flat': ['Flattened the plane', 'Find a matrix that cannot be undone'],
  'hills:race': ['Three ways down', 'Compare three optimizers from the same starting point'],
  'bayes:trust': ['A test you can trust', 'For a condition no more common than 1%, make 90% of positive results correct'],
  'classifiers:beyond': ['Beyond a line', 'Paint data that defeats a straight line, then find a model that learns it'],
  'tree:grown': ['A working tree', 'Grow a tree that is right on at least 85% of new points'],
  'kmeans:stuck': ['A bad start', 'Catch K-means settling in a poor arrangement'],
  'pca:found': ['First component', 'Find the best line by hand'],
  'overfit:tamed': ['Tamed', 'Keep a curve of degree 10 or more calm with a penalty'],
  'folds:leak': ['Skill from nothing', 'Score over 75% on labels that are coin tosses'],
  'cutoff:cheap': ['Cheapest threshold', 'In the lesson on thresholds, find the cut-off that costs least'],
  'words:disguise': ['Good disguise', 'Slip a spam word past the filter'],
  'descent:trapped': ['Stuck in the wrong valley', 'Settle in the shallower valley of the two-valley curve'],
};
export function badges(st = state) {
  const list = Object.entries(LAB_GOALS).map(([id, [title, how]]) => ({ title, how, got: Object.hasOwn(st.labs, id) }));
  const done = Object.keys(st.lessons).length;
  list.unshift({ title: 'First lesson', how: 'Complete any lesson', got: done >= 1 });
  list.push({ title: 'Came back for more', how: 'Pass a scheduled review of a quiz', got: Object.values(st.quizzes).some((q) => q.box >= 2) });
  list.push({ title: 'Built something', how: 'Finish any project', got: st.events.some((e) => e.type === 'project') });
  list.push({ title: 'Fifty problems', how: 'Solve fifty practice problems', got: Object.keys(st.exercises).filter((k) => k.startsWith('practice:')).length >= 50 });
  list.push({ title: 'Worked it out', how: 'Solve three exercises', got: Object.keys(st.exercises).length >= 3 });
  return list;
}
