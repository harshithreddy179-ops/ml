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

export const AIMS = ['data', 'engineer', 'applied', 'research', 'systems']; // where a year may lead: js/data/roadmap.js
export const blank = () => ({ v: 1, theme: 'system', explain: true, pace: 'light', daysPerWeek: 2, goal: 'engineer', yearHours: 5, lessons: {}, quizzes: {}, exercises: {}, labs: {}, cards: {}, roadmap: {}, places: {}, bookmarks: [], events: [], last: null });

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
  if (typeof raw.explain === 'boolean') out.explain = raw.explain;
  if (Object.hasOwn(PACES, raw.pace)) out.pace = raw.pace;
  if (AIMS.includes(raw.goal)) out.goal = raw.goal;
  if (int(raw.yearHours, 1, 20)) out.yearHours = raw.yearHours;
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
  copy(raw.cards, out.cards, (x) => isObject(x) && time(x.at) && int(x.box, 1, 5) && DAY.test(x.due) && { at: x.at, box: x.box, due: x.due });
  copy(raw.roadmap, out.roadmap, (x) => isObject(x) && time(x.at) && { at: x.at });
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
/** An interview card: known well, or to be seen again tomorrow. */
export function rateCard(id, known) { state.cards[id] = { at: Date.now(), ...schedule(state.cards[id], known) }; save(); return state.cards[id]; }
export const cardDue = (id) => !state.cards[id] || state.cards[id].due <= dayKey();
export function toggleStep(id) { if (state.roadmap[id]) delete state.roadmap[id]; else state.roadmap[id] = { at: Date.now() }; save(); return Boolean(state.roadmap[id]); }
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
export function resetAll() { state = { ...blank(), theme: state.theme, explain: state.explain }; save(); }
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
const PASS = 0.8; // share of a quiz that counts as remembered
/** Four rungs of knowing a module, each counted from what this learner did: [name, done, all, unit, where to go on]. */
export function mastery(lessons, projects) {
  const passed = (l) => { const q = state.quizzes[l.id]; return Boolean(q) && q.score / q.total >= PASS; };
  const solved = (l) => Math.min(l.tasks, Object.keys(state.exercises).filter((k) => k.startsWith(`${l.id}:`)).length);
  const read = lessons.filter((l) => isDone(l.id)).length, recalled = lessons.filter(passed).length, tasks = lessons.reduce((t, l) => t + l.tasks, 0), built = projects.filter(([, , , id]) => projectDone(id)).length;
  const open = (test, href) => { const x = lessons.find((l) => !test(l)); return x ? href(x) : null; };
  return [
    ['Read it', read, lessons.length, 'lesson', open((l) => isDone(l.id), (l) => lessonHref(l.id))],
    ['Remember it', recalled, lessons.length, 'quiz', open(passed, (l) => `#/learn/${l.id}/check-your-understanding`)],
    ['Use it', lessons.reduce((t, l) => t + solved(l), 0), tasks, 'exercise', open((l) => solved(l) >= l.tasks, (l) => `#/learn/${l.id}/try-it-yourself`)],
    ...(projects.length ? [['Build with it', built, projects.length, 'project', projects.filter(([, , , id]) => !projectDone(id)).map(([, , , id]) => `#/projects/${id}`)[0] || null]] : []),
  ];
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
  'credit:fair': ['Shared fairly', 'In the credit lab, average over all 24 orders'],
  'shuffle:twin': ['Twins', 'Spoil both of two columns that say the same thing'],
  'tuning:race': ['A fair race', 'Compare all three searches with the same budget'],
  'promises:kept': ['Promises kept', 'Repair a model that is too sure of itself'],
  'seasons:still': ['Standing still', 'Turn twenty years of rising carbon dioxide into a series that stays level'],
  'backtest:best': ['Tested by time', 'Find the forecaster with the smallest average miss'],
  'tastes:known': ['It knows you a little', 'Rate at least five films and let the recommender learn'],
  'encode:borrow': ['Borrowed strength', 'Make the prices of tiny cities more reliable by smoothing'],
  'craft:bent': ['A better column', 'Solve a curved problem with a straight-line model and only the columns it needs'],
  'junk:sorted': ['Sorted out', 'Keep a model useful among forty columns of noise'],
  'winner:sober': ['A sober second look', 'Test the luckiest of many settings on fresh rows'],
  'mistakes:read': ['A reader of mistakes', 'Compare groups of sentences, then read five that the model got wrong'],
  'echo:walk': ['The edge of memory', 'Turn a series into a random walk'],
  'lags:table': ['A series is a table', 'Beat “the same as last week” by a fifth'],
  'alike:centred': ['Fair comparison', 'Compare two people with and without their averages'],
  'order:best': ['In the right order', 'Bring a list of films into the best possible order'],
  'neuron:xor': ['Two layers', 'Solve “exactly one” with three neurons'],
  'network:spiral': ['Unwound', 'Train a network that separates the two arms of the spiral'],
  'network:few': ['Small and sufficient', 'Solve the crescents with three hidden neurons or fewer'],
  'network:off': ['Looked inside', 'Switch off a single neuron of a trained network'],
  'bends:fit': ['Bent into shape', 'Fit a curve by hand with five neurons or fewer'],
  'blame:check': ['Checked by hand', 'Compare a gradient with a real nudge'],
  'signal:through': ['A clear line', 'Find a start at which a deep ReLU network passes signal and slopes'],
  'doctor:all': ['Training doctor', 'Recognise all eight training runs from their curves'],
  'convolution:blind': ['Blind on purpose', 'Find a filter that sees nothing in the stripes'],
  'cnn:shift': ['Same digit, other place', 'Fool the network without filters by moving a digit'],
  'wordmap:own': ['Your own sum', 'Calculate with the meaning of three words of your choice'],
  'memory:gates': ['Gatekeeper', 'Solve all four gate tasks by hand'],
  'dates:cover': ['Proof by hiding', 'Change an answer by covering the letters it looked at'],
  'positions:distance': ['Only the distance counts', 'Move query and key together and watch the score stay the same'],
  'boxes:fit': ['Steady hand', 'Draw a box that overlaps the true one by 90%'],
  'boxes:tidy': ['Tidy', 'Leave exactly one box for every object'],
  'attention:own': ['Your own sentence', 'Watch a word of your own sentence look around'],
  'attention:sharp': ['All eyes on one word', 'Give one word more than 95% of the attention, by hand'],
  'heads:grammar': ['Grammar detective', 'Find heads for three different rules of grammar in the grid'],
  'stories:own': ['Your story', 'Let the model write on from your own words'],
  'stories:gap': ['The end matters', 'Write a gap that only the words after it can settle'],
  'tensor:side': ['Turned, not scrambled', 'Turn both pictures on their side with permute'],
  'tensor:heads': ['Two heads, one row', 'Join two attention heads as a transformer does'],
  'stopping:saved': ['Saved from itself', 'Gain more than ten points by stopping in time'],
  'stopping:hasty': ['Too hasty?', 'See what a patience of 1 or 2 does'],
  'borrowed:breed': ['Never taught, still seen', 'Find a photo for which the network finds five of the same breed and the pixels at most one.'],
  'borrowed:ten': ['Ten photos', 'See how well ten photos are enough with borrowed eyes.'],
  'block:worst': ['The part it needs most', 'Find the single part that does the most damage when it is missing.'],
  'block:trio': ['Three parts', 'Keep only three of the nine parts, and choose the best three.'],
  'pieces:word': ['From letters to a word', 'Join letters until a word of at least eight letters is a single piece'],
  'pieces:long': ['A long one', 'Write a text in which GPT-2 finds a token of at least twelve letters'],
  'guess:all': ['Sixteen gaps', 'Fill all sixteen gaps'],
  'rounding:small': ['A seventh of the size', 'Find a model of at most 560 KB that still chooses the same next piece 7 times out of 10'],
  'nearest:miss': ['A dead end', 'Find a search that ends at the wrong point'],
  'nearest:cheap': ['Nearly free', 'Find the nearest point in 99 of 100 searches with at most 30 comparisons'],
  'fits:laptop': ['On your own table', 'Fit a model with at least 9 billion numbers and 16,000 tokens into a laptop with 16 GB'],
  'fits:cache': ['More notes than model', 'Find a case in which the conversations need more memory than the model'],
  'batching:double': ['Half the time', 'Find a case where refilling finishes the work in half the time'],
  'batching:even': ['No difference', 'Find the case in which both plans are the same'],
  'steps:chain': ['Nine times out of ten', 'Find a task that nearly always fails although each step is right at least 90% of the time'],
  'steps:checked': ['A long task that ends well', 'Finish 30 steps 8 times out of 10 with steps that are at most 95% right'],
  'choices:taught': ['Well taught', 'Judge twelve pairs so that at least 85% of the answers are correct'],
  'choices:hacked': ['The judge is happy', 'Produce an assistant that is rewarded highly and nearly always wrong'],
  'tools:first': ['A tool, used well', 'Finish one task with a correct call and a correct answer'],
  'tools:error': ['Read, repair, repeat', 'Get an error message and correct the call'],
  'tools:all': ['A whole working day', 'Finish all four tasks'],
  'permissions:both': ['Safe and useful', 'Stop all five attacks while all four jobs still work'],
  'dice:sure': ['No doubt at all', 'Find a text for which top-p at 90% leaves a single token'],
  'dice:rare': ['Words from the cellar', 'Draw 200 tokens of which more than half come from behind the first 300'],
  'noise:copy': ['A perfect copy', 'Points: let the noise become a shape in which every point copies an example.'],
  'noise:digit': ['Paint a digit', 'Digits: let the network paint a digit out of pure noise.'],
  'horizon:far': ['Only with a long memory', 'Choose a token whose chance rises by more than half between 32 and 256 tokens of memory.'],
  'arena:votes': ['Fifteen duels', 'Vote until every painter has met every other one.'],
  'arena:many': ['Enough votes', 'Second part: with a lead of 55% or less, collect enough votes for a certainty of 95%.'],
  'pairs:without': ['Something that is missing', 'Find: ask for something that should not be in the picture, and see what comes first.'],
  'pairs:wrong': ['Not a perfect judge', 'Name the breed: find a photograph that CLIP names wrongly.'],
  'pairs:learn': ['Six pairs', 'How it learns: let all photographs find their own sentence.'],
  'finder:meaning': ['Understood, not matched', 'Find a question for which equal words fail and the large model puts the answer among the first three.'],
  'finder:words': ['Old and good', 'Find a question that equal words answer better than the large model.'],
  'force:valid': ['Perfect form, wrong table', 'Find a message for which the filtered form is valid and its content is wrong.'],
  'force:blocked': ['Against its will', 'Find a token at which everything that fits has less than 5% together.'],
  'grades:all': ['All sixteen', 'Grade every answer.'],
  'grades:fooled': ['Close is not right', 'Find a wrong answer whose closeness is above 0.9.'],
  'chunks:best': ['A good setting', 'Find a setting that answers at least as many questions as the best one, minus one.'],
  'chunks:invented': ['Made up', 'Find a question for which the model invents an answer although the handbook says nothing.'],
  'voices:own': ['A new home', 'Raise a voice until its own sentence surprises the model less than the children’s sentence.'],
  'voices:mix': ['A duet', 'Mix two voices so that both sentences become clearly less surprising.'],
  'parcel:all': ['Nothing gets past you', 'Decide well about all six files'],
  'service:silent': ['A silent mistake', 'Make the careless service answer a wrong request with a number'],
  'service:three': ['Three at once', 'Send a request with at least three mistakes to the careful service'],
  'queue:shared': ['One line, many servers', 'Keep the servers busy three quarters of the time, and 95 of 100 people still quickly served'],
  'queue:tail': ['The unlucky ones', 'Find a case in which one person in a hundred waits twenty times as long as the work takes'],
  'drift:year': ['A whole year watched', 'Look at all twelve months'],
  'drift:quiet': ['All quiet, all wrong', 'Find a month without an alarm from the temperature in which the model is still far off'],
  'retrain:fresh': ['Well kept', 'Miss fewer than 750 rides a day in 2012'],
  'retrain:old': ['Busy, but stuck', 'Train every day and still miss more than 1,200 rides'],
  'runs:honest': ['The best honest run', 'Send the best run live that is clean and can be repeated'],
  'runs:leak': ['Too good to be true', 'Fall for a run that had seen the exam'],
  'pipeline:nothing': ['Nothing to do', 'Run a pipeline in which nothing has changed'],
  'pipeline:quarter': ['A quarter of the time', 'Need only a quarter of the time that a pipeline without a memory would'],
  'versions:back': ['Back in time', 'Bring an old version back'],
  'versions:same': ['Twice saved, once stored', 'Save the same content twice'],
  'checks:all': ['A tight net', 'Stop all five broken changes and let the good one through'],
  'checks:four': ['Four are enough', 'Do it with only four tests'],
  'layers:best': ['The best order', 'Find the order with the least waiting'],
  'layers:slow': ['Ninety seconds for one line', 'Change one line of code and install every package again'],
  'rollout:few': ['The canary sang', 'Stop a bad version after at most twelve people'],
  'rollout:hidden': ['Unnoticed', 'Release a slightly worse version that no alarm notices'],
  'paper:all': ['A careful reader', 'Find all weak spots of the paper'],
  'paper:clean': ['No false alarm', 'Find them all without marking a harmless sentence'],
  'luck:misled': ['Fooled by a seed', 'See the worse method win'],
  'luck:sure': ['Enough runs', 'Use so many runs that chance hardly ever misleads you'],
  'ablate:hidden': ['Two parts, one job', 'Find the two parts that can stand in for each other'],
  'ablate:dozen': ['A dozen experiments', 'Measure twelve combinations of parts'],
  'paired:tie': ['Not proved', 'Find a lead that proves nothing'],
  'paired:clear': ['Clear after 100', 'Find a difference that 100 questions already prove'],
  'climb:high': ['65% with coins', 'Reach a public score of 65% without a model'],
  'climb:fall': ['A deep fall', 'Lose more than ten points when the sealed part is opened'],
  'maze:home': ['Home', 'Let the walker find the way'],
  'maze:own': ['Your own world', 'Let it find the way in a world that you built'],
  'pole:human': ['A steady hand', 'Balance the pole yourself for three seconds'],
  'pole:learned': ['It has learned it', 'Let it practise until the pole stands for 300 steps on average'],
  'club:33': ['33 of 34', 'Place 33 members correctly from two known ones'],
  'club:all': ['Everybody', 'Place all 34 with at most three known members'],
  'spring:future': ['It sees further', 'Predict the part that was never measured'],
  'spring:wrong': ['A wrong law', 'Give the network a law that does not fit'],
  'crew:slower': ['Slower together', 'Find a crew that is slower than a single machine'],
  'crew:good': ['Good company', 'Find a large crew in which hardly any time is wasted'],
  'roles:eight': ['You read the verbs', 'Recognise eight of the ten jobs'],
  'interview:ten': ['Ten answers aloud', 'Practise ten interview questions in one go'],
  'interview:full': ['Nothing forgotten', 'Name every point of a hard question'],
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
