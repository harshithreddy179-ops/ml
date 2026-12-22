import { h, swap, plural, toast } from '../dom.js';
import * as progress from '../progress.js';
import { LESSONS, MODULES, lessonById, lessonsOf } from '../data/curriculum.js';
import { masteryLadder } from '../nav.js';
import { PRACTICE } from '../data/practice-topics.js';
import { projectById } from '../data/projects.js';
import { segmented } from '../visualizations/kit.js';

const NAMES = { lesson: 'Finished a lesson', quiz: 'Answered a quiz question first try', exercise: 'Solved an exercise', lab: 'Made a discovery in a lab', project: 'Finished a project' };
const about = (e) => {
  if (e.type === 'lab') return progress.LAB_GOALS[e.id]?.[0] || e.id;
  if (e.type === 'project') return projectById(e.id)?.title || e.id;
  const [first, topic] = e.id.split(':');
  if (first === 'practice') return `Practice: ${PRACTICE.find(([id]) => id === topic)?.[1] || topic}`;
  return lessonById(first)?.title || e.id;
};

export default function view({ onDestroy }) {
  const el = h('div', { class: 'wrap page' });
  const draw = () => {
    const st = progress.get(), today = progress.dayKey();
    const run = progress.streak(st.events), week = progress.daysThisWeek(st.events), due = progress.dueReviews(), at = progress.resume();
    const done = LESSONS.filter((l) => progress.isDone(l.id)).length;
    const begun = MODULES.filter((m) => lessonsOf(m.id).some((l) => progress.isDone(l.id) || st.quizzes[l.id] || Object.keys(st.exercises).some((k) => k.startsWith(`${l.id}:`))));
    const file = h('input', { type: 'file', accept: 'application/json,.json', class: 'sr', id: 'import-file', tabindex: -1, 'aria-label': 'Progress file', onchange: async () => {
      const chosen = file.files[0];
      if (!chosen) return;
      try { progress.importJson(await chosen.text()); document.dispatchEvent(new CustomEvent('themechange')); toast('Progress imported', 'Your earlier work is back.'); } catch (error) { note.textContent = error.message; }
    } });
    const note = h('p', { class: 'verdict bad', role: 'alert' });
    const save = () => {
      const url = URL.createObjectURL(new Blob([progress.exportJson()], { type: 'application/json' }));
      const a = h('a', { href: url, download: `mindcraft-progress-${today}.json` }); a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    let sure = false;
    const wipe = h('button', { type: 'button', class: 'btn quiet', onclick: () => { if (!sure) { sure = true; wipe.textContent = 'Press again to erase everything'; return; } progress.resetAll(); toast('Progress erased', 'You are back at the beginning.'); } }, 'Erase my progress');

    swap(el,
      h('header', { class: 'page-head' }, h('h1', {}, 'My progress'), h('p', {}, st.events.length ? 'What you have done, what is due, and what to do next.' : 'Nothing here yet. Finish a lesson, answer a quiz or make a discovery in a lab, and it will show up.')),
      !progress.canSave() && h('p', { class: 'where' }, 'This browser is not letting the site save anything. Export your progress before you close the tab.'),
      h('div', { class: 'where' }, h('p', {}, due.length ? [h('b', {}, `${plural(due.length, 'quiz', 'quizzes')} due for review. `), 'Recalling something just as it starts to fade is what makes it stick.'] : at ? [h('b', {}, at.started ? 'Continue with: ' : 'Next: '), at.lesson.title, '. ', at.lesson.summary] : [h('b', {}, 'Every open lesson is done. '), 'Reviews will appear here when they are due.']),
        due.length ? h('a', { class: 'btn primary', href: `#/learn/${due[0].id}/check-your-understanding` }, 'Review now') : at && h('a', { class: 'btn primary', href: at.href }, at.started ? 'Continue' : 'Start')),
      h('dl', { class: 'reads wide' }, [['Lessons finished', `${done} of ${LESSONS.length}`], ['Experience', `${progress.totalXp(st.events)} XP`], ['Streak', plural(run, 'day')], ['This week', `${week} of ${plural(st.daysPerWeek, 'day')}`]].map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', { class: 'num' }, v)))),
      begun.length > 0 && h('section', { class: 'standing' }, h('h2', {}, 'How well you know each module'), h('p', { class: 'fine' }, 'A quiz counts as remembered from 80% on. Every step is a link to what is still missing.'), begun.map((m) => h('div', {}, h('h3', {}, h('a', { href: `#/courses/${m.id}` }, m.title)), masteryLadder(m)))),
      h('div', { class: 'prog-grid' },
        h('section', {}, h('h2', {}, 'Lessons and quizzes'), h('ul', { class: 'prog-list' }, LESSONS.map((l) => {
          const q = st.quizzes[l.id];
          return h('li', {}, h('a', { href: progress.lessonHref(l.id) }, l.title), h('span', {}, progress.isDone(l.id) ? 'Finished' : 'Not finished', q ? ` · quiz ${q.score}/${q.total} · ${q.due <= today ? 'review due now' : `review on ${q.due}`}` : ' · quiz not taken'), h('div', { class: 'meter', role: 'img', 'aria-label': `Memory strength ${q ? q.box : 0} of 5` }, h('i', { style: { width: `${((q ? q.box : 0) / 5) * 100}%` } })));
        })), h('p', { class: 'fine' }, 'The bar is memory strength. It grows only when you pass a review on or after its date.')),
        h('section', {}, h('h2', {}, 'Weekly goal'), h('p', {}, 'How many days a week do you want to learn something? Small and steady beats large and abandoned.'), segmented({ label: 'Days per week', value: String(st.daysPerWeek), options: [1, 2, 3, 4, 5, 6, 7].map((n) => [String(n), String(n)]), onchange: (n) => progress.set({ daysPerWeek: Number(n) }) }).el, h('div', { class: 'meter', role: 'img', 'aria-label': `${week} of ${st.daysPerWeek} days` }, h('i', { style: { width: `${Math.min(1, week / st.daysPerWeek) * 100}%` } })),
          h('h2', {}, 'Bookmarks'), st.bookmarks.length ? h('ul', {}, st.bookmarks.map(lessonById).filter(Boolean).map((l) => h('li', {}, h('a', { href: `#/learn/${l.id}` }, l.title)))) : h('p', {}, 'None yet. There is a bookmark button at the top of every lesson.')),
        h('section', { class: 'full' }, h('h2', {}, 'Achievements'), h('ul', { class: 'goals cols' }, progress.badges(st).map((b) => h('li', { class: b.got ? 'got' : null }, h('span', { class: 'mk', 'aria-hidden': 'true' }, b.got ? '✓' : ''), h('div', {}, h('b', {}, b.title, b.got && h('span', { class: 'sr' }, ' (earned)')), h('span', {}, b.how)))))),
        h('section', {}, h('h2', {}, 'History'), st.events.length ? h('ol', { class: 'history' }, st.events.slice(-12).reverse().map((e) => h('li', {}, h('time', {}, new Date(e.t).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })), h('span', {}, h('b', {}, NAMES[e.type]), ' ', about(e))))) : h('p', {}, 'Your last twelve steps will be listed here.')),
        h('section', {}, h('h2', {}, 'Your data'), h('p', {}, 'Everything on this page lives in this browser on this device. Export it to back it up or move it to another one.'), h('div', { class: 'btn-row' }, h('button', { type: 'button', class: 'btn', onclick: save }, 'Export as JSON'), h('button', { type: 'button', class: 'btn', onclick: () => file.click() }, 'Import'), wipe), file, note)));
  };
  draw();
  onDestroy(progress.onChange(draw));
  return { el, title: 'My progress' };
}
