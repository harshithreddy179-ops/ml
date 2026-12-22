// Shared pieces of navigation: a lesson's contents, filters for long lists, and links to what comes next.
import { h, icon, announce, debounce, plural } from './dom.js';
import { stepsOf } from './steps.js';
import { fold } from './search.js';
import { LESSONS, moduleById, lessonById, lessonsOf } from './data/curriculum.js';
import { ALGORITHMS } from './data/algorithms.js';
import { PROJECTS } from './data/projects.js';
import { PRACTICE } from './data/practice-topics.js';
import { labById } from './data/labs.js';
import { labsOf } from './data/lab-notes.js';
import * as progress from './progress.js';

/** The sections of a lesson, with a gap between its steps. */
export const sectionList = (id, sections) => h('ol', { class: 'toc', 'aria-label': 'Sections of this lesson' }, stepsOf(sections).flatMap((step) => step.sections.map((x, i) =>
  h('li', { class: i === 0 ? 'step-start' : null }, h('a', { href: `#/learn/${id}/${x.id}`, 'data-section': x.id }, x.text)))));

/** Every lesson of the module that lesson `id` belongs to, with a tick on the finished ones. */
export function moduleList(id) {
  const module = moduleById(lessonById(id).module);
  return h('div', { class: 'module-nav' }, h('a', { class: 'nav-link back', href: `#/courses/${module.id}` }, h('span', {}, `${module.n}. ${module.title}`)),
    lessonsOf(module.id).map((l) => h('a', { class: 'nav-link small', href: `#/learn/${l.id}`, 'aria-current': l.id === id ? 'page' : null }, l.title, progress.isDone(l.id) ? h('small', { role: 'img', 'aria-label': 'completed' }, '✓') : null)));
}

/** How well a module is known, as a ladder. Every rung is counted from real work and leads to the next piece of it. */
export function masteryLadder(module) {
  const rungs = progress.mastery(lessonsOf(module.id), projectsOf(module.id));
  return h('ol', { class: 'mastery' }, rungs.map(([name, done, all, unit, href], i) => {
    const full = done === all, body = [h('span', { class: 'mk', 'aria-hidden': 'true' }, full ? '✓' : i + 1), h('b', {}, name), h('span', { class: 'meter', 'aria-hidden': 'true' }, h('i', { style: { width: `${(done / all) * 100}%` } })), h('small', {}, `${done} of ${plural(all, unit, unit === 'quiz' ? 'quizzes' : undefined)}`)];
    return h('li', { class: full ? 'done' : null }, href ? h('a', { href }, body) : h('div', {}, body));
  }));
}

/** One step back, one step forward. `to` turns an item into [title, address]. */
export function pager(label, list, item, to) {
  const at = list.indexOf(item);
  const link = (x, side, word) => { if (!x) return h('span'); const [title, href] = to(x); return h('a', { href, class: side, rel: side }, h('small', {}, word), h('b', {}, title)); };
  return h('nav', { class: 'pager', 'aria-label': label }, link(list[at - 1], 'prev', 'Previous'), link(list[at + 1], 'next', 'Next'));
}
export const lessonTurn = (lesson) => pager('Previous and next lesson', LESSONS, lesson, (l) => [l.title, `#/learn/${l.id}`]);

/** The one link that always leads back to your own work. */
export function continueLink() {
  const at = progress.resume();
  if (!at) return h('a', { class: 'go-on', href: '#/projects' }, h('small', {}, 'Every open lesson is done'), h('b', {}, 'Build a project'));
  return h('a', { class: 'go-on', href: at.href }, h('small', {}, at.started ? 'Continue' : 'Start here'), h('b', {}, at.lesson.title));
}

/** Finished projects do not disappear from this list, so that nothing moves around. */
export const projectsOf = (module) => PROJECTS.flatMap(([, , list]) => list).filter(([, needs, , id]) => id && needs === module);
/** Everything on the site that belongs to a lesson: [kind, title, text, address]. A module's projects wait for its last lesson. */
export function relatedTo(lesson) {
  const practice = PRACTICE.find(([id]) => id === lesson.practice);
  return [
    ...labsOf(lesson.id).map(labById).filter((l) => l?.live).map((l) => ['Laboratory', l.title, l.text, `#/playground/${l.id}`]),
    ...ALGORITHMS.filter((a) => a.lesson === lesson.id).map((a) => ['Algorithm', a.title, 'Strengths, weaknesses, when to use it, and the code that runs here.', `#/algorithms/${a.id}`]),
    ...(practice ? [['Practice', practice[1], 'Short problems on this topic, with an explanation for each.', `#/practice/${practice[0]}`]] : []),
    ...(lessonsOf(lesson.module).at(-1) === lesson ? projectsOf(lesson.module).map(projectLink) : []),
  ];
}
export const projectLink = ([title, , text, id]) => ['Project', title, text, `#/projects/${id}`];
export const linkList = (items) => h('ul', { class: 'link-list' }, items.map(([kind, title, text, href]) => h('li', {}, h('a', { href }, h('i', { class: 'tag' }, kind), h('b', {}, title), h('span', {}, text)))));

/* What was chosen on each page is kept until the tab closes, so coming back does not lose it. */
const kept = {};
/**
 * Buttons and a text box that narrow a long list. `groups` are [id, name] pairs.
 * `apply(group, matches)` shows what fits and returns how many entries that is; `matches(text)` is the text box's own test.
 */
export function filterBar(page, { label, groups, hint, one, many, apply }) {
  const now = (kept[page] ??= { group: 'all', text: '' });
  const none = h('p', { class: 'none', hidden: true });
  const say = debounce((n) => announce(`${plural(n, one, many)} shown`), 500);
  const run = (speak) => {
    const words = fold(now.text).split(/\s+/).filter(Boolean);
    const n = apply(now.group, (text) => words.every((w) => fold(text).includes(w)), words.length > 0);
    chips.forEach((c) => c.setAttribute('aria-pressed', String(c.dataset.group === now.group)));
    none.hidden = n > 0;
    if (n === 0) none.replaceChildren(now.text ? `Nothing here contains “${now.text}”. ` : 'Nothing here yet. ', h('button', { type: 'button', class: 'btn quiet', onclick: () => { now.group = 'all'; now.text = ''; input.value = ''; run(true); input.focus(); } }, 'Show everything'));
    if (speak) say(n);
  };
  const chips = [['all', 'All'], ...groups].map(([id, name]) => h('button', { type: 'button', 'data-group': id, onclick: (e) => { now.group = String(id); run(true); e.currentTarget.scrollIntoView({ block: 'nearest', inline: 'center' }); } }, name));
  const input = h('input', { class: 'field', type: 'search', value: now.text, placeholder: hint, 'aria-label': hint, autocomplete: 'off', oninput: () => { now.text = input.value.trim(); run(true); } });
  run(false);
  return [h('div', { class: 'filter' }, input, h('div', { class: 'picks', role: 'group', 'aria-label': label }, chips)), none];
}
export const backLink = (href, text) => h('a', { class: 'crumb', href }, icon('back'), text);
