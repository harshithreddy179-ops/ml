// One index over everything: lessons, topics, laboratories, algorithms, projects and glossary terms.
import { MODULES, LESSONS, moduleById, isLive } from './data/curriculum.js';
import { GLOSSARY } from './data/glossary.js';
import { LABS } from './data/labs.js';
import { PROJECTS } from './data/projects.js';
import { PRACTICE } from './data/practice-topics.js';
import { ALGORITHMS } from './data/algorithms.js';
import { TRACKS } from './data/tracks.js';

const PAGES = [
  ['Home', '#/', 'The front page', 'start'], ['Find your starting point', '#/start', 'Descriptions and a few questions that tell you where to begin', 'placement test level beginner where to begin'],
  ['Learning path', '#/path', 'How the modules depend on each other, and a planner for your weeks', 'map tree plan schedule roadmap order'], ['Courses', '#/courses', 'Every module with its lessons', 'syllabus curriculum list contents'],
  ['Practice problems', '#/practice', 'Short problems by topic', 'exercises questions'], ['Playground', '#/playground', 'All laboratories', 'labs experiments interactive'],
  ['Algorithms', '#/algorithms', 'What each one does, when to use it, and its code', 'reference list compare'], ['Projects', '#/projects', 'Things to build, from first steps to research', 'portfolio build ideas'],
  ['Glossary', '#/glossary', 'Every term in plain words', 'definitions dictionary meaning'], ['Research', '#/research', 'How to read papers, and which to read first', 'papers'],
  ['Specializations', '#/specializations', 'Ten directions to go deep in, each with its own path', 'tracks fields specialise'], ['Career roadmap', '#/career', 'A year planned by your hours, and what the foundations do not give you', 'job interview work twelve months plan'], ['My progress', '#/progress', 'Finished lessons, reviews, bookmarks, export and import', 'xp streak achievements backup reset goal'],
];

export const fold = (text) => text.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[’']/g, '');

export function buildIndex() {
  const items = [];
  const put = (kind, title, text, href, extra = '', weight = 0) => items.push({ kind, title, text, href, weight, t: fold(title), x: fold(`${text} ${extra}`) });
  PAGES.forEach(([title, href, text, extra]) => put('Page', title, text, href, extra, 3));
  LESSONS.forEach((l) => put('Lesson', l.title, l.summary, `#/learn/${l.id}`, moduleById(l.module).title, 6));
  LABS.filter((l) => l.live).forEach((l) => put('Lab', l.title, l.text, `#/playground/${l.id}`, l.topics, 5));
  PRACTICE.forEach(([id, title, topics]) => put('Practice', `Practice: ${title}`, topics, `#/practice/${id}`, 'problems exercises', 2));
  ALGORITHMS.forEach((a) => put('Algorithm', a.title, a.short, `#/algorithms/${a.id}`, '', 3));
  TRACKS.forEach((t) => put('Direction', t.name, t.line, `#/specializations/${t.id}`, `specialization ${t.day}`, 3));
  GLOSSARY.forEach((g) => put('Term', g.term, g.plain, `#/glossary/${g.id}`, '', 4));
  MODULES.forEach((m) => put('Module', m.title, isLive(m) ? m.why : `Planned for phase ${m.phase}. ${m.why}`, `#/courses/${m.id}`, m.topics.join(' '), 1));
  PROJECTS.forEach(([level, , list]) => list.forEach(([title, , text, id]) => put('Project', title, id ? text : `Planned. ${text}`, id ? `#/projects/${id}` : '#/projects', level, id ? 4 : 0)));
  return items;
}

/** Every word must match somewhere. Title matches beat body matches; earlier and whole-word matches beat later ones. */
export function query(items, text, limit = 12) {
  const words = fold(text).split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const scored = [];
  for (const item of items) {
    let total = item.weight;
    for (const word of words) {
      const at = item.t.indexOf(word);
      if (at === 0) total += 40;
      else if (at > 0) total += /[\s(-]/.test(item.t[at - 1]) ? 28 : 12;
      else {
        const inside = item.x.indexOf(word);
        if (inside < 0) { total = -1; break; }
        total += inside === 0 || /[\s(-]/.test(item.x[inside - 1]) ? 8 : 2;
      }
    }
    if (total < 0) continue;
    if (item.t === words.join(' ')) total += 60;
    scored.push([total, item]);
  }
  return scored.sort((a, b) => b[0] - a[0] || a[1].title.length - b[1].title.length).slice(0, limit).map(([, item]) => item);
}
