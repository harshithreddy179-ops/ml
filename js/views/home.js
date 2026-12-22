import { h, plural } from '../dom.js';
import { mount, mountWhenNear } from '../visualizations/index.js';
import { LABS } from '../data/labs.js';
import { LEVELS, MODULES, LESSONS, lessonsOf, isLive, isComplete, totalHours } from '../data/curriculum.js';
import * as progress from '../progress.js';

export default function home({ onDestroy }) {
  const host = (name, options, now) => { const box = h('div', { class: `host-${name}` }); onDestroy((now ? mount : mountWhenNear)(name, box, options)); return box; };
  const at = progress.resume();
  const hours = totalHours();

  const el = h('div', { class: 'home' },
    h('section', { class: 'hero' },
      h('div', { class: 'hero-text' },
        h('h1', {}, 'Machine learning you can take hold of'),
        h('div', {},
          h('p', {}, 'A free university for machine learning, from the first idea to research. You learn by moving things. The line below is a real model, sorting real handwriting. Drag it.'),
          h('div', { class: 'btn-row' },
            at ? h('a', { class: 'btn primary big', href: at.href }, at.started ? `Continue: ${at.lesson.title}` : 'Start learning') : h('a', { class: 'btn primary big', href: '#/projects' }, 'Build a project'),
            h('a', { class: 'btn big', href: '#/playground' }, 'Explore the laboratory')),
          (!at || !at.started) && h('p', { class: 'hero-hint' }, h('a', { href: '#/start' }, 'Know some of this already? Find your starting point')))),
      host('boundary', { hero: true }, true)),

    h('section', { class: 'band band-draw' }, h('div', { class: 'wrap' },
      h('header', { class: 'band-head' }, h('h2', {}, 'Now let it read yours'), h('p', {}, 'Draw a digit. A model with 650 learned numbers reads it in your browser while you draw, and shows which bits of ink decided the answer.')),
      host('digits'))),

    h('section', { class: 'band-story' }, h('div', { class: 'wrap' }, host('story'))),

    h('section', { class: 'band band-results' }, h('div', { class: 'wrap' }, host('results'))),

    h('section', { class: 'band band-four' }, h('div', { class: 'wrap' },
      h('header', { class: 'band-head' }, h('h2', {}, 'Every idea arrives four ways'), h('p', {}, 'First in plain words, then as a picture, then as mathematics, then as code you write yourself. Drag the ball: all four describe the same step.')),
      host('fourways'))),

    h('section', { class: 'band' }, h('div', { class: 'wrap' },
      h('header', { class: 'band-head' }, h('h2', {}, `About ${hours} hours, from zero to research`), h('p', {}, `That is our planning estimate for all ${MODULES.length} modules, drawn to scale. At two hours a week it is ${Math.round(hours / 2 / 52)} years, so you should know that before you start. You can stop at any level and keep what you have. Modules without a tag are still being built.`)),
      ruler(hours),
      h('div', { class: 'levels' }, LEVELS.map((level) => h('section', {}, h('h3', {}, level.title), h('ul', {}, MODULES.filter((m) => m.level === level.id).map((m) => h('li', {}, h('a', { href: `#/courses/${m.id}` }, m.title), isLive(m) && h('span', { class: 'tag live' }, isComplete(m) ? 'Open' : 'Started'))))))),
      h('p', { class: 'band-foot' }, h('a', { class: 'btn', href: '#/path' }, 'See the path and plan your weeks')))),

    h('section', { class: 'band band-ink' }, h('div', { class: 'wrap split' },
      h('header', { class: 'band-head' }, h('h2', {}, 'Open today'), h('p', {}, `${LESSONS.length} lessons, ${LABS.filter((l) => l.live).length} laboratories and a bank of practice problems. Every printed result in a lesson came from really running the code. Start at the top, or wherever you are.`)),
      h('ol', { class: 'open-lessons' }, MODULES.filter(isLive).map((m) => { const list = lessonsOf(m.id), left = list.filter((l) => !progress.isDone(l.id)); return h('li', {}, h('a', { href: `#/courses/${m.id}` }, h('b', {}, m.title), h('span', {}, m.why), h('small', {}, left.length ? `${plural(list.length, 'lesson')}` : 'Completed'))); })))),

    h('section', { class: 'band band-honest' }, h('div', { class: 'wrap split' },
      h('h2', {}, 'What this site will not tell you'),
      h('div', {}, h('p', {}, 'It will not tell you that finishing makes you an ML engineer. It gives you foundations you can test. The rest comes from building things where other people can see them.'), h('p', {}, 'There are no user counts or testimonials here either, because we would have had to invent them.'), h('p', {}, h('a', { href: '#/career' }, 'What readiness really takes'))))),

    h('section', { class: 'band band-made' }, h('div', { class: 'wrap split' },
      h('h2', {}, 'How this page was made'),
      h('dl', { class: 'made' },
        h('dt', {}, 'The handwriting'), h('dd', {}, '1,797 digits by 13 people, from the ', h('a', { href: 'https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits', target: '_blank', rel: 'noopener' }, 'UCI Optical Recognition of Handwritten Digits'), ' dataset by E. Alpaydin and C. Kaynak (CC BY 4.0).'),
        h('dt', {}, 'The model'), h('dd', {}, 'Softmax regression, trained with scikit-learn on 1,347 of them, plus eight slightly bent copies of each so that it copes with your drawing. The other 450 were kept aside to test it. ', h('a', { href: 'https://github.com/harshithreddy179-ops/ml/blob/main/training/train_digits.py', target: '_blank', rel: 'noopener' }, 'Read the training script'), '. The result is a 35 kB file.'),
        h('dt', {}, 'The scenes'), h('dd', {}, 'Plain JavaScript and canvas, with no framework and no server. Your drawing never leaves this device.')))));
  return { el };
}

/** Seven levels as one strip, each as wide as the hours it needs. */
function ruler(hours) {
  let at = 0;
  const done = progress.get().lessons;
  return h('ol', { class: 'ruler' }, LEVELS.map((level) => {
    const mods = MODULES.filter((m) => m.level === level.id);
    const size = mods.reduce((a, m) => a + m.hours, 0);
    const from = at; at += size;
    const here = mods.some((m) => LESSONS.some((l) => l.module === m.id && done[l.id]));
    return h('li', { style: { '--grow': size }, class: here ? 'here' : null }, h('a', { href: `#/courses/${mods[0].id}` }, h('i', { class: 'num' }, `${from} h`), h('b', {}, level.title), h('span', {}, level.goal)));
  }));
}
