// Ten job adverts without a title. Which job is it really?
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { layout, button, readouts } from './kit.js';

export const ROLES = { data: 'Data scientist', engineer: 'ML engineer', applied: 'Applied scientist', research: 'Researcher', systems: 'ML systems engineer', other: 'Something else' };
/** Adverts written for this laboratory. Words between stars give the job away. */
export const ADS = [
  ['You find out why customers leave. You *design A/B tests*, write *SQL* every day, and *present your findings* to people who have never seen a regression.', 'data', 'Questions, experiments and explaining. The result is a decision, not a running service.'],
  ['You bring models of the team into our app. You build *APIs and pipelines*, write tests, watch the service, and *carry the pager* one week in six.', 'engineer', 'The model exists already. Your work is to make it dependable.'],
  ['You make our language model answer twice as fast. You write *C++ and CUDA*, read *memory profiles*, and split models over many GPUs.', 'systems', 'Speed, memory and hardware. Little statistics, much programming close to the machine.'],
  ['You choose your own questions about how networks generalise. We expect *papers at conferences*, a *PhD or comparable work*, and an open mind.', 'research', 'The product is knowledge. Nobody knows beforehand whether it works.'],
  ['Our search finds the wrong shoes. You *read what others have published*, *try new ranking methods* on our data, and prove offline and online that they help.', 'applied', 'Research methods, but the question comes from the product.'],
  ['“AI specialist (m/f/d)”: you *fill our dashboards*, clean the *Excel lists* of the sales team, and report every Monday.', 'other', 'This is data analysis under a fashionable name. That can be a good first job. Just know what you apply for.'],
  ['You keep the platform on which forty people train models: *job queue, feature store, model registry*, *Kubernetes*, costs.', 'systems', 'Tools for other ML people. It is often called ML platform engineer or MLOps engineer.'],
  ['We are five people. You collect the data, *train the model, build the API, talk to the customers*, and repair the printer.', 'engineer', 'In a small company one person does everything. Most of the hours will be software, so prepare for that, and ask who helps you.'],
  ['You estimate *what a discount really changes*. Some of it can be tested, for the rest you need careful *causal reasoning* and honest uncertainty.', 'data', 'Statistics at the centre. The model is a means to understand, not to predict.'],
  ['You improve our speech recognition for *languages with little data*. You *adapt published methods*, train large models, and help engineers to ship them.', 'applied', 'A new method for one product. Research and engineering meet here.'],
];
const inside = (name) => (name.startsWith('ML') ? name : name.toLowerCase());
export default function roles() {
  let at = 0, right = 0; const stage = h('div', { class: 'sorter' }), told = [], list = h('ol', { class: 'said' }), reads = readouts({ right: ['Recognised', 'lead'], left: ['Adverts left'] });
  const text = (ad, show) => ad.split('*').map((part, i) => (i % 2 && show ? h('mark', { class: 'up' }, part) : part));
  function draw(focus) {
    reads.set({ right: told.length ? `${right} of ${told.length}` : '–', left: String(ADS.length - told.length) });
    swap(list, told.map(([k, chose]) => h('li', {}, h('p', {}, text(ADS[k][0], true)), h('small', { class: chose === ADS[k][1] ? 'good' : 'bad' }, `${ROLES[ADS[k][1]]}${chose === ADS[k][1] ? '' : `, you said ${inside(ROLES[chose])}`}`))).reverse());
    if (at >= ADS.length) { swap(stage, h('p', { class: 'problem-ask', tabindex: -1 }, `${right} of ${ADS.length} recognised.`), h('p', {}, 'Titles are not protected, and each company uses them differently. Read the verbs: what will you do on a normal Tuesday?'), button('Go through them again', () => { at = right = 0; told.length = 0; draw(true); })); if (right >= 8 && labMilestone('roles:eight')) toast('You read the verbs', 'Eight or more jobs recognised without a title.'); return; }
    const [ad, job, why] = ADS[at], note = h('p', { class: 'status', role: 'status' }), ask = h('p', { class: 'advert', tabindex: -1 }, text(ad, false)); let done = false;
    const next = h('button', { type: 'button', class: 'btn primary', hidden: true, onclick: () => { at += 1; draw(true); } }, at === ADS.length - 1 ? 'See the result' : 'Next advert');
    swap(stage, h('p', { class: 'fine num' }, `Advert ${at + 1} of ${ADS.length}`), ask, h('div', { class: 'chips big' }, Object.entries(ROLES).map(([id, name]) => h('button', { type: 'button', 'data-job': id, onclick: (e) => {
      if (done) return; done = true; if (id === job) right += 1; told.push([at, id]); e.currentTarget.classList.add(id === job ? 'right' : 'wrong'); stage.querySelectorAll('.chips button').forEach((b) => { if (b.dataset.job === job) b.classList.add('right'); b.setAttribute('aria-disabled', 'true'); });
      swap(ask, text(ad, true)); note.textContent = `${id === job ? 'Yes.' : `Closer: ${inside(ROLES[job])}.`} ${why}`; reads.set({ right: `${right} of ${told.length}`, left: String(ADS.length - told.length) }); next.hidden = false; next.focus({ preventScroll: true });
    } }, name))), note, next);
    if (focus) ask.focus({ preventScroll: true });
  }
  draw();
  return { el: layout(stage, reads.el, h('p', { class: 'lab-name' }, 'What you have seen so far'), list, h('p', { class: 'fine' }, 'All adverts were written for this laboratory.')), destroy() {} };
}
