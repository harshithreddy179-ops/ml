// A model behind an address: write a request, and see what a careful and a careless service answer.
import { h, swap, toast } from '../dom.js';
import { labMilestone } from '../progress.js';
import { readTable, describe, fit, guess } from '../algorithms/bikes.js';
import { layout, button, checkbox } from './kit.js';

const SKIES = ['clear', 'cloudy', 'wet'], GOOD = { temp: 21, humidity: 55, wind: 12, sky: 'clear', workday: 1 };
const RULES = { temp: [-30, 50], humidity: [0, 100], wind: [0, 150] };
const CASES = [['A normal day', GOOD], ['A field is missing', { temp: 21, humidity: 55, wind: 12, workday: 1 }], ['Fahrenheit', { ...GOOD, temp: 70 }], ['A word in place of a number', { ...GOOD, temp: 'warm' }], ['A new kind of sky', { ...GOOD, sky: 'snow' }], ['Not JSON at all', null]];

export function problems(day) {
  if (day === null || typeof day !== 'object' || Array.isArray(day)) return [['request', 'send an object with five fields']];
  const out = Object.entries(RULES).flatMap(([name, [low, high]]) => (!(name in day) ? [[name, 'field is missing']] : typeof day[name] !== 'number' ? [[name, `should be a number, but is ${JSON.stringify(day[name])}`]] : day[name] < low || day[name] > high ? [[name, `${day[name]} is not between ${low} and ${high}`]] : []));
  if (!SKIES.includes(day.sky)) out.push(['sky', 'sky' in day ? `should be one of ${SKIES.join(', ')}` : 'field is missing']);
  if (![0, 1, true, false].includes(day.workday)) out.push(['workday', 'workday' in day ? 'should be 0 or 1' : 'field is missing']);
  return out;
}

export default async function service() {
  const days = readTable(await fetch('assets/data/bikes.csv').then((r) => r.text())).slice(-90), w = fit(days.map((d) => describe(d)), days.map((d) => d.rides));
  let careful = true; const box = h('textarea', { class: 'word-input code-input', rows: 8, spellcheck: 'false', 'aria-label': 'Your request, written as JSON' }), log = h('ol', { class: 'talk' }), say = h('p', { class: 'status', role: 'status' });
  const show = (day) => { box.value = day ? JSON.stringify(day, null, 1).replace(/\n}/, '\n}') : 'How many bikes tomorrow?'; };
  function reply(text) {
    let day; try { day = JSON.parse(text); } catch { return careful ? [422, { problems: { request: 'this is not JSON' } }] : [500, 'Internal Server Error']; }
    const wrong = problems(day);
    if (careful && wrong.length) return [422, { problems: Object.fromEntries(wrong) }];
    if (day === null || typeof day !== 'object') return [500, 'Internal Server Error'];
    const rides = guess(w, describe({ sky: '', workday: 0, ...day }));
    return Number.isFinite(rides) ? [200, { rides: Math.round(careful ? Math.max(0, rides) : rides), model: 'bikes-3' }, wrong.length] : [500, 'Internal Server Error'];
  }
  function send() {
    const [status, body, hidden] = reply(box.value);
    log.append(h('li', { class: 'you' }, h('b', {}, 'POST /predict'), h('pre', {}, box.value.slice(0, 600))), h('li', { class: status === 200 && !hidden ? 'res' : 'bad' }, h('b', {}, `Answer ${status}`), h('pre', {}, typeof body === 'string' ? body : JSON.stringify(body, null, 1))));
    while (log.children.length > 8) log.firstChild.remove(); log.scrollTop = log.scrollHeight;
    say.textContent = status === 200 && hidden ? 'The most dangerous answer of all: a wrong request, a friendly 200, and a number. If nobody looks at it, nobody will notice.' : status === 200 ? 'The request fits the rules, so the model may answer. The version tells you later which model it was.' : status === 422 ? '422 means: I understand you, but I cannot work with this. Every problem is named, so the sender can repair it.' : '500 means: the service itself broke. The sender learns nothing.';
    if (status === 200 && hidden && labMilestone('service:silent')) toast('A silent mistake', 'A wrong request, and a number that looks like an answer.');
    if (status === 422 && Object.keys(body.problems).length >= 3 && labMilestone('service:three')) toast('Three at once', 'A good service names all problems in one answer.');
  }
  show(GOOD); say.textContent = 'Send the request, then break it.';
  return { el: layout(h('div', { class: 'stack' }, h('div', { class: 'btn-row' }, CASES.map(([name, day]) => button(name, () => show(day), 'quiet'))), box, h('div', { class: 'btn-row' }, button('Send', send, 'primary')), log), say, checkbox('The service checks every request first', true, (v) => { careful = v; say.textContent = v ? 'Every field is compared with the rules before the model sees it.' : 'Now the model gets whatever arrives. Send the broken requests again.'; }).el,
    h('p', { class: 'lab-name' }, 'The rules'), h('ul', { class: 'plain-list' }, Object.entries(RULES).map(([n, [a, b]]) => h('li', {}, h('code', {}, n), `: a number from ${a < 0 ? `−${-a}` : a} to ${b}`)), h('li', {}, h('code', {}, 'sky'), `: ${SKIES.join(', ')}`), h('li', {}, h('code', {}, 'workday'), ': 0 or 1'))), destroy() {} };
}
