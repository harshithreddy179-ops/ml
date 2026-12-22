import { h, icon, announce } from './dom.js';
import { buildIndex, query, fold } from './search.js';

const START = ['what-is-machine-learning', 'gradient-descent', 'linear-regression'].map((id) => `#/learn/${id}`).concat(['#/playground/regression', '#/playground/boundary']);
let index, dialog, input, list, results = [], at = 0;

/** Splits a title around the matched words so they can be marked without building HTML. */
function marked(title, text) {
  const words = fold(text).split(/\s+/).filter(Boolean);
  const plain = fold(title);
  if (plain.length !== title.length) return [title];
  const hit = words.map((w) => [plain.indexOf(w), w.length]).filter(([i]) => i >= 0).sort((a, b) => a[0] - b[0])[0];
  return hit ? [title.slice(0, hit[0]), h('mark', {}, title.slice(hit[0], hit[0] + hit[1])), title.slice(hit[0] + hit[1])] : [title];
}
function choose(i) {
  at = (i + results.length) % results.length;
  [...list.children].forEach((li, j) => li.setAttribute('aria-selected', String(j === at)));
  input.setAttribute('aria-activedescendant', `hit-${at}`);
  list.children[at]?.scrollIntoView({ block: 'nearest' });
}
function open(item) { if (!item) return; dialog.close(); location.hash = item.href; }
function update() {
  const text = input.value;
  results = text.trim() ? query(index, text) : START.map((href) => index.find((i) => i.href === href));
  list.replaceChildren(...results.map((item, i) => h('li', { id: `hit-${i}`, role: 'option', onclick: () => open(item), onpointermove: () => { if (at !== i) choose(i); } }, h('b', {}, marked(item.title, text)), h('span', {}, item.text), h('i', { class: 'tag' }, item.kind))));
  empty.hidden = results.length > 0;
  input.removeAttribute('aria-activedescendant');
  if (results.length) choose(0);
  if (text.trim()) announce(`${results.length} results`);
}
const empty = h('p', { class: 'search-empty', hidden: true }, 'Nothing matches. Try a shorter word, such as “slope”, “loss” or “cluster”.');

export function openSearch() {
  if (!dialog) {
    index = buildIndex();
    input = h('input', { id: 'search-input', type: 'text', role: 'combobox', 'aria-expanded': 'true', 'aria-controls': 'search-list', 'aria-label': 'Search MINDCRAFT', autocomplete: 'off', spellcheck: 'false', placeholder: 'Search lessons, labs and terms', oninput: update,
      onkeydown: (e) => {
        if (e.key === 'ArrowDown') { e.preventDefault(); if (results.length) choose(at + 1); } else if (e.key === 'ArrowUp') { e.preventDefault(); if (results.length) choose(at - 1); } else if (e.key === 'Enter') { e.preventDefault(); open(results[at]); }
      } });
    list = h('ul', { class: 'search-list', id: 'search-list', role: 'listbox', 'aria-label': 'Results' });
    dialog = h('dialog', { class: 'search', 'aria-label': 'Search' },
      h('div', { class: 'search-top' }, icon('search'), input, h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'Close search', onclick: () => dialog.close() }, icon('close'))),
      list, empty, h('div', { class: 'search-foot' }, h('span', {}, h('kbd', {}, '↑'), ' ', h('kbd', {}, '↓'), ' to move'), h('span', {}, h('kbd', {}, 'Enter'), ' to open'), h('span', {}, h('kbd', {}, 'Esc'), ' to close')));
    dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });
    document.body.append(dialog);
  }
  if (dialog.open) return;
  input.value = '';
  update();
  dialog.showModal();
  input.focus();
}
export function searchKeys() {
  document.addEventListener('keydown', (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName) && document.activeElement.type !== 'range';
    if ((e.key === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && !typing && !e.metaKey && !e.ctrlKey)) { e.preventDefault(); openSearch(); }
  });
}
