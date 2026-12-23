import { h } from '../dom.js';
import { openSearch } from '../search-open.js';
export default () => ({ title: 'Page not found', el: h('div', { class: 'wrap page' }, h('header', { class: 'page-head' }, h('h1', {}, 'That page is not here'), h('p', {}, 'The address may be mistyped, or it may point to something that is not built yet.')), h('div', { class: 'btn-row' }, h('a', { class: 'btn primary', href: '#/' }, 'Go home'), h('button', { type: 'button', class: 'btn', onclick: openSearch }, 'Search'))) });
