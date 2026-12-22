import { h } from '../dom.js';
import { parse } from '../markdown.js';
import { render } from '../render.js';
export default async function career({ onDestroy }) {
  const response = await fetch('content/pages/career.md');
  if (!response.ok) throw new Error('Career page missing');
  return { title: 'Career roadmap', el: h('div', { class: 'wrap page' }, h('header', { class: 'page-head' }, h('h1', {}, 'Career roadmap'), h('p', {}, 'What foundations get you, what they do not, and how to use the time you have.')), h('article', { class: 'prose prose-page' }, render(parse(await response.text()), { id: 'career', onDestroy }))) };
}
