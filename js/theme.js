import { get, set } from './progress.js';
import { h } from './dom.js';

const media = matchMedia('(prefers-color-scheme: dark)');
export const isDark = () => { const t = get().theme; return t === 'dark' || (t !== 'light' && media.matches); };

export function apply() {
  const { theme } = get();
  if (theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  document.dispatchEvent(new CustomEvent('themechange'));
}
media.addEventListener('change', () => document.dispatchEvent(new CustomEvent('themechange')));

export function themePicker() {
  const buttons = ['light', 'dark', 'system'].map((name) =>
    h('button', { type: 'button', 'data-theme-name': name, 'aria-pressed': String(get().theme === name), onclick: () => { set({ theme: name }); apply(); } }, name[0].toUpperCase() + name.slice(1)));
  const box = h('div', { class: 'theme-pick', role: 'group', 'aria-label': 'Colour theme' }, buttons);
  document.addEventListener('themechange', () => buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.themeName === get().theme))));
  return box;
}
