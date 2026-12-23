// Opens the search window. Its code, the glossary and the index are fetched after the page itself, so the first page appears sooner.
import { toast } from './dom.js';

let ui = null;
const load = async () => (ui ??= await import('./search-ui.js'));
/** Opens at once when the code is there. Until then, whatever somebody types is kept for the search field. */
export async function openSearch() {
  if (ui) { ui.openSearch(); return; }
  let typed = '';
  const keep = (e) => {
    if (e.key === 'Backspace') typed = typed.slice(0, -1); else if (e.key.length === 1 && !e.ctrlKey && !e.metaKey) typed += e.key; else return;
    e.preventDefault(); e.stopPropagation();
  };
  addEventListener('keydown', keep, true);
  try { (await load()).openSearch(typed); } catch (error) { console.error(error); toast('Search did not load', 'Check your connection, then reload the page.'); } finally { removeEventListener('keydown', keep, true); }
}

export function searchKeys() {
  document.addEventListener('keydown', (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName) && document.activeElement.type !== 'range';
    if ((e.key === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && !typing && !e.metaKey && !e.ctrlKey)) { e.preventDefault(); openSearch(); }
  });
}
/** Fetches the search in a quiet moment, so that it opens at once when somebody wants it. */
export const warmSearch = () => (window.requestIdleCallback || ((fn) => setTimeout(fn, 1500)))(() => load().catch(() => {}), { timeout: 6000 });
