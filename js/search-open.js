// Opens the search window. Its code, the glossary and the index are fetched after the page itself, so the first page appears sooner.
import { toast } from './dom.js';

const load = () => import('./search-ui.js');
export const openSearch = () => load().then((ui) => ui.openSearch()).catch((error) => { console.error(error); toast('Search did not load', 'Check your connection, then reload the page.'); });

export function searchKeys() {
  document.addEventListener('keydown', (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName) && document.activeElement.type !== 'range';
    if ((e.key === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && !typing && !e.metaKey && !e.ctrlKey)) { e.preventDefault(); openSearch(); }
  });
}
/** Fetches the search in a quiet moment, so that it opens at once when somebody wants it. */
export const warmSearch = () => (window.requestIdleCallback || ((fn) => setTimeout(fn, 1500)))(() => load().catch(() => {}), { timeout: 6000 });
