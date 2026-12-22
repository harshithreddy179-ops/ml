// Back and forward return to the place that was left. A new page starts at the top.
const KEY = 'mindcraft:places';
let left = {}, entry = null, shown = false;
try { left = JSON.parse(sessionStorage.getItem(KEY)) || {}; } catch { /* storage is blocked: places last until the tab closes */ }
if ('scrollRestoration' in history) history.scrollRestoration = 'manual';

/** Height in pixels, and the heading just above, because a laboratory that loads later changes heights. */
function here() {
  let head = null;
  for (const node of document.querySelectorAll('#main h2[id]')) { if (node.getBoundingClientRect().top > 80) break; head = node; }
  return { y: Math.round(scrollY), id: head?.id || null, past: head ? Math.round(-head.getBoundingClientRect().top) : 0 };
}
/** Called when the address changes. Returns the place to go back to, or null for a page that is new in the history. */
export function arrive() {
  if (entry && shown) left[entry] = here();
  const known = history.state?.at;
  entry = known || `${Date.now().toString(36)}-${Object.keys(left).length}`;
  shown = false;
  if (!known) history.replaceState({ ...history.state, at: entry }, '');
  return (known && left[known]) || null;
}
/** Called once the page is on screen. */
export const settled = () => { shown = true; };
export function restore({ y, id, past }) {
  const go = () => { const head = id && document.getElementById(id); scrollTo(0, head ? head.getBoundingClientRect().top + scrollY + past : y); return Math.round(scrollY); };
  const at = go();
  setTimeout(() => { if (Math.abs(scrollY - at) < 3) go(); }, 260);
}
addEventListener('pagehide', () => { if (entry && shown) left[entry] = here(); try { sessionStorage.setItem(KEY, JSON.stringify(Object.fromEntries(Object.entries(left).slice(-60)))); } catch { /* see above */ } });
