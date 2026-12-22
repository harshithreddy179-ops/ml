// Hash routing: works on any static host, with no server rewrites.
//   #/learn/linear-regression/quiz  ->  { name: 'learn', args: ['linear-regression', 'quiz'] }
export function parse(hash) {
  const parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean).map((p) => { try { return decodeURIComponent(p); } catch { return p; } });
  return { name: parts[0] || 'home', args: parts.slice(1) };
}

export function start(routes, { onRoute }) {
  let ticket = 0;
  const go = async () => {
    if (location.hash && !location.hash.startsWith('#/')) return; // an in-page anchor, not a route
    const mine = ++ticket;
    const route = parse(location.hash);
    const load = Object.hasOwn(routes, route.name) ? routes[route.name] : routes.notFound;
    await onRoute(route, load, () => mine === ticket);
  };
  addEventListener('hashchange', go);
  return go();
}
