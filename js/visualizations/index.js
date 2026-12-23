// Laboratories load only when something on screen needs them.
const LOADERS = {
  regression: () => import('./regression.js'),
  boundary: () => import('./boundary.js'),
  descent: () => import('./descent.js'),
  threshold: () => import('./threshold.js'),
  fourways: () => import('./fourways.js'),
  digits: () => import('./draw.js'),
  story: () => import('./story.js'),
  tracer: () => import('./tracer.js'),
  slicer: () => import('./slicer.js'),
  shapes: () => import('./shapes.js'),
  cleaner: () => import('./cleaner.js'),
  explorer: () => import('./explorer.js'),
  vectors: () => import('./vectors.js'),
  matrix: () => import('./matrix.js'),
  slope: () => import('./slope.js'),
  hills: () => import('./hills.js'),
  bayes: () => import('./bayes.js'),
  distributions: () => import('./distributions.js'),
  intervals: () => import('./intervals.js'),
  overfit: () => import('./overfit.js'),
  folds: () => import('./folds.js'),
  shrink: () => import('./shrink.js'),
  cutoff: () => import('./cutoff.js'),
  classifiers: () => import('./classifiers.js'),
  tree: () => import('./tree.js'),
  boosting: () => import('./boosting.js'),
  kmeans: () => import('./kmeans.js'),
  density: () => import('./density.js'),
  dendro: () => import('./dendro.js'),
  pca: () => import('./pca.js'),
  embed: () => import('./embed.js'),
  words: () => import('./words.js'),
  credit: () => import('./credit.js'),
  shuffle: () => import('./shuffle.js'),
  tuning: () => import('./tuning.js'),
  promises: () => import('./promises.js'),
  seasons: () => import('./seasons.js'),
  backtest: () => import('./backtest.js'),
  tastes: () => import('./tastes.js'),
  craft: () => import('./craft.js'),
  encode: () => import('./encode.js'),
  junk: () => import('./junk.js'),
  winner: () => import('./winner.js'),
  mistakes: () => import('./mistakes.js'),
  echo: () => import('./echo.js'),
  lags: () => import('./lags.js'),
  alike: () => import('./alike.js'),
  order: () => import('./order.js'),
  neuron: () => import('./neuron.js'),
  bends: () => import('./bends.js'),
  network: () => import('./network.js'),
  blame: () => import('./blame.js'),
  signal: () => import('./signal.js'),
  doctor: () => import('./doctor.js'),
  convolution: () => import('./convolution.js'),
  cnn: () => import('./cnn.js'),
  boxes: () => import('./boxes.js'),
  borrowed: () => import('./borrowed.js'),
  wordmap: () => import('./wordmap.js'),
  memory: () => import('./memory.js'),
  dates: () => import('./dates.js'),
  attention: () => import('./attention.js'),
  heads: () => import('./heads.js'),
  positions: () => import('./positions.js'),
  tensor: () => import('./tensor.js'),
  stopping: () => import('./stopping.js'),
  block: () => import('./block.js'),
  stories: () => import('./stories.js'),
  sorter: () => import('./sorter.js'),
  results: () => import('./results.js'),
  pieces: () => import('./pieces.js'),
  guess: () => import('./guess.js'),
  rounding: () => import('./rounding.js'),
  nearest: () => import('./nearest.js'),
  fits: () => import('./fits.js'),
  batching: () => import('./batching.js'),
  steps: () => import('./steps.js'),
  choices: () => import('./choices.js'),
  tools: () => import('./tools.js'),
  permissions: () => import('./permissions.js'),
  dice: () => import('./dice.js'),
  horizon: () => import('./horizon.js'),
  noise: () => import('./noise.js'),
  arena: () => import('./arena.js'),
  pairs: () => import('./pairs.js'),
  finder: () => import('./finder.js'),
  force: () => import('./force.js'),
  grades: () => import('./grades.js'),
  chunks: () => import('./chunks.js'),
  voices: () => import('./voices.js'),
};
export const VIZ_NAMES = Object.keys(LOADERS);

/** Puts a laboratory into `host`. Returns a function that removes it cleanly. */
export function mount(name, host, options) {
  let live = true, lab = null;
  host.classList.add('viz-host');
  host.setAttribute('aria-busy', 'true');
  LOADERS[name]().then((module) => module.default(options)).then((made) => {
    if (!live) { made.destroy(); return; }
    lab = made;
    host.replaceChildren(lab.el);
  }).catch((error) => {
    console.error(error);
    if (live) host.replaceChildren(Object.assign(document.createElement('p'), { className: 'boot', textContent: 'This laboratory could not load. Check your connection and reload the page.' }));
  }).finally(() => host.removeAttribute('aria-busy'));
  return () => { live = false; lab?.destroy(); };
}
/** Same, but waits until the reader is close to it. */
export function mountWhenNear(name, host, options) {
  let undo = null;
  const watch = new IntersectionObserver(([entry]) => { if (entry.isIntersecting) { watch.disconnect(); undo = mount(name, host, options); } }, { rootMargin: '500px' });
  watch.observe(host);
  return () => { watch.disconnect(); undo?.(); };
}
