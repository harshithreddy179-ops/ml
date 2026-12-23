// Steps that depend on each other: which ones must run again, and what a changed line costs.
/** A short fingerprint of a text (FNV-1a). Good enough to compare small recipes, not for security. */
export function mark(text) { let a = 0x811c9dc5; for (const c of text) { a ^= c.codePointAt(0); a = Math.imul(a, 0x01000193); } return (a >>> 0).toString(16).padStart(8, '0'); }

/** Steps in order. `needs` names earlier steps, `uses` names files or settings. */
export const STEPS = [
  { id: 'load', name: 'Load the data', needs: [], uses: ['data'], minutes: 4 },
  { id: 'check', name: 'Check the data', needs: ['load'], uses: ['rules'], minutes: 1 },
  { id: 'features', name: 'Build the features', needs: ['check'], uses: ['features'], minutes: 12 },
  { id: 'train', name: 'Train the model', needs: ['features'], uses: ['settings'], minutes: 45 },
  { id: 'judge', name: 'Test the model', needs: ['features', 'train'], uses: ['exam'], minutes: 6 },
  { id: 'report', name: 'Write the report', needs: ['judge'], uses: ['wording'], minutes: 1 },
];
export function plan(files, store, steps = STEPS) {
  const marks = {};
  return steps.map((step) => { marks[step.id] = mark([step.id, ...step.needs.map((n) => marks[n]), ...step.uses.map((u) => files[u])].join('|')); return { ...step, mark: marks[step.id], kept: store.has(marks[step.id]) }; });
}

/** Lines of a Dockerfile. `reads` names the files that a line copies. */
export const LINES = {
  from: { text: 'FROM python:3.13-slim', seconds: 20, reads: [] }, needs: { text: 'COPY requirements.txt .', seconds: 1, reads: ['list'] },
  install: { text: 'RUN pip install -r requirements.txt', seconds: 90, reads: [] }, model: { text: 'COPY model.onnx .', seconds: 6, reads: ['model'] }, code: { text: 'COPY app.py .', seconds: 1, reads: ['code'] },
  cmd: { text: 'CMD ["fastapi", "run", "app.py"]', seconds: 0, reads: [] },
};
/** A layer is kept only if its line, its files and everything above it are unchanged. */
export function build(order, files, store) {
  let above = '';
  return order.map((id) => { const line = LINES[id]; above = mark(`${above}|${line.text}|${line.reads.map((f) => files[f]).join('|')}`); const kept = store.has(above); return { id, ...line, mark: above, kept, spent: kept ? 0 : line.seconds }; });
}
/** Installing needs the list first. Starting comes last, the base first. */
export const broken = (order) => (order[0] !== 'from' ? 'Every image starts from a base: FROM must be the first line.' : order.indexOf('install') < order.indexOf('needs') ? 'pip cannot find requirements.txt: it is copied only after the line that needs it.' : null);
