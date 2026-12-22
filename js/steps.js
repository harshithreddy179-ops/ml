// A lesson has up to thirteen sections. Nobody can hold thirteen things in mind, so they are shown as five steps.
export const STEPS = ['Idea', 'Maths', 'Code', 'Practice', 'Recap'];
const PLACE = {
  'what-are-we-learning': 0, 'why-does-it-matter': 0, 'the-idea-in-plain-words': 0, 'see-it-happen': 0,
  'the-mathematics': 1, 'a-worked-example': 1,
  'build-it-from-scratch': 2, 'the-same-thing-with-a-library': 2,
  'common-mistakes': 3, 'try-it-yourself': 3, 'check-your-understanding': 3,
  summary: 4, 'further-reading': 4,
};
/** Groups sections [{ id, text }] in reading order. A heading of its own stays with the section before it. */
export function stepsOf(sections) {
  const out = []; let now = 0;
  for (const section of sections) {
    if (Object.hasOwn(PLACE, section.id)) now = PLACE[section.id];
    if (out.at(-1)?.step !== now) out.push({ step: now, sections: [] });
    out.at(-1).sections.push(section);
  }
  const plain = !out.some((g) => g.step === 1 || g.step === 2); // lessons on Python have no separate mathematics or code
  return out.map((g) => ({ name: g.step === 0 && plain ? 'Learn' : STEPS[g.step], sections: g.sections }));
}
