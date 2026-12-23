// A new version meets real visitors. How many are hit before somebody notices?
export const PLANS = { all: { name: 'Everybody at once', stages: [1] }, half: { name: 'One half', stages: [0.5] }, canary: { name: '5%, then 25%, then all', stages: [0.05, 0.25, 1] } };
/** Visitors one after another. The new version is stopped when its errors are clearly more than those of the old one. */
export function release({ stages, bad, good = 0.02, people = 12000, stageSize = 4000, proof = 4, shadow = false }, random) {
  const seen = [0, 0], errors = [0, 0], dots = []; let hit = 0;
  for (let i = 0; i < people; i += 1) {
    const stage = Math.min(stages.length - 1, Math.floor(i / stageSize)), fresh = random() < stages[stage] ? 1 : 0, wrong = random() < (fresh ? bad : good);
    seen[fresh] += 1; errors[fresh] += wrong; if (fresh && wrong && !shadow) hit += 1; dots.push([fresh, wrong]);
    if (seen[1] >= 50 && i % 20 === 0) {
      const old = seen[0] >= 50 ? errors[0] / seen[0] : good, now = errors[1] / seen[1], n = seen[0] >= 50 ? 1 / seen[0] : 0, all = (errors[0] + errors[1]) / (seen[0] + seen[1]) || good, noise = Math.sqrt(all * (1 - all) * (1 / seen[1] + n));
      if (now - old > proof * noise) return { stopped: i + 1, hit, seen, errors, dots, stage };
    }
  }
  return { stopped: 0, hit, seen, errors, dots, stage: stages.length - 1 };
}
