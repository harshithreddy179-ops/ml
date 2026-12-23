// Climbing a leaderboard with coin tosses: only the public score tells which guesses to keep.
export function board(open, secret, random) {
  const n = open + secret, truth = Array.from({ length: n }, () => random() < 0.5), votes = new Float64Array(n), history = []; let entries = 0;
  const score = (g, from, to) => { let k = 0; for (let i = from; i < to; i += 1) k += g(i) === truth[i]; return k / (to - from); };
  const team = (i) => votes[i] > 0;
  return {
    history, get entries() { return entries; },
    enter() { const guess = Array.from({ length: n }, () => random() < 0.5); if (score((i) => guess[i], 0, open) > 0.5) guess.forEach((v, i) => { votes[i] += v ? 1 : -1; }); entries += 1; const at = { entries, open: score(team, 0, open), secret: score(team, open, n) }; history.push(at); return at; },
  };
}
