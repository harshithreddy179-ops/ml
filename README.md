# MINDCRAFT

A free, interactive machine learning university that runs in a browser tab. You learn by moving things: every idea comes as plain words, a working model you can break, the mathematics, and code you can check.

**Live site:** https://mindcraft-ml.vercel.app

No accounts, no server, no build step, no framework. It is designed for a 4 GB laptop or a phone.

## Run it

```
git clone https://github.com/harshithreddy179-ops/ml && cd ml
node tests/serve.mjs          # then open http://localhost:4173
```

Any static file server works, for example `python3 -m http.server`. Opening `index.html` straight from the disk does not, because browsers block JavaScript modules there. The Node server also applies the same security policy as production.

## The plan

One phase at a time. Each one is finished, tested and deployed before the next begins.

- [x] **Phase 1. Foundation.** Architecture, design system, home page, navigation, routing, themes, Markdown lessons, progress, search, first laboratories, first three lessons, deployment
- [ ] **Phase 2. Python and mathematics.** Python for ML, linear algebra, calculus, probability and statistics, with their laboratories
- [ ] **Phase 3. Classical machine learning.** Workflows, regression in depth, classification, trees and ensembles, clustering, PCA
- [ ] **Phase 4. Advanced machine learning.** Feature engineering, tuning, interpretability, time series, recommenders, responsible ML
- [ ] **Phase 5. Deep learning.** Networks from scratch, backpropagation, convolution, sequences, attention
- [ ] **Phase 6. Modern AI.** Transformers, language models, retrieval, agents, generative models
- [ ] **Phase 7. Research and production.** MLOps, evaluation, reading and reproducing papers
- [ ] **Phase 8. Projects and polish.** The twenty projects, career tools, offline use, a full audit

### What Phase 1 contains

- [x] Home page: a real classifier sorting real handwriting, a scroll story through one prediction, a digit reader you can draw for and teach, its real test results
- [x] Five laboratories: linear regression, decision boundary, digit reader, gradient descent, rule against data
- [x] Three complete lessons with laboratories, exercises, quizzes and notebooks
- [x] Learning path for 25 modules with a weekly planner
- [x] Glossary, search, algorithm pages, reading list, career page
- [x] Progress on this device: streaks, spaced review, achievements, export and import
- [x] Light and dark themes, keyboard use, reduced motion, 360px screens

Anything not built yet is labelled with its phase in the site. There are no placeholder buttons.

## How it is put together

```
index.html            the shell; everything else loads when needed
css/                  tokens, base, layout, components, visualizations, pages
js/
  app.js  router.js   navigation, page loading and clean-up
  dom.js              h() and s() build elements from text nodes; no HTML strings anywhere
  markdown.js         lesson format to a tree      render.js   tree to elements
  progress.js         saved progress, validation, reviews, achievements
  algorithms/         the machine learning itself: pure functions, no drawing
  visualizations/     the laboratories; each returns { el, destroy }
  views/              one file per page
  data/               curriculum, glossary, laboratories, projects, papers
  vendor/katex/       KaTeX, loaded only on pages with formulas
content/              lessons in Markdown
training/             the script that trains the digit reader
notebooks/            generated from the lessons
tests/
```

**Adding a lesson:** write a Markdown file in `content/`, add one entry to `LESSONS` in `js/data/curriculum.js`, run the tests. They check that every section, link, term, formula and quiz is sound.

## Tests

```
npm test                            # the maths, the lessons, search, saved progress
python3 tests/check_python.py       # runs the Python in every lesson and compares the printed output
npm install && npx playwright install chromium && npm run test:browser
```

The browser tests open every page at 360px and 1280px in both themes and look for sideways scrolling, console errors, small touch targets and accessibility failures. They also train the models, draw digits with a mouse, take the quizzes, reload, export, import and feed in hostile files.

## What is real, and what is not

- Every model on the site is computed in your browser. Nothing is a recording.
- The digit reader has 650 numbers, trained in Python by `training/train_digits.py`. It reads 440 of 450 held-out digits correctly (97.8%). Those digits come from the same 13 writers as the training set, so expect less on yours. It cannot say "this is not a digit".
- The regression and mango datasets are invented, and the pages say so.
- Hours in the learning path are planning estimates, not measurements.

## Known limits

| Limit | What we do about it |
|---|---|
| A browser cannot train large networks | Phases 5 and 6 use small models that really run, and link to free notebooks for the rest |
| Running Python in the page needs a download of several megabytes | It stays out for now. Lessons ship as notebooks |
| Progress lives in one browser | Export and import on the progress page |
| Addresses use `#/`, so search engines see one page | Acceptable for now, to be revisited in Phase 8 |

## Privacy and safety

Drawings and progress never leave the device. Text is never inserted as HTML, imported files are validated field by field, code is never executed, and a strict content security policy in `vercel.json` blocks third-party scripts.

## Credits

Handwriting: E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, CC BY 4.0. Fonts: Instrument Sans, Source Serif 4 and JetBrains Mono, SIL Open Font License. Formulas: KaTeX, MIT. Code: MIT, see `LICENSE`.
