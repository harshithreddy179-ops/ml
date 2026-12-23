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
- [x] **Phase 2. Python and mathematics.** 23 lessons on Python, NumPy, pandas, Matplotlib, linear algebra, calculus, probability and statistics, with 13 laboratories, 141 practice problems, 23 writing tasks and 4 projects
- [x] **Phase 3. Classical machine learning.** 23 lessons on workflows, regression, classification, eight core algorithms and unsupervised learning, with 13 laboratories, 12 algorithm pages and 7 projects
- [x] **Phase 4. Advanced machine learning.** 17 lessons on feature engineering, explaining models, tuning, calibration, rare cases, time series and recommenders, with 16 laboratories, 6 algorithm pages and 7 projects
- [x] **Phase 5. Deep learning.** 19 lessons on networks from scratch, PyTorch, images, sequences and text, attention and transformers, with 20 laboratories, 7 algorithm pages, 4 projects and 27 practice problems for scikit-learn and PyTorch
- [x] **Phase 6. Modern AI.** 18 lessons on language models, prompts, search, retrieval, tools, safety, LoRA, smaller and faster models, agents, pictures and words, and diffusion, with 20 laboratories, 6 algorithm pages and 8 projects
- [x] **Phase 7. Research and production.** 26 lessons on saving, serving, watching and releasing models, on reading papers and running fair experiments, on five special directions and on careers, with 23 laboratories, 3 algorithm pages, 5 projects, ten specialization paths and a 12-month plan
- [x] **Phase 8. Polish.** Every formula, question, exercise, program and link checked once more, every page tested on a phone and a laptop, and a faster first page

### What Phase 1 contains

- [x] Home page: a real classifier sorting real handwriting, a scroll story through one prediction, a digit reader you can draw for and teach, its real test results
- [x] Five laboratories: linear regression, decision boundary, digit reader, gradient descent, rule against data
- [x] Three complete lessons with laboratories, exercises, quizzes and notebooks
- [x] Learning path for 25 modules with a weekly planner
- [x] Glossary, search, algorithm pages, reading list, career page
- [x] Progress on this device: streaks, spaced review, achievements, export and import
- [x] Light and dark themes, keyboard use, reduced motion, 360px screens

### What Phase 2 contains

- [x] Module 1: what learning is, and recognising problem types
- [x] Module 2: variables, input, control flow, lists, tuples, functions, dictionaries, sets, errors, files, classes; NumPy arrays, types, indexing, statistics, text and set functions, broadcasting, matrix operations; pandas Series and DataFrames, cleaning, missing data, types, renaming, duplicates, grouping, merging, reshaping, dates; Matplotlib and seaborn
- [x] Module 3: vectors, matrices, eigenvectors, SVD, limits, derivatives, chain rule, gradients, Jacobian, Hessian, gradient descent, SGD, momentum, Adam, probability, Bayes, distributions, likelihood, confidence intervals, tests
- [x] A program stepper that replays recordings of real Python, laboratories for arrays, cleaning, data exploration and mathematics
- [x] Practice problems checked against recorded output, with a notebook of tested writing tasks for each topic
- [x] Four projects with starter code, tests, hints and solutions that stay closed until opened

### What Phase 3 contains

- [x] Module 4: the workflow, preparing features, overfitting, cross-validation
- [x] Module 5: multiple regression and its metrics, polynomial features, ridge and lasso
- [x] Module 6: logistic regression, softmax, precision and recall, ROC curves and thresholds
- [x] Module 7: nearest neighbours, naive Bayes, decision trees, random forests, gradient boosting, support vector machines
- [x] Module 8: K-means, DBSCAN, hierarchical clustering, Gaussian mixtures, PCA, t-SNE and UMAP, anomaly detection
- [x] Laboratories that train the real algorithms in the page, checked against scikit-learn and SciPy
- [x] Projects: house prices, student marks, Titanic, spam, language detection, Iris, customer groups

### What Phase 4 contains

- [x] Module 9: crafting, encoding and selecting features, permutation importance, Shapley values
- [x] Module 10: grid and random search, nested cross-validation, Bayesian optimization, calibration, rare cases and costs, error analysis, partial dependence
- [x] Module 11: trend and season, autocorrelation, stationarity, ARIMA, backtesting, forecasting with lagged features
- [x] Module 12: collaborative filtering, matrix factorization, ranking measures, newcomers
- [x] Projects: loan approval, customer churn, ride cancellation, card fraud, film review sentiment, hate speech detection, film recommendations

### What Phase 5 contains

- [x] Module 13: one neuron, layers and activation functions, backpropagation, starting weights and slopes that vanish
- [x] Module 14: tensors and autograd, the training loop and how to read its curves, dropout, normalization, early stopping
- [x] Module 15: convolution, convolutional networks, transfer learning, detection and segmentation
- [x] Module 16: word vectors, recurrent networks, LSTM and GRU, encoder and decoder, attention
- [x] Module 17: self-attention, several heads and places, the transformer block, BERT and GPT
- [x] Small models trained for this site that really run in the page: a digit network, a date translator, two transformers with a million numbers each that read old children's books
- [x] Projects: a network from scratch, reading PIN codes, a door that opens for the cat, a mini-transformer
- [x] Practice sets "Building and testing models" and "PyTorch: shapes and training"

### What Phase 6 contains

- [x] Module 18: tokens, guessing the next token, choosing a word, the context window, from a text predictor to an assistant
- [x] Module 19: prompts and answers in a fixed form, search by words and by meaning, answers from your own documents, tools and the Model Context Protocol, grading a machine that writes, keeping an assistant safe
- [x] Module 20: LoRA, rounding and distillation, serving many people, agents, pictures and words in one space, diffusion, comparing generators
- [x] In the page itself: GPT-2's own tokenizer, a small network that paints digits out of noise, five LoRA voices for the story writer, a graph that finds the nearest of thousands, a reward model that learns your taste, and a program that checks and runs your tool calls
- [x] Recorded from published models: GPT-2 in four sizes, CLIP, GTR-T5 and Flan-T5
- [x] Projects: code reviewer, semantic search engine, questions to your own documents, study assistant, news brief, resume reviewer, office assistant, fine-tuning a small open model
- [x] Every project starts with a simple rule as the number to beat, and keeps half of its test questions sealed

### What Phase 7 contains

- [x] Module 21: model files, a model behind an address, overnight or on demand, drift of the inputs and of the rule itself, a logbook for experiments
- [x] Module 22: pipelines, versions of data and models, tests that stop bad models, containers and the cloud, careful releases
- [x] Module 23: reading papers, designing experiments, ablation studies, comparing models fairly, reproducing results
- [x] Module 24: learning by reward, policy gradients, graph networks, networks that obey a law of nature, training on many machines
- [x] Module 25: what the jobs are, a portfolio, open source and competitions, research internships, 48 interview questions to answer aloud
- [x] Ten specialization paths, each with its daily work, its difficulties, lessons, free courses, papers, projects and three things to be able to do
- [x] A year planned by goal and hours a week, kept on this device
- [x] Projects: an end-to-end pipeline that replays a year of bike rentals, and four research projects (reproduce a paper, study a technique, implement an algorithm, test an idea of your own)

### What Phase 8 contains

- [x] Every formula, quiz question and exercise of the 128 lessons read again and recalculated
- [x] Every Python program on the site run again and compared with the output on its page
- [x] Links to papers, documentation and datasets opened
- [x] Every page opened at 360 and 1280 pixels, light and dark, with axe-core and without a single console error
- [x] Every laboratory timed on a processor slowed down four times, to find what would stutter on a cheap phone
- [x] The files of the first page load side by side. The search window and the glossary follow afterwards
- [x] Boxes that scroll sideways can be reached with the Tab key, and boxes that show everything are no stop on the way

### Written for beginners

- [x] Formulas come with a table that names every symbol, how to say it and what it means
- [x] Programs are explained line by line. Pointing at an explanation lights its lines
- [x] Lessons stop for a moment of thinking, and end with three exercises: warm-up, step up, stretch
- [x] Each module shows a mastery ladder: read it, remember it, use it, build with it
- [x] On a phone, long lines of code, tables and formulas fold instead of scrolling sideways
- [x] The same format in every lesson, enforced by a test

### Getting around

- [x] In a lesson, one sidebar holds its contents in five steps, the other lessons of the module and the site menu. On a phone, a bar under the top edge does the same
- [x] The site remembers the section where you stopped, and Back returns to the line you left
- [x] "Find your starting point": eight descriptions, or up to eight questions that stop where something is missing
- [x] Courses open in place to show their lessons. Courses, laboratories, algorithms, projects and the glossary have filters
- [x] Previous and next on every lesson, module, laboratory, algorithm and project, and links from each lesson to what belongs to it
- [x] Search covers pages too, and opens with where you stopped, reviews that are due and your bookmarks

Anything not built yet is labelled with its phase in the site. There are no placeholder buttons.

## How it is put together

```
index.html            the shell; everything else loads when needed
css/                  tokens, base, layout, components, visualizations, pages, navigation
js/
  app.js  router.js   the shell, page loading and clean-up
  nav.js  places.js   contents, filters and pagers; where Back returns to
  dom.js              h() and s() build elements from text nodes; no HTML strings anywhere
  markdown.js         lesson format to a tree      render.js   tree to elements
  progress.js         saved progress, validation, reviews, achievements
  algorithms/         the machine learning itself: pure functions, no drawing
  visualizations/     the laboratories; each returns { el, destroy }
  views/              one file per page
  data/               curriculum, glossary, laboratories, projects, papers
  vendor/katex/       KaTeX, loaded only on pages with formulas
content/              lessons in Markdown
training/             scripts that train the small models, record the large ones and build the datasets
notebooks/            generated from the lessons
tests/
```

**Adding practice problems:** edit `training/practice/*.py` and run `python3 training/build_practice.py --update`. It runs every problem in Python and writes `assets/data/practice.json` and the notebooks. It needs PyTorch too.

**The search project** reads the lessons themselves. After changing them, run `node training/build_library.mjs` and check that project again, because its numbers change. It holds the 102 lessons of modules 1 to 20.

**Adding a lesson:** write a Markdown file in `content/`, add one entry to `LESSONS` in `js/data/curriculum.js`, run the tests. They check that every section, link, term, formula and quiz is sound.

## Tests

```
npm test                            # the maths, the lessons, search, saved progress
python3 tests/check_python.py       # runs the Python in every lesson and project, and compares the printed output
npm install && npx playwright install chromium && npm run test:browser
```

The Python check needs numpy, pandas, scipy, scikit-learn, sympy, matplotlib, seaborn, statsmodels, shap, optuna and implicit, and for modules 21 to 24 also fastapi, httpx, onnxruntime, skl2onnx, skops, joblib, mlflow, pytest, gymnasium and networkx. Lessons on deep learning also need torch, torchvision, transformers, torch-geometric and Pillow; torchvision downloads the weights of its pretrained networks once. Lessons and projects on modern AI also need sentence-transformers, peft, trl, datasets, diffusers, torchao, faiss-cpu, mcp and pydantic, and about 10 GB of published models from the Hugging Face hub. If those live in another environment, name its interpreter: `TORCH_PYTHON=/path/to/python python3 tests/check_python.py`. Add the names of lessons or projects to check only these. Networks add numbers in an order that depends on the number of threads, so the check uses two.

The browser tests open every page at 360px and 1280px in both themes and look for sideways scrolling, console errors, small touch targets and accessibility failures. They also train the models, draw digits with a mouse, translate a date, let the story writer write, take the quizzes, reload, export, import and feed in hostile files.

## What is real, and what is not

- Almost every laboratory computes its model in your browser. Some replay measurements of larger networks: the training doctor, early stopping, borrowed eyes, object detection, the 144 heads of RoBERTa, the switches of the transformer block, and the laboratories that need GPT-2, CLIP, GTR-T5 or Flan-T5. Each says so, and names the script in `training/` that made the recording.
- The digit reader has 650 numbers, trained in Python by `training/train_digits.py`. It reads 440 of 450 held-out digits correctly (97.8%). Those digits come from the same 13 writers as the training set, so expect less on yours. It cannot say "this is not a digit".
- The regression and mango datasets are invented, and so are the Bengaluru house prices and the shoppers. Loans, churn, rides, card payments, shop sales, films with their ratings, and the comments about invented groups are simulated by `training/make_simulations.py`. The pages say so. The Titanic, message, student, language, film review and carbon dioxide data are real.
- The story writer has 1,002,240 numbers and has read four books. It has learned spelling, common words and the beginnings of grammar, not sense. The date translator was trained on invented dates and gives an answer to any text, as such models do.
- The digit painter has 243,265 numbers and was trained for this site on MNIST. The five voices of the story writer are real LoRA adapters, trained on public domain books.
- The hostel handbook, the walking tours, the study notes, the news reports, the resumes, the office calendar, the bookings and the shop messages in Phase 6 are invented for this site. The summaries that the news project examines were really written by Flan-T5 Base, and read and marked by hand.
- In Phase 7, the 39 training runs, the 40 starts of the same network and the six model files are recordings of real runs (`training/record_production.py`). The bad files are described, never executed. The bike rentals are real. The paper with seven weak spots, the job adverts, and the visitors of a release are invented, and the pages say so.
- Sizes and context lengths of the language models from 2025 and 2026 come from Sebastian Raschka's LLM Architecture Gallery (December 2026).
- The algorithms are written for this site. `tests/classical.test.mjs` holds the classical ones against scikit-learn, SciPy, statsmodels and SHAP, and `tests/networks.test.mjs` holds the networks against PyTorch, and `tests/language.test.mjs` holds the language algorithms against the transformers library and scikit-learn, and `tests/production.test.mjs` holds the laboratories of Phase 7 against scikit-learn, SciPy, Gymnasium and NetworkX (the scripts `tests/make_*reference.py` write the references).
- Hours in the learning path are planning estimates, not measurements.

## Known limits

| Limit | What we do about it |
|---|---|
| A browser cannot train large networks | Small models that really run, recordings for the rest, and notebooks with every program |
| Running Python in the page needs a download of several megabytes | It stays out for now. Lessons ship as notebooks |
| Progress lives in one browser | Export and import on the progress page |
| Addresses use `#/`, so search engines see one page | Kept on purpose: the site runs on any plain file server, also from a folder on your own computer, without rewrites or a build step |

## Privacy and safety

Drawings and progress never leave the device. Text is never inserted as HTML, imported files are validated field by field, code is never executed, and a strict content security policy in `vercel.json` blocks third-party scripts.

## Credits

Penguins: K. Gorman, published as *palmerpenguins* by A. Horst, A. Hill and K. Gorman (2020), CC0. Handwriting: E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, CC BY 4.0. Messages: T. Almeida and J. Gómez Hidalgo, *SMS Spam Collection*, UCI, CC BY 4.0, filtered and shortened. Student marks: P. Cortez and A. Silva, *Student Performance*, UCI, CC BY 4.0. Languages: the Universal Declaration of Human Rights in twelve languages, United Nations. Bike rentals: H. Fanaee-T, *Bike Sharing*, UCI, CC BY 4.0, daily table, shortened and converted to ordinary units. Karate club: W. Zachary (1977), as distributed with NetworkX. Titanic passengers: the copy distributed with seaborn. Film reviews: B. Pang and L. Lee, *Seeing stars* (2005), sentence polarity dataset, CC BY 4.0, 4,000 sentences. Carbon dioxide: C. D. Keeling and T. P. Whorf, Mauna Loa Observatory, as distributed with statsmodels. 28 × 28 digits: Y. LeCun and C. Cortes, *MNIST*, CC BY-SA 3.0, 6,200 pictures. Photographs of pets: O. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, *Oxford-IIIT Pet Dataset*, CC BY-SA 4.0, cropped and reduced. Pictures for the convolution laboratory: Chelsea the cat by S. van der Walt, CC0, and Greek coins, Brooklyn Museum, no known copyright restrictions. Word vectors: *Explosion Vectors*, CC0, reduced to 64 numbers per word. Attention of RoBERTa: Y. Liu and others, as distributed in spaCy's English pipeline, MIT. Detection, segmentation and image features: pretrained models of torchvision, BSD. Books for the story models: L. Carroll, S. C. Bryant, T. W. Burgess and M. Edgeworth, public domain, Project Gutenberg. Books for the five voices and the plays: W. Shakespeare, the King James Bible, H. Melville, W. Whitman and J. Austen, public domain, Project Gutenberg, from the NLTK corpora. GPT-2 and its tokenizer: A. Radford and others, OpenAI (2019), modified MIT licence. Token counts of newer tokenizers: js-tiktoken, MIT. DistilGPT-2: Hugging Face, Apache 2.0. CLIP: A. Radford and others, OpenAI (2021), MIT. GTR-T5: J. Ni and others, and Flan-T5: H. W. Chung and others, Google, Apache 2.0. The scripts in `training/` turn the originals into the files in `assets/data`. Fonts: Instrument Sans, Source Serif 4 and JetBrains Mono, SIL Open Font License. Formulas: KaTeX, MIT. Code: MIT, see `LICENSE`.
