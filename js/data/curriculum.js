// The whole curriculum in one place: levels, modules, prerequisites, lessons.
// `hours` are our own planning estimates, not measurements of real learners.
// A module is only linked in the interface once it has lessons.

export const PHASES = {
  1: 'The foundation', 2: 'Foundations', 3: 'Classical ML', 4: 'Advanced ML',
  5: 'Deep learning', 6: 'Modern AI', 7: 'Production and research', 8: 'Final polish',
};

export const LEVELS = [
  { id: 0, title: 'Foundations', goal: 'Speak the language: what learning means, Python, and the maths behind every later idea.' },
  { id: 1, title: 'Classical machine learning', goal: 'Build, test and trust models on tables of data. Most working ML still lives here.' },
  { id: 2, title: 'Advanced machine learning', goal: 'Squeeze more from data, and find out honestly whether a model works.' },
  { id: 3, title: 'Deep learning', goal: 'Stack simple units into networks that see, read and remember.' },
  { id: 4, title: 'Modern AI and language models', goal: 'Understand the systems behind today’s assistants, and build with them.' },
  { id: 5, title: 'Production ML', goal: 'Keep a model useful after the notebook closes.' },
  { id: 6, title: 'Research and mastery', goal: 'Read papers, test claims, and add something of your own.' },
];

const m = (n, level, phase, hours, title, needs, why, topics) => ({ n, id: `m${n}`, level, phase, hours, title, needs, why, topics: topics.split('; ') });

export const MODULES = [
  m(1, 0, 2, 5, 'What is machine learning?', [], 'Everything else is a variation on one move: improve at a task by adjusting to examples.', 'AI, ML and deep learning; Traditional programming vs ML; Supervised learning; Unsupervised learning; Reinforcement learning; What it means for a machine to learn; Real-world applications; Types of ML problems; What ML cannot do'),
  m(2, 0, 2, 30, 'Python for machine learning', [], 'Python is where the field’s tools live. If you know C++ basics, most of this is new spelling.', 'Variables, types and operators; User input; Conditions and loops; Lists and tuples; Dictionaries and sets; Functions; Errors and files; Classes and objects; NumPy arrays; Broadcasting; pandas tables; Data cleaning; Grouping and merging; Dates and time series basics; Matplotlib; Seaborn; Jupyter notebooks'),
  m(3, 0, 2, 30, 'Mathematics for ML', [1], 'Vectors hold the data, derivatives say which way to improve, probability measures doubt.', 'Vectors, matrices and vector spaces; Dot products; Matrix multiplication; Eigenvalues and eigenvectors; Singular value decomposition; Limits and derivatives; Chain rule; Partial derivatives and gradients; Jacobians and Hessians; Probability distributions; Bayes’ theorem; Expectation, variance and covariance; Maximum likelihood; Hypothesis testing; Confidence intervals; Gradient descent; Stochastic gradient descent, momentum and Adam; Convexity'),
  m(4, 1, 3, 10, 'ML workflows', [2, 3], 'Most failed projects fail here: leaked data, the wrong split, the wrong metric.', 'Features and labels; Training, validation and test sets; Missing values; Feature scaling; Categorical variables; Data leakage; Overfitting and underfitting; Bias and variance; Cross-validation; Evaluation metrics'),
  m(5, 1, 3, 12, 'Regression', [3], 'The smallest complete learning machine. Neural networks reuse every part of it.', 'Linear regression; Multiple linear regression; Polynomial regression; Mean squared error; Mean absolute error; R-squared; Gradient descent for regression; Ridge regression; Lasso regression'),
  m(6, 1, 3, 12, 'Classification', [5], 'Turns a fitted line into a decision with a confidence attached.', 'Logistic regression; Sigmoid function; Decision boundaries; Multiclass classification; Softmax; Confusion matrix; Precision and recall; F1 score; ROC and AUC; Threshold selection'),
  m(7, 1, 3, 24, 'Core ML algorithms', [4, 6], 'Different assumptions suit different data. This is the toolbox.', 'K-nearest neighbours; Naive Bayes; Decision trees; Random forests; Bagging; Boosting; Gradient boosting; XGBoost concepts; Support vector machines; Kernel methods; Ensemble learning'),
  m(8, 1, 3, 16, 'Unsupervised learning', [3, 4], 'Labels are expensive. Structure can often be found without them.', 'K-means; Hierarchical clustering; DBSCAN; Gaussian mixture models; PCA; t-SNE; UMAP; Anomaly detection'),
  m(9, 2, 4, 10, 'Feature engineering', [7], 'On tabular data, better inputs often beat a cleverer model.', 'Feature selection; Feature extraction; Encoding; Polynomial features; Interaction features; Feature importance; Permutation importance; SHAP intuition'),
  m(10, 2, 4, 14, 'Evaluation and optimization', [7], 'Tuning is easy to do and easy to fool yourself with.', 'Hyperparameter tuning; Grid search; Random search; Bayesian optimization; Nested cross-validation; Calibration; Imbalanced datasets; Error analysis; Model interpretability'),
  m(11, 2, 4, 14, 'Time series', [5, 10], 'When order matters, ordinary validation quietly lets the model see the future.', 'Trend and seasonality; Stationarity; Autocorrelation; ARIMA; Forecasting; Time-series cross-validation; Feature-based forecasting; Modern forecasting approaches'),
  m(12, 2, 4, 12, 'Recommendation systems', [8, 10], 'Millions of blanks in one giant table, and a feedback loop with real people.', 'Collaborative filtering; Content-based filtering; Matrix factorization; Similarity measures; Cold-start problems; Ranking systems; Recommendation evaluation'),
  m(13, 3, 5, 20, 'Neural networks', [6], 'Many small regressions, stacked and trained together.', 'Neurons and perceptrons; Weights and biases; Activation functions; Forward propagation; Backpropagation; Computational graphs; Initialization; Optimizers'),
  m(14, 3, 5, 16, 'Deep learning frameworks', [2, 13], 'PyTorch does the calculus for you, once you know what it is doing.', 'PyTorch fundamentals; Tensors; Autograd; Datasets and DataLoaders; Training loops; Evaluation; GPU concepts; Checkpointing'),
  m(15, 3, 5, 18, 'CNNs and computer vision', [14], 'One small filter, slid everywhere: the idea that made vision work.', 'Image representation; Convolution; Padding and stride; Pooling; CNN architectures; Transfer learning; Object detection; Image segmentation'),
  m(16, 3, 5, 14, 'Sequence models', [14], 'Memory, why it fades, and the fix that led to transformers.', 'Sequential data; RNNs; Vanishing gradients; LSTMs; GRUs; Embeddings; Attention; Sequence-to-sequence models'),
  m(17, 3, 5, 18, 'Transformers', [16], 'The architecture under almost every modern language model.', 'Self-attention; Query, key and value; Scaled dot-product attention; Multi-head attention; Positional encoding; Transformer blocks; Encoder and decoder; BERT-style models; GPT-style models'),
  m(18, 4, 6, 16, 'Large language models', [17], 'Predict the next token, at scale. Then see what that does and does not buy.', 'Tokenization; Pretraining; Next-token prediction; Context windows; Sampling; Temperature; Top-k and top-p; Fine-tuning; Instruction tuning; Alignment concepts'),
  m(19, 4, 6, 18, 'LLM engineering', [18], 'Turning a fluent model into a dependable part of a system.', 'Prompt engineering; Structured outputs; Function calling; Retrieval-augmented generation; Vector databases; Semantic search; Chunking; Reranking; Evaluation; Hallucinations; LLM security'),
  m(20, 4, 6, 20, 'Advanced AI systems', [19], 'Making models smaller, faster, more capable, and measuring if they are.', 'LoRA; QLoRA; Quantization; Distillation; Model serving; Inference optimization; Agents; Multimodal models; Diffusion models; Generative AI evaluation'),
  m(21, 5, 7, 14, 'Production machine learning', [10], 'The world changes after you ship. Models do not notice on their own.', 'Model deployment; APIs; Model serialization; Batch and real-time inference; Monitoring; Data drift; Concept drift; Retraining; Experiment tracking; Reproducibility'),
  m(22, 5, 7, 14, 'MLOps', [21], 'The plumbing that lets a team change a model without fear.', 'ML pipelines; Dataset versioning; Model versioning; CI/CD concepts; Containerization; Cloud ML infrastructure; Deployment strategies'),
  m(23, 6, 7, 16, 'Research foundations', [10, 13], 'How to tell a real result from a lucky one, including your own.', 'Reading research papers; Experimental design; Ablation studies; Reproducing papers; Benchmarking; Statistical significance; Identifying limitations'),
  m(24, 6, 7, 40, 'Specializations', [23], 'Go deep in one direction, with enough breadth to talk to the others.', 'Computer vision; Natural language processing; Generative AI; Reinforcement learning; Recommendation systems; Time series; Graph neural networks; Scientific ML; ML systems; AI research'),
  m(25, 6, 7, 10, 'Career and portfolio', [10], 'Show what you can do, honestly, to people who can tell the difference.', 'ML engineer; Applied scientist; AI researcher; Data science careers; ML systems engineering; Open-source contributions; Kaggle competitions; Building a portfolio; Interview preparation; A realistic 12-month roadmap'),
];

// kind: 'code' and 'idea' lessons need fewer sections than the full set. practice: the matching topic of practice problems.
export const LESSONS = [
  {
    id: 'what-is-machine-learning', module: 'm1', file: 'content/foundations/what-is-machine-learning.md',
    title: 'What it means for a machine to learn', minutes: 25,
    summary: 'Write a rule yourself, then watch a program find a better one by counting its own mistakes.',
    formulas: [['A model is a function with a setting', '\\hat{y} = f(x;\\,\\theta)'], ['Learning is a search', '\\theta^* = \\arg\\min_\\theta \\text{mistakes}(\\theta)']],
  },
  {
    id: 'types-of-ml-problems', module: 'm1', file: 'content/foundations/types-of-ml-problems.md', kind: 'idea',
    title: 'Which kind of problem is this?', minutes: 20,
    summary: 'Two questions that turn a vague wish into a problem machine learning can or cannot solve.',
    formulas: [],
  },
  {
    id: 'python-first-steps', module: 'm2', file: 'content/python/python-first-steps.md', kind: 'code', practice: 'basics',
    title: 'First steps in Python', minutes: 35,
    summary: 'Names, numbers, text and input: enough to write a two-line model.',
    formulas: [],
  },
  {
    id: 'python-control-flow', module: 'm2', file: 'content/python/python-control-flow.md', kind: 'code', practice: 'flow',
    title: 'Choosing and repeating', minutes: 35,
    summary: 'if, for and while, and the one-line lists that Python programmers love.',
    formulas: [],
  },
  {
    id: 'python-lists-tuples', module: 'm2', file: 'content/python/python-lists-tuples.md', kind: 'code', practice: 'lists',
    title: 'Lists and tuples', minutes: 35,
    summary: 'Keep values in order, cut out slices, and avoid the classic two-names surprise.',
    formulas: [],
  },
  {
    id: 'python-functions', module: 'm2', file: 'content/python/python-functions.md', kind: 'code', practice: 'functions',
    title: 'Functions', minutes: 40,
    summary: 'Give a piece of work a name, watch its frames, and pass one function to another.',
    formulas: [],
  },
  {
    id: 'python-dicts-sets', module: 'm2', file: 'content/python/python-dicts-sets.md', kind: 'code', practice: 'dicts',
    title: 'Dictionaries and sets', minutes: 35,
    summary: 'Look things up by name, count words, and find overlaps in one step.',
    formulas: [],
  },
  {
    id: 'python-errors-files', module: 'm2', file: 'content/python/python-errors-files.md', kind: 'code', practice: 'files',
    title: 'Errors and files', minutes: 35,
    summary: 'Read a traceback from the bottom, and read messy files without crashing or lying.',
    formulas: [],
  },
  {
    id: 'python-classes', module: 'm2', file: 'content/python/python-classes.md', kind: 'code', practice: 'classes',
    title: 'Classes and objects', minutes: 35,
    summary: 'What fit and predict really are, by writing a tiny model of your own.',
    formulas: [],
  },
  {
    id: 'numpy-arrays', module: 'm2', file: 'content/python/numpy-arrays.md', kind: 'code', practice: 'numpy',
    title: 'NumPy arrays', minutes: 45,
    summary: 'Work on a million numbers at once, without a loop.',
    formulas: [['Shape after a sum over an axis', '(n, m) \\xrightarrow{\\text{axis}=0} (m,)']],
  },
  {
    id: 'numpy-broadcasting', module: 'm2', file: 'content/python/numpy-broadcasting.md', kind: 'code', practice: 'numpy-math',
    title: 'Broadcasting and matrix operations', minutes: 45,
    summary: 'The rule for unequal shapes, and a thousand predictions in one line.',
    formulas: [['Predictions for every row', '\\hat y = Xw + b'], ['Standardising a column', 'z = \\dfrac{x-\\mu}{\\sigma}']],
  },
  {
    id: 'pandas-tables', module: 'm2', file: 'content/python/pandas-tables.md', kind: 'code', practice: 'pandas',
    title: 'Tables with pandas', minutes: 45,
    summary: 'Load 344 real penguins, look at them properly, and pick out what you need.',
    formulas: [],
  },
  {
    id: 'pandas-cleaning', module: 'm2', file: 'content/python/pandas-cleaning.md', kind: 'code', practice: 'cleaning',
    title: 'Cleaning messy data', minutes: 45,
    summary: 'Repair a broken table step by step, without inventing facts.',
    formulas: [],
  },
  {
    id: 'pandas-grouping', module: 'm2', file: 'content/python/pandas-grouping.md', kind: 'code', practice: 'pandas',
    title: 'Grouping, joining and dates', minutes: 50,
    summary: 'Answer “per something” questions, join tables without double counting, and meet time series.',
    formulas: [],
  },
  {
    id: 'matplotlib-charts', module: 'm2', file: 'content/python/matplotlib-charts.md', kind: 'code', practice: 'plots',
    title: 'Charts with Matplotlib and seaborn', minutes: 45,
    summary: 'Draw a chart that answers a question, and catch the one that lies.',
    formulas: [],
  },
  {
    id: 'vectors', module: 'm3', file: 'content/mathematics/vectors.md', practice: 'maths',
    title: 'Vectors and the dot product', minutes: 40,
    summary: 'Arrows, lists of numbers, and the one operation nearly every model is made of.',
    formulas: [['Dot product', 'a\\cdot b = \\sum_i a_i b_i'], ['Length', '\\lVert a\\rVert = \\sqrt{a\\cdot a}'], ['Cosine similarity', '\\cos\\varphi = \\dfrac{a\\cdot b}{\\lVert a\\rVert\\lVert b\\rVert}']],
  },
  {
    id: 'matrices', module: 'm3', file: 'content/mathematics/matrices.md', practice: 'maths',
    title: 'Matrices as movements', minutes: 45,
    summary: 'Four numbers that move a whole plane, and what it means when they flatten it.',
    formulas: [['Item of a product', '(AB)_{ij}=\\sum_k A_{ik}B_{kj}'], ['Determinant', '\\det = ad-bc']],
  },
  {
    id: 'eigen-and-svd', module: 'm3', file: 'content/mathematics/eigen-and-svd.md',
    title: 'Eigenvectors and the SVD', minutes: 45,
    summary: 'The directions a matrix leaves alone, and how to take any matrix apart.',
    formulas: [['Eigenvector', 'Av=\\lambda v'], ['SVD', 'A=U\\Sigma V^\\top']],
  },
  {
    id: 'derivatives', module: 'm3', file: 'content/mathematics/derivatives.md', practice: 'maths',
    title: 'Derivatives and the chain rule', minutes: 45,
    summary: 'Zoom in until a curve is straight. Then multiply slopes along a chain.',
    formulas: [['Derivative', 'f\'(x)=\\lim_{h\\to0}\\dfrac{f(x+h)-f(x)}{h}'], ['Chain rule', '\\dfrac{dy}{dx}=\\dfrac{dy}{du}\\dfrac{du}{dx}'], ['Sigmoid', '\\sigma\'=\\sigma(1-\\sigma)']],
  },
  {
    id: 'gradients', module: 'm3', file: 'content/mathematics/gradients.md',
    title: 'Gradients, Jacobians and Hessians', minutes: 50,
    summary: 'One slope for every setting, collected into the arrow that training follows.',
    formulas: [['Gradient', '\\nabla f=\\left[\\dfrac{\\partial f}{\\partial x_1},\\dots\\right]'], ['Slope in direction u', '\\nabla f\\cdot u'], ['Jacobian', 'J_{ij}=\\dfrac{\\partial f_i}{\\partial x_j}']],
  },
  {
    id: 'gradient-descent', module: 'm3', file: 'content/mathematics/gradient-descent.md',
    title: 'Gradient descent: walking downhill in fog', minutes: 35,
    summary: 'How a model finds better settings using only the slope under its feet.',
    formulas: [['The update rule', '\\theta \\leftarrow \\theta - \\eta\\,\\nabla L(\\theta)'], ['Slope, measured numerically', "f'(x) \\approx \\dfrac{f(x+h)-f(x-h)}{2h}"], ['Safe step for a bowl', '0 < \\eta < \\dfrac{2}{\\text{curvature}}']],
  },
  {
    id: 'optimizers', module: 'm3', file: 'content/mathematics/optimizers.md',
    title: 'Small batches, momentum and Adam', minutes: 45,
    summary: 'Why nobody trains large models with plain gradient descent, and what they do instead.',
    formulas: [['Momentum', 'v\\leftarrow\\beta v+g,\\ \\theta\\leftarrow\\theta-\\eta v'], ['Noise of a batch', '\\propto 1/\\sqrt{|B|}']],
  },
  {
    id: 'probability-and-bayes', module: 'm3', file: 'content/mathematics/probability-and-bayes.md',
    title: 'Probability and Bayes’ theorem', minutes: 45,
    summary: 'Why a positive test can still mean you are probably well.',
    formulas: [['Conditional', 'P(A\\mid B)=\\dfrac{P(A,B)}{P(B)}'], ['Bayes', 'P(A\\mid B)=\\dfrac{P(B\\mid A)P(A)}{P(B)}']],
  },
  {
    id: 'distributions', module: 'm3', file: 'content/mathematics/distributions.md',
    title: 'Distributions, mean and variance', minutes: 45,
    summary: 'Describe anything that varies, and see why averages form a bell.',
    formulas: [['Expectation', '\\mathbb E[X]=\\sum_x xP(x)'], ['Variance', '\\mathbb E[X^2]-\\mu^2'], ['Spread of an average', '\\sigma/\\sqrt n']],
  },
  {
    id: 'estimation', module: 'm3', file: 'content/mathematics/estimation.md',
    title: 'Estimating, and admitting doubt', minutes: 50,
    summary: 'Likelihood, confidence intervals and tests: is model B really better?',
    formulas: [['Maximum likelihood', '\\hat\\theta=\\arg\\min_\\theta-\\sum\\ln p(x_i;\\theta)'], ['95% interval', '\\bar x\\pm1.96\\,\\dfrac{s}{\\sqrt n}']],
  },
  {
    id: 'linear-regression', module: 'm5', file: 'content/classical-ml/linear-regression.md',
    title: 'Linear regression: the smallest learning machine', minutes: 45,
    summary: 'Fit a line three ways: by hand, by gradient descent, and with one exact formula.',
    formulas: [['The model', '\\hat{y} = wx + b'], ['Mean squared error', '\\text{MSE} = \\dfrac{1}{n}\\sum_{i=1}^{n}(\\hat{y}_i - y_i)^2'], ['Gradients', '\\dfrac{\\partial L}{\\partial w} = \\dfrac{2}{n}\\sum(\\hat{y}_i-y_i)x_i'], ['', '\\dfrac{\\partial L}{\\partial b} = \\dfrac{2}{n}\\sum(\\hat{y}_i-y_i)'], ['Exact answer', 'w^* = \\dfrac{\\operatorname{cov}(x,y)}{\\operatorname{var}(x)}']],
  },
];

export const moduleById = (id) => MODULES.find((x) => x.id === id);
export const lessonById = (id) => LESSONS.find((x) => x.id === id);
export const lessonsOf = (moduleId) => LESSONS.filter((l) => l.module === moduleId);
/** Phases whose modules are finished, so nothing in them is still to come. */
export const DONE_PHASES = [1, 2];
export const isComplete = (mod) => DONE_PHASES.includes(mod.phase);
export const isLive = (mod) => lessonsOf(mod.id).length > 0;
export const totalHours = () => MODULES.reduce((sum, x) => sum + x.hours, 0);

/** Weeks per module at a pace. Returns running totals so a plan can be drawn. */
export function plan(hoursPerWeek) {
  let hours = 0;
  return MODULES.map((mod) => {
    const from = hours / hoursPerWeek;
    hours += mod.hours;
    return { mod, from, to: hours / hoursPerWeek };
  });
}
