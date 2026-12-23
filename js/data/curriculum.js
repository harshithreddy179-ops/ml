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
// tasks: how many exercises the lesson holds, so that progress can be counted without loading its text.
export const LESSONS = [
  {
    id: 'what-is-machine-learning', module: 'm1', file: 'content/foundations/what-is-machine-learning.md',
    title: 'What it means for a machine to learn', minutes: 25, tasks: 3, needs: [],
    summary: 'Write a rule yourself, then watch a program find a better one by counting its own mistakes.',
    formulas: [['A model is a function with a setting', '\\hat{y} = f(x;\\,\\theta)'], ['Learning is a search', '\\theta^* = \\arg\\min_\\theta \\text{mistakes}(\\theta)']],
  },
  {
    id: 'types-of-ml-problems', module: 'm1', file: 'content/foundations/types-of-ml-problems.md', kind: 'idea',
    title: 'Which kind of problem is this?', minutes: 20, tasks: 3, needs: ['what-is-machine-learning'],
    summary: 'Two questions that turn a vague wish into a problem machine learning can or cannot solve.',
    formulas: [],
  },
  {
    id: 'python-first-steps', module: 'm2', file: 'content/python/python-first-steps.md', kind: 'code', practice: 'basics',
    title: 'First steps in Python', minutes: 35, tasks: 3, needs: [],
    summary: 'Names, numbers, text and input: enough to write a two-line model.',
    formulas: [],
  },
  {
    id: 'python-control-flow', module: 'm2', file: 'content/python/python-control-flow.md', kind: 'code', practice: 'flow',
    title: 'Choosing and repeating', minutes: 35, tasks: 3, needs: ['python-first-steps'],
    summary: 'if, for and while, and the one-line lists that Python programmers love.',
    formulas: [],
  },
  {
    id: 'python-lists-tuples', module: 'm2', file: 'content/python/python-lists-tuples.md', kind: 'code', practice: 'lists',
    title: 'Lists and tuples', minutes: 35, tasks: 3, needs: ['python-control-flow'],
    summary: 'Keep values in order, cut out slices, and avoid the classic two-names surprise.',
    formulas: [],
  },
  {
    id: 'python-functions', module: 'm2', file: 'content/python/python-functions.md', kind: 'code', practice: 'functions',
    title: 'Functions', minutes: 40, tasks: 3, needs: ['python-lists-tuples'],
    summary: 'Give a piece of work a name, watch its frames, and pass one function to another.',
    formulas: [],
  },
  {
    id: 'python-dicts-sets', module: 'm2', file: 'content/python/python-dicts-sets.md', kind: 'code', practice: 'dicts',
    title: 'Dictionaries and sets', minutes: 35, tasks: 3, needs: ['python-lists-tuples'],
    summary: 'Look things up by name, count words, and find overlaps in one step.',
    formulas: [],
  },
  {
    id: 'python-errors-files', module: 'm2', file: 'content/python/python-errors-files.md', kind: 'code', practice: 'files',
    title: 'Errors and files', minutes: 35, tasks: 3, needs: ['python-functions', 'python-dicts-sets'],
    summary: 'Read a traceback from the bottom, and read messy files without crashing or lying.',
    formulas: [],
  },
  {
    id: 'python-classes', module: 'm2', file: 'content/python/python-classes.md', kind: 'code', practice: 'classes',
    title: 'Classes and objects', minutes: 35, tasks: 3, needs: ['python-functions', 'python-dicts-sets'],
    summary: 'What fit and predict really are, by writing a tiny model of your own.',
    formulas: [],
  },
  {
    id: 'numpy-arrays', module: 'm2', file: 'content/python/numpy-arrays.md', kind: 'code', practice: 'numpy',
    title: 'NumPy arrays', minutes: 45, tasks: 3, needs: ['python-lists-tuples', 'python-functions'],
    summary: 'Work on a million numbers at once, without a loop.',
    formulas: [['Shape after a sum over an axis', '(n, m) \\xrightarrow{\\text{axis}=0} (m,)']],
  },
  {
    id: 'numpy-broadcasting', module: 'm2', file: 'content/python/numpy-broadcasting.md', kind: 'code', practice: 'numpy-math',
    title: 'Broadcasting and matrix operations', minutes: 45, tasks: 3, needs: ['numpy-arrays'],
    summary: 'The rule for unequal shapes, and a thousand predictions in one line.',
    formulas: [['Predictions for every row', '\\hat y = Xw + b'], ['Standardising a column', 'z = \\dfrac{x-\\mu}{\\sigma}']],
  },
  {
    id: 'pandas-tables', module: 'm2', file: 'content/python/pandas-tables.md', kind: 'code', practice: 'pandas',
    title: 'Tables with pandas', minutes: 45, tasks: 3, needs: ['python-dicts-sets', 'numpy-arrays'],
    summary: 'Load 344 real penguins, look at them properly, and pick out what you need.',
    formulas: [],
  },
  {
    id: 'pandas-cleaning', module: 'm2', file: 'content/python/pandas-cleaning.md', kind: 'code', practice: 'cleaning',
    title: 'Cleaning messy data', minutes: 45, tasks: 3, needs: ['pandas-tables'],
    summary: 'Repair a broken table step by step, without inventing facts.',
    formulas: [],
  },
  {
    id: 'pandas-grouping', module: 'm2', file: 'content/python/pandas-grouping.md', kind: 'code', practice: 'pandas',
    title: 'Grouping, joining and dates', minutes: 50, tasks: 3, needs: ['pandas-cleaning'],
    summary: 'Answer “per something” questions, join tables without double counting, and meet time series.',
    formulas: [],
  },
  {
    id: 'matplotlib-charts', module: 'm2', file: 'content/python/matplotlib-charts.md', kind: 'code', practice: 'plots',
    title: 'Charts with Matplotlib and seaborn', minutes: 45, tasks: 3, needs: ['pandas-tables'],
    summary: 'Draw a chart that answers a question, and catch the one that lies.',
    formulas: [],
  },
  {
    id: 'vectors', module: 'm3', file: 'content/mathematics/vectors.md', practice: 'maths',
    title: 'Vectors and the dot product', minutes: 40, tasks: 3, needs: ['numpy-arrays'],
    summary: 'Arrows, lists of numbers, and the one operation nearly every model is made of.',
    formulas: [['Dot product', 'a\\cdot b = \\sum_i a_i b_i'], ['Length', '\\lVert a\\rVert = \\sqrt{a\\cdot a}'], ['Cosine similarity', '\\cos\\varphi = \\dfrac{a\\cdot b}{\\lVert a\\rVert\\lVert b\\rVert}']],
  },
  {
    id: 'matrices', module: 'm3', file: 'content/mathematics/matrices.md', practice: 'maths',
    title: 'Matrices as movements', minutes: 45, tasks: 3, needs: ['vectors'],
    summary: 'Four numbers that move a whole plane, and what it means when they flatten it.',
    formulas: [['Item of a product', '(AB)_{ij}=\\sum_k A_{ik}B_{kj}'], ['Determinant', '\\det = ad-bc']],
  },
  {
    id: 'eigen-and-svd', module: 'm3', file: 'content/mathematics/eigen-and-svd.md',
    title: 'Eigenvectors and the SVD', minutes: 45, tasks: 3, needs: ['matrices'],
    summary: 'The directions a matrix leaves alone, and how to take any matrix apart.',
    formulas: [['Eigenvector', 'Av=\\lambda v'], ['SVD', 'A=U\\Sigma V^\\top']],
  },
  {
    id: 'derivatives', module: 'm3', file: 'content/mathematics/derivatives.md', practice: 'maths',
    title: 'Derivatives and the chain rule', minutes: 45, tasks: 3, needs: ['python-functions'],
    summary: 'Zoom in until a curve is straight. Then multiply slopes along a chain.',
    formulas: [['Derivative', 'f\'(x)=\\lim_{h\\to0}\\dfrac{f(x+h)-f(x)}{h}'], ['Chain rule', '\\dfrac{dy}{dx}=\\dfrac{dy}{du}\\dfrac{du}{dx}'], ['Sigmoid', '\\sigma\'=\\sigma(1-\\sigma)']],
  },
  {
    id: 'gradients', module: 'm3', file: 'content/mathematics/gradients.md',
    title: 'Gradients, Jacobians and Hessians', minutes: 50, tasks: 3, needs: ['derivatives', 'vectors'],
    summary: 'One slope for every setting, collected into the arrow that training follows.',
    formulas: [['Gradient', '\\nabla f=\\left[\\dfrac{\\partial f}{\\partial x_1},\\dots\\right]'], ['Slope in direction u', '\\nabla f\\cdot u'], ['Jacobian', 'J_{ij}=\\dfrac{\\partial f_i}{\\partial x_j}']],
  },
  {
    id: 'gradient-descent', module: 'm3', file: 'content/mathematics/gradient-descent.md',
    title: 'Gradient descent: walking downhill in fog', minutes: 35, tasks: 3, needs: ['derivatives'],
    summary: 'How a model finds better settings using only the slope under its feet.',
    formulas: [['The update rule', '\\theta \\leftarrow \\theta - \\eta\\,\\nabla L(\\theta)'], ['Slope, measured numerically', "f'(x) \\approx \\dfrac{f(x+h)-f(x-h)}{2h}"], ['Safe step for a bowl', '0 < \\eta < \\dfrac{2}{\\text{curvature}}']],
  },
  {
    id: 'optimizers', module: 'm3', file: 'content/mathematics/optimizers.md',
    title: 'Small batches, momentum and Adam', minutes: 45, tasks: 3, needs: ['gradient-descent', 'gradients'],
    summary: 'Why nobody trains large models with plain gradient descent, and what they do instead.',
    formulas: [['Momentum', 'v\\leftarrow\\beta v+g,\\ \\theta\\leftarrow\\theta-\\eta v'], ['Noise of a batch', '\\propto 1/\\sqrt{|B|}']],
  },
  {
    id: 'probability-and-bayes', module: 'm3', file: 'content/mathematics/probability-and-bayes.md',
    title: 'Probability and Bayes’ theorem', minutes: 45, tasks: 3, needs: ['python-control-flow'],
    summary: 'Why a positive test can still mean you are probably well.',
    formulas: [['Conditional', 'P(A\\mid B)=\\dfrac{P(A,B)}{P(B)}'], ['Bayes', 'P(A\\mid B)=\\dfrac{P(B\\mid A)P(A)}{P(B)}']],
  },
  {
    id: 'distributions', module: 'm3', file: 'content/mathematics/distributions.md',
    title: 'Distributions, mean and variance', minutes: 45, tasks: 3, needs: ['probability-and-bayes', 'numpy-arrays'],
    summary: 'Describe anything that varies, and see why averages form a bell.',
    formulas: [['Expectation', '\\mathbb E[X]=\\sum_x xP(x)'], ['Variance', '\\mathbb E[X^2]-\\mu^2'], ['Spread of an average', '\\sigma/\\sqrt n']],
  },
  {
    id: 'estimation', module: 'm3', file: 'content/mathematics/estimation.md',
    title: 'Estimating, and admitting doubt', minutes: 50, tasks: 3, needs: ['distributions'],
    summary: 'Likelihood, confidence intervals and tests: is model B really better?',
    formulas: [['Maximum likelihood', '\\hat\\theta=\\arg\\min_\\theta-\\sum\\ln p(x_i;\\theta)'], ['95% interval', '\\bar x\\pm1.96\\,\\dfrac{s}{\\sqrt n}']],
  },
  {
    id: 'ml-workflow', module: 'm4', file: 'content/classical-ml/ml-workflow.md', practice: 'models',
    title: 'The workflow, and three piles of data', minutes: 35, tasks: 3, needs: ['types-of-ml-problems', 'pandas-tables'],
    summary: 'From a vague question to a score you can believe, by hiding some rows first.',
    formulas: [['Uncertainty of an accuracy', '\\sqrt{p(1-p)/n}']],
  },
  {
    id: 'preparing-features', module: 'm4', file: 'content/classical-ml/preparing-features.md', practice: 'models',
    title: 'Preparing features without cheating', minutes: 45, tasks: 3, needs: ['ml-workflow', 'pandas-cleaning'],
    summary: 'Fill gaps, scale numbers, encode words, and never let the test rows help.',
    formulas: [['Standardise', 'z=\\dfrac{x-\\mu_{\\text{train}}}{\\sigma_{\\text{train}}}']],
  },
  {
    id: 'overfitting', module: 'm4', file: 'content/classical-ml/overfitting.md',
    title: 'Too simple, too eager', minutes: 45, tasks: 3, needs: ['ml-workflow'],
    summary: 'Overfitting, underfitting, and the two kinds of error behind them.',
    formulas: [['Expected error', '\\text{bias}^2+\\text{variance}+\\text{noise}']],
  },
  {
    id: 'cross-validation', module: 'm4', file: 'content/classical-ml/cross-validation.md', practice: 'models',
    title: 'Testing five times instead of once', minutes: 40, tasks: 3, needs: ['ml-workflow', 'overfitting'],
    summary: 'Use every row for testing exactly once, and choose the number that matters.',
    formulas: [['Average over folds', '\\frac1k\\sum_j\\text{score}_j']],
  },
  {
    id: 'linear-regression', module: 'm5', file: 'content/classical-ml/linear-regression.md',
    title: 'Linear regression: the smallest learning machine', minutes: 45, tasks: 3, needs: ['vectors', 'gradient-descent'],
    summary: 'Fit a line three ways: by hand, by gradient descent, and with one exact formula.',
    formulas: [['The model', '\\hat{y} = wx + b'], ['Mean squared error', '\\text{MSE} = \\dfrac{1}{n}\\sum_{i=1}^{n}(\\hat{y}_i - y_i)^2'], ['Gradients', '\\dfrac{\\partial L}{\\partial w} = \\dfrac{2}{n}\\sum(\\hat{y}_i-y_i)x_i'], ['', '\\dfrac{\\partial L}{\\partial b} = \\dfrac{2}{n}\\sum(\\hat{y}_i-y_i)'], ['Exact answer', 'w^* = \\dfrac{\\operatorname{cov}(x,y)}{\\operatorname{var}(x)}']],
  },
  {
    id: 'multiple-regression', module: 'm5', file: 'content/classical-ml/multiple-regression.md',
    title: 'Many inputs, three ways to be wrong', minutes: 45, tasks: 3, needs: ['linear-regression', 'matrices'],
    summary: 'Several features at once, what a weight means, and MSE, MAE and R².',
    formulas: [['Normal equations', 'X^\\top Xw=X^\\top y'], ['R-squared', '1-\\dfrac{\\sum(\\hat y-y)^2}{\\sum(y-\\bar y)^2}']],
  },
  {
    id: 'regularization', module: 'm5', file: 'content/classical-ml/regularization.md',
    title: 'Curves on a budget: ridge and lasso', minutes: 50, tasks: 3, needs: ['multiple-regression', 'overfitting'],
    summary: 'Bend a line into a curve, then charge rent for large weights.',
    formulas: [['Ridge', 'w=(X^\\top X+\\lambda I)^{-1}X^\\top y'], ['Soft threshold', 'S(\\rho,t)=\\operatorname{sign}(\\rho)\\max(|\\rho|-t,0)']],
  },
  {
    id: 'logistic-regression', module: 'm6', file: 'content/classical-ml/logistic-regression.md',
    title: 'Logistic regression', minutes: 45, tasks: 3, needs: ['linear-regression', 'probability-and-bayes'],
    summary: 'Add up evidence, squeeze it into a probability, draw a border.',
    formulas: [['Sigmoid', '\\sigma(z)=\\dfrac{1}{1+e^{-z}}'], ['Gradient', '(\\hat p-y)\\,x']],
  },
  {
    id: 'softmax-regression', module: 'm6', file: 'content/classical-ml/softmax-regression.md',
    title: 'More than two classes: softmax', minutes: 40, tasks: 3, needs: ['logistic-regression'],
    summary: 'One score per class, turned into shares of one whole. It reads handwriting.',
    formulas: [['Softmax', '\\hat p_k=\\dfrac{e^{z_k}}{\\sum_j e^{z_j}}'], ['Cross-entropy', '-\\ln\\hat p_{\\text{true}}']],
  },
  {
    id: 'precision-and-recall', module: 'm6', file: 'content/classical-ml/precision-and-recall.md', practice: 'models',
    title: 'Four ways an answer can end', minutes: 40, tasks: 3, needs: ['logistic-regression'],
    summary: 'Confusion matrix, precision, recall and F1, and why accuracy hides what matters.',
    formulas: [['Precision', '\\dfrac{TP}{TP+FP}'], ['Recall', '\\dfrac{TP}{TP+FN}'], ['F1', '\\dfrac{2PR}{P+R}']],
  },
  {
    id: 'roc-and-thresholds', module: 'm6', file: 'content/classical-ml/roc-and-thresholds.md',
    title: 'Every threshold at once', minutes: 45, tasks: 3, needs: ['precision-and-recall'],
    summary: 'The ROC curve, AUC, and choosing a threshold by what mistakes cost.',
    formulas: [['AUC', 'P(s_+>s_-)'], ['Best threshold', '\\dfrac{c_{FP}}{c_{FP}+c_{FN}}']],
  },
  {
    id: 'k-nearest-neighbours', module: 'm7', file: 'content/classical-ml/k-nearest-neighbours.md',
    title: 'Ask the neighbours', minutes: 40, tasks: 3, needs: ['vectors', 'preparing-features'],
    summary: 'The classifier without training, and why distance fails in many dimensions.',
    formulas: [['Share of neighbours', '\\hat p=\\frac1k\\sum_{i\\in N_k}\\mathbf 1[y_i=c]']],
  },
  {
    id: 'naive-bayes', module: 'm7', file: 'content/classical-ml/naive-bayes.md',
    title: 'Naive Bayes: adding up evidence', minutes: 45, tasks: 3, needs: ['probability-and-bayes'],
    summary: 'Count words, add logarithms, catch spam.',
    formulas: [['Score', '\\ln P(c)+\\sum_j\\ln P(x_j\\mid c)'], ['Smoothed count', '\\dfrac{\\text{count}+1}{\\text{total}+V}']],
  },
  {
    id: 'decision-trees', module: 'm7', file: 'content/classical-ml/decision-trees.md',
    title: 'Decision trees', minutes: 45, tasks: 3, needs: ['ml-workflow', 'overfitting'],
    summary: 'Let a program invent its own flowchart, one good question at a time.',
    formulas: [['Entropy', '-\\sum_c p_c\\log_2p_c'], ['Gini', '1-\\sum_c p_c^2']],
  },
  {
    id: 'random-forests', module: 'm7', file: 'content/classical-ml/random-forests.md',
    title: 'Random forests: a crowd of trees', minutes: 45, tasks: 3, needs: ['decision-trees', 'estimation'],
    summary: 'Why averaging unreliable trees gives a reliable model.',
    formulas: [['Variance of an average', '\\rho\\sigma^2+\\dfrac{1-\\rho}{B}\\sigma^2']],
  },
  {
    id: 'gradient-boosting', module: 'm7', file: 'content/classical-ml/gradient-boosting.md',
    title: 'Gradient boosting and XGBoost', minutes: 50, tasks: 3, needs: ['decision-trees', 'gradient-descent'],
    summary: 'Small trees, one after another, each repairing what is left.',
    formulas: [['One round', 'F_{m+1}=F_m+\\eta\\,h'], ['XGBoost leaf', 'w^*=-\\dfrac{G}{H+\\lambda}']],
  },
  {
    id: 'support-vector-machines', module: 'm7', file: 'content/classical-ml/support-vector-machines.md',
    title: 'Support vector machines and kernels', minutes: 50, tasks: 3, needs: ['vectors', 'logistic-regression'],
    summary: 'The widest street between two classes, and how to bend it.',
    formulas: [['Street width', '\\dfrac{2}{\\lVert w\\rVert}'], ['Hinge loss', '\\max(0,1-yf(x))'], ['RBF kernel', 'e^{-\\gamma\\lVert a-b\\rVert^2}']],
  },
  {
    id: 'k-means', module: 'm8', file: 'content/classical-ml/k-means.md',
    title: 'K-means: groups without labels', minutes: 45, tasks: 3, needs: ['vectors', 'preparing-features'],
    summary: 'Two rules, repeated until nothing moves, and how to choose the number of groups.',
    formulas: [['Inertia', '\\sum_i\\lVert x_i-\\mu_{c(i)}\\rVert^2'], ['Silhouette', '\\dfrac{b-a}{\\max(a,b)}']],
  },
  {
    id: 'density-and-hierarchy', module: 'm8', file: 'content/classical-ml/density-and-hierarchy.md',
    title: 'Crowds, chains and family trees', minutes: 45, tasks: 3, needs: ['k-means'],
    summary: 'DBSCAN finds groups of any shape. Hierarchical clustering keeps every level.',
    formulas: [['Core point', '|N_\\varepsilon(p)|\\ge\\text{min\\_samples}']],
  },
  {
    id: 'gaussian-mixtures', module: 'm8', file: 'content/classical-ml/gaussian-mixtures.md',
    title: 'Soft groups: Gaussian mixtures', minutes: 50, tasks: 3, needs: ['k-means', 'distributions'],
    summary: 'Points that belong partly to several groups, found by the EM algorithm.',
    formulas: [['Responsibility', 'r_{ik}=\\dfrac{\\pi_k\\mathcal N_k(x_i)}{\\sum_j\\pi_j\\mathcal N_j(x_i)}']],
  },
  {
    id: 'pca', module: 'm8', file: 'content/classical-ml/pca.md',
    title: 'PCA: the best shadow', minutes: 50, tasks: 3, needs: ['eigen-and-svd'],
    summary: 'Describe data with fewer numbers and lose as little as possible.',
    formulas: [['Direction', 'Cu=\\lambda u'], ['Rebuild', '\\hat x=\\mu+UU^\\top(x-\\mu)']],
  },
  {
    id: 'tsne-and-umap', module: 'm8', file: 'content/classical-ml/tsne-and-umap.md',
    title: 'Maps of many dimensions: t-SNE and UMAP', minutes: 45, tasks: 3, needs: ['pca'],
    summary: 'How these maps are made, and what they do not say.',
    formulas: [['Map similarity', 'q_{ij}\\propto\\dfrac{1}{1+\\lVert y_i-y_j\\rVert^2}']],
  },
  {
    id: 'anomaly-detection', module: 'm8', file: 'content/classical-ml/anomaly-detection.md',
    title: 'Finding what does not fit', minutes: 45, tasks: 3, needs: ['distributions'],
    summary: 'Learn what is normal, then report what is far from it.',
    formulas: [['Sturdy z-score', '\\dfrac{x-\\text{median}}{1.4826\\,\\text{MAD}}'], ['Isolation score', 's=2^{-h(x)/c(n)}']],
  },
  {
    id: 'crafting-features', module: 'm9', file: 'content/advanced-ml/crafting-features.md',
    title: 'Better columns beat better models', minutes: 45, tasks: 3, needs: ['logistic-regression', 'preparing-features'],
    summary: 'Build the column that a model cannot compute for itself, and a model of straight lines can suddenly draw a circle.',
    formulas: [['Squares and products as columns', 'z=w_0+w_1x_1+w_2x_2+w_3x_1^2+w_{12}x_1x_2'], ['How many columns that makes', 'd+\\frac{d(d+1)}{2}']],
  },
  {
    id: 'encoding-categories', module: 'm9', file: 'content/advanced-ml/encoding-categories.md',
    title: 'Turning categories into numbers', minutes: 40, tasks: 3, needs: ['preparing-features', 'cross-validation'],
    summary: 'Cities, contracts and job titles are words. Four ways to turn them into numbers, and the one that quietly leaks the answer.',
    formulas: [['Target encoding with smoothing', 'e_c=\\frac{n_c\\,\\bar y_c+m\\,\\bar y}{n_c+m}']],
  },
  {
    id: 'feature-selection', module: 'm9', file: 'content/advanced-ml/feature-selection.md',
    title: 'Which columns earn their place?', minutes: 40, tasks: 3, needs: ['crafting-features', 'regularization'],
    summary: 'A model believes everything you feed it, even columns of pure chance. Three ways to decide what stays.',
    formulas: [['Correlation, the simplest filter', 'r=\\frac{\\sum(x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum(x_i-\\bar x)^2\\sum(y_i-\\bar y)^2}}'], ['Lasso chooses while it fits', '\\min_w\\ \\frac{1}{2n}\\lVert y-Xw\\rVert^2+\\alpha\\sum_j|w_j|']],
  },
  {
    id: 'feature-importance', module: 'm9', file: 'content/advanced-ml/feature-importance.md',
    title: 'What does the model rely on?', minutes: 40, tasks: 3, needs: ['random-forests', 'feature-selection'],
    summary: 'Spoil one column at a time and measure how much worse the model gets. It works for every model, and it has one famous trap.',
    formulas: [['Permutation importance', 'I_j=\\frac1R\\sum_{r=1}^{R}\\text{error}(X^{(j,r)})-\\text{error}(X)']],
  },
  {
    id: 'shap', module: 'm9', file: 'content/advanced-ml/shap.md',
    title: 'Why this answer? Sharing out a prediction', minutes: 45, tasks: 3, needs: ['feature-importance', 'gradient-boosting'],
    summary: 'Four columns made one prediction together. Shapley values say, fairly, how much each of them contributed.',
    formulas: [['Shapley value of a column', '\\phi_j=\\frac{1}{d!}\\sum_{\\pi}\\big[v(S_\\pi\\cup\\{j\\})-v(S_\\pi)\\big]'], ['The shares add up', 'f(x)=\\phi_0+\\sum_{j=1}^{d}\\phi_j']],
  },
  {
    id: 'tuning', module: 'm10', file: 'content/advanced-ml/tuning.md',
    title: 'Choosing settings without fooling yourself', minutes: 45, tasks: 3, needs: ['cross-validation', 'random-forests'],
    summary: 'Grid search, random search, and why the best score out of a hundred tries is always too good to be true.',
    formulas: [['The winner is flattered', '\\mathbb E\\big[\\max_k \\hat s_k\\big]\\ \\ge\\ \\max_k\\ \\mathbb E[\\hat s_k]'], ['Tries needed to hit the best 5%', '1-0.95^{n}\\ge 0.95\\ \\Rightarrow\\ n\\ge 59']],
  },
  {
    id: 'bayesian-optimization', module: 'm10', file: 'content/advanced-ml/bayesian-optimization.md',
    title: 'Let every try teach the next one', minutes: 45, tasks: 3, needs: ['tuning', 'distributions'],
    summary: 'When one experiment takes an hour, choose the next one with care: a guess of the landscape, and a measure of doubt.',
    formulas: [['Expected improvement', '\\text{EI}(x)=(\\mu-s^*)\\,\\Phi(u)+\\sigma\\,\\varphi(u),\\quad u=\\frac{\\mu-s^*}{\\sigma}']],
  },
  {
    id: 'calibration', module: 'm10', file: 'content/advanced-ml/calibration.md',
    title: 'When a model says 70%', minutes: 40, tasks: 3, needs: ['logistic-regression', 'roc-and-thresholds'],
    summary: 'A forecast of 70% should come true seven times out of ten. How to check that promise, and how to repair it.',
    formulas: [['Expected calibration error', '\\text{ECE}=\\sum_{b}\\frac{n_b}{n}\\,\\big|\\bar p_b-\\bar y_b\\big|'], ['Brier score', '\\text{BS}=\\frac1n\\sum_{i=1}^{n}(p_i-y_i)^2']],
  },
  {
    id: 'imbalanced-data', module: 'm10', file: 'content/advanced-ml/imbalanced-data.md',
    title: 'Finding one case in a hundred', minutes: 45, tasks: 3, needs: ['precision-and-recall', 'roc-and-thresholds'],
    summary: 'A model that never raises an alarm can be 99% accurate and completely useless. What to measure and what to change.',
    formulas: [['Weight of a rare class', 'w_c=\\frac{n}{K\\,n_c}'], ['Threshold from costs', 't^*=\\frac{C_{\\text{alarm}}}{C_{\\text{alarm}}+C_{\\text{miss}}}']],
  },
  {
    id: 'error-analysis', module: 'm10', file: 'content/advanced-ml/error-analysis.md',
    title: 'Learn from the mistakes', minutes: 45, tasks: 3, needs: ['precision-and-recall', 'feature-importance'],
    summary: 'The average score hides where a model fails. Cut the errors into groups, read real examples, and decide what to fix first.',
    formulas: [['What a repair can win at most', '\\Delta\\le\\frac{\\text{errors in the group}}{\\text{all cases}}'], ['Partial dependence', '\\hat f_j(v)=\\frac1n\\sum_{i=1}^{n}\\hat f(x_{i1},\\dots,v,\\dots,x_{id})']],
  },
  {
    id: 'time-series-parts', module: 'm11', file: 'content/advanced-ml/time-series-parts.md',
    title: 'What a time series is made of', minutes: 45, tasks: 3, needs: ['linear-regression', 'pandas-grouping'],
    summary: 'Trend, season and what is left over. And a simple question that decides which methods work: does the series stand still?',
    formulas: [['A series in three parts', 'y_t=T_t+S_t+R_t'], ['Autocorrelation', 'r_k=\\frac{\\sum_{t>k}(y_t-\\bar y)(y_{t-k}-\\bar y)}{\\sum_t(y_t-\\bar y)^2}']],
  },
  {
    id: 'arima', module: 'm11', file: 'content/advanced-ml/arima.md',
    title: 'ARIMA: forecasting from echoes', minutes: 50, tasks: 3, needs: ['time-series-parts', 'multiple-regression'],
    summary: 'Tomorrow is an echo of today plus a surprise. Three small ideas in three letters, and a forecast that knows its own doubt.',
    formulas: [['Autoregression', 'y_t=c+\\phi_1y_{t-1}+\\dots+\\phi_py_{t-p}+\\varepsilon_t'], ['Moving average of surprises', 'y_t=c+\\varepsilon_t+\\theta_1\\varepsilon_{t-1}'], ['Difference', '\\Delta y_t=y_t-y_{t-1}']],
  },
  {
    id: 'backtesting', module: 'm11', file: 'content/advanced-ml/backtesting.md',
    title: 'Would this forecast have worked?', minutes: 40, tasks: 3, needs: ['time-series-parts', 'cross-validation'],
    summary: 'Shuffle a time series and your model reads tomorrow’s newspaper. How to test a forecast as if you were living in the past.',
    formulas: [['Scaled error', '\\text{MASE}=\\frac{\\text{MAE of the model}}{\\text{MAE of the seasonal naive forecast}}']],
  },
  {
    id: 'forecasting-with-features', module: 'm11', file: 'content/advanced-ml/forecasting-with-features.md',
    title: 'A series is also a table', minutes: 50, tasks: 3, needs: ['backtesting', 'gradient-boosting'],
    summary: 'Turn the past into columns and any regression model becomes a forecaster. And where modern methods stand today.',
    formulas: [['Lag columns', '\\hat y_{t+1}=f(y_t,\\,y_{t-6},\\,\\text{weekday},\\,\\dots)']],
  },
  {
    id: 'collaborative-filtering', module: 'm12', file: 'content/advanced-ml/collaborative-filtering.md',
    title: 'People like you', minutes: 45, tasks: 3, needs: ['vectors', 'k-nearest-neighbours'],
    summary: 'Recommend what similar people liked, or things that resemble what you liked. Two old ideas that still carry real shops.',
    formulas: [['Similarity after removing averages', 's_{uv}=\\frac{\\sum_i(r_{ui}-\\bar r_u)(r_{vi}-\\bar r_v)}{\\sqrt{\\sum_i(r_{ui}-\\bar r_u)^2\\sum_i(r_{vi}-\\bar r_v)^2}}'], ['Prediction from neighbours', '\\hat r_{ui}=\\bar r_u+\\frac{\\sum_v s_{uv}(r_{vi}-\\bar r_v)}{\\sum_v|s_{uv}|}']],
  },
  {
    id: 'matrix-factorization', module: 'm12', file: 'content/advanced-ml/matrix-factorization.md',
    title: 'Hidden tastes', minutes: 50, tasks: 3, needs: ['collaborative-filtering', 'optimizers'],
    summary: 'Give every person and every film a few numbers, learn them from the stars, and the blanks of a giant table fill themselves in.',
    formulas: [['A star rating in four parts', '\\hat r_{ui}=\\mu+b_u+b_i+p_u^\\top q_i'], ['One learning step', 'p_u\\leftarrow p_u+\\eta\\,(e_{ui}\\,q_i-\\lambda p_u)']],
  },
  {
    id: 'ranking', module: 'm12', file: 'content/advanced-ml/ranking.md',
    title: 'The top of the list', minutes: 45, tasks: 3, needs: ['matrix-factorization', 'precision-and-recall'],
    summary: 'Nobody scrolls to place 40. How to judge a ranked list, and what to do when a person or a film is brand new.',
    formulas: [['Discounted gain', '\\text{DCG@}k=\\sum_{i=1}^{k}\\frac{2^{g_i}-1}{\\log_2(i+1)}'], ['Normalised', '\\text{NDCG@}k=\\frac{\\text{DCG@}k}{\\text{best possible DCG@}k}']],
  },
  {
    id: 'one-neuron', module: 'm13', file: 'content/deep-learning/one-neuron.md',
    title: 'One neuron', minutes: 45, tasks: 3, needs: ['logistic-regression'],
    summary: 'Multiply, add, decide: the smallest part of every network, what it can learn, and the simple puzzle that it can never solve.',
    formulas: [['A neuron', 'a=\\phi(w_1x_1+w_2x_2+\\ldots+b)'], ['Perceptron rule', 'w\\leftarrow w+\\eta\\,(y-\\hat y)\\,x']],
  },
  {
    id: 'layers-and-activations', module: 'm13', file: 'content/deep-learning/layers-and-activations.md',
    title: 'Layers of neurons', minutes: 50, tasks: 3, needs: ['one-neuron'],
    summary: 'Put neurons side by side and one behind the other, bend what they say, and they can draw almost any shape.',
    formulas: [['A layer', 'h=\\phi(W x+b)'], ['ReLU', '\\text{ReLU}(z)=\\max(0,z)']],
  },
  {
    id: 'backpropagation', module: 'm13', file: 'content/deep-learning/backpropagation.md',
    title: 'Backpropagation: passing back the blame', minutes: 60, tasks: 3, needs: ['layers-and-activations', 'gradient-descent'],
    summary: 'How a network finds out which of its thousands of weights caused a mistake: the chain rule, from the end to the beginning.',
    formulas: [['Chain rule', '\\frac{\\partial L}{\\partial w}=\\frac{\\partial L}{\\partial h}\\cdot\\frac{\\partial h}{\\partial w}'], ['Blame of a layer', '\\delta_l=(W_{l+1}^\\top\\delta_{l+1})\\odot\\phi\'(z_l)']],
  },
  {
    id: 'training-deep-networks', module: 'm13', file: 'content/deep-learning/training-deep-networks.md',
    title: 'Making deep networks train', minutes: 55, tasks: 3, needs: ['backpropagation', 'optimizers'],
    summary: 'Why signals die on their way through many layers, and the four helpers that keep them alive: a good start, normalization, skip connections and dropout.',
    formulas: [['He start', '\\text{spread of }w=\\sqrt{2/n_{\\text{in}}}'], ['Skip connection', 'x\\leftarrow x+f(x)']],
  },
  {
    id: 'pytorch-tensors', module: 'm14', file: 'content/deep-learning/pytorch-tensors.md', practice: 'pytorch',
    title: 'PyTorch: tensors that remember', minutes: 45, tasks: 3, needs: ['numpy-arrays', 'backpropagation'],
    summary: 'NumPy arrays with two superpowers: they calculate their own slopes, and they can move to a graphics card.',
    formulas: [['Matching shapes', '(n,\\,k)\\cdot(k,\\,m)\\to(n,\\,m)']],
  },
  {
    id: 'pytorch-training', module: 'm14', file: 'content/deep-learning/pytorch-training.md', practice: 'pytorch',
    title: 'The training loop', minutes: 50, tasks: 3, needs: ['pytorch-tensors'],
    summary: 'Five lines that train every network in the world, and what goes wrong when one of them is missing.',
    formulas: [['Cross-entropy', 'L=-\\log\\frac{e^{z_y}}{\\sum_k e^{z_k}}']],
  },
  {
    id: 'pytorch-in-practice', module: 'm14', file: 'content/deep-learning/pytorch-in-practice.md',
    title: 'Saving, stopping and using a GPU', minutes: 45, tasks: 3, needs: ['pytorch-training'],
    summary: 'When to stop, how to keep the best version, how to go on after a crash, and what a graphics card changes.',
    formulas: [['Memory for training', '\\text{bytes}\\approx 4\\cdot(\\text{weights}+\\text{gradients}+2\\cdot\\text{weights for Adam})']],
  },
  {
    id: 'convolution', module: 'm15', file: 'content/deep-learning/convolution.md',
    title: 'Convolution: a small window over a picture', minutes: 50, tasks: 3, needs: ['layers-and-activations', 'numpy-arrays'],
    summary: 'A picture is a table of numbers. One small filter, slid over it, finds the same edge everywhere.',
    formulas: [['Size of the result', '\\left\\lfloor\\frac{n+2p-k}{s}\\right\\rfloor+1']],
  },
  {
    id: 'convolutional-networks', module: 'm15', file: 'content/deep-learning/convolutional-networks.md',
    title: 'Networks that see', minutes: 55, tasks: 3, needs: ['convolution', 'pytorch-training'],
    summary: 'From edges to strokes to digits: filters in layers, pooling, and the famous networks from 1998 until today.',
    formulas: [['Weights of a layer', '(k\\cdot k\\cdot c_{\\text{in}}+1)\\cdot c_{\\text{out}}']],
  },
  {
    id: 'transfer-learning', module: 'm15', file: 'content/deep-learning/transfer-learning.md',
    title: 'Transfer learning: borrowed eyes', minutes: 50, tasks: 3, needs: ['convolutional-networks'],
    summary: 'A few dozen photos are enough, if you borrow a network that has already learned to see.',
    formulas: [['New last layer', '\\hat p=\\sigma\\big(w^\\top\\varphi(x)+b\\big)']],
  },
  {
    id: 'detection-and-segmentation', module: 'm15', file: 'content/deep-learning/detection-and-segmentation.md',
    title: 'Where is it? Detection and segmentation', minutes: 50, tasks: 3, needs: ['convolutional-networks', 'precision-and-recall'],
    summary: 'Not only what is in the picture, but where: boxes, masks, and how to judge them honestly.',
    formulas: [['Overlap', '\\text{IoU}=\\frac{|A\\cap B|}{|A\\cup B|}']],
  },
  {
    id: 'word-embeddings', module: 'm16', file: 'content/deep-learning/word-embeddings.md',
    title: 'Words as arrows', minutes: 50, tasks: 3, needs: ['vectors', 'layers-and-activations'],
    summary: 'You shall know a word by the company it keeps. How counting neighbours turns words into numbers with meaning.',
    formulas: [['Surprising neighbours', '\\text{PMI}(a,b)=\\log\\frac{P(b\\mid a)}{P(b)}'], ['Cosine', '\\cos(a,b)=\\frac{a\\cdot b}{\\lVert a\\rVert\\,\\lVert b\\rVert}']],
  },
  {
    id: 'recurrent-networks', module: 'm16', file: 'content/deep-learning/recurrent-networks.md',
    title: 'Networks with a memory', minutes: 50, tasks: 3, needs: ['backpropagation', 'pytorch-training'],
    summary: 'Read one piece at a time and keep notes. Why this works for any length, and why the beginning is soon forgotten.',
    formulas: [['One step', 'h_t=\\tanh(w\\,x_t+u\\,h_{t-1}+b)'], ['Blame, one step back', '\\frac{\\partial h_t}{\\partial h_{t-1}}=u\\,(1-h_t^2)']],
  },
  {
    id: 'lstm-and-gru', module: 'm16', file: 'content/deep-learning/lstm-and-gru.md',
    title: 'Gates: LSTM and GRU', minutes: 50, tasks: 3, needs: ['recurrent-networks'],
    summary: 'Keep, write, read: three gates turn a forgetful network into one that remembers.',
    formulas: [['The store', 'c\\leftarrow f\\odot c+i\\odot g'], ['The notes', 'h=o\\odot\\tanh(c)']],
  },
  {
    id: 'seq2seq-and-attention', module: 'm16', file: 'content/deep-learning/seq2seq-and-attention.md',
    title: 'From one sequence to another, with attention', minutes: 50, tasks: 3, needs: ['recurrent-networks', 'word-embeddings'],
    summary: 'A translator does not learn the sentence by heart. Attention is the finger that moves over the original.',
    formulas: [['Shares of attention', '\\alpha_i=\\frac{\\exp(q\\cdot h_i)}{\\sum_j\\exp(q\\cdot h_j)}'], ['Mixture', 'c=\\sum_i\\alpha_i h_i']],
  },
  {
    id: 'self-attention', module: 'm17', file: 'content/deep-learning/self-attention.md',
    title: 'Self-attention: words that look around', minutes: 55, tasks: 3, needs: ['seq2seq-and-attention'],
    summary: 'Query, key, value: how every word of a sentence takes from the others what it needs to become clear.',
    formulas: [['Attention', '\\text{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V']],
  },
  {
    id: 'multi-head-and-positions', module: 'm17', file: 'content/deep-learning/multi-head-and-positions.md',
    title: 'Many heads, and where they look', minutes: 50, tasks: 3, needs: ['self-attention'],
    summary: 'Several glances at once, and three ways to tell a network which word comes first.',
    formulas: [['Heads', '[\\,\\text{head}_1,\\ldots,\\text{head}_H\\,]\\,W_O'], ['Speed of a wave', '\\omega_k=\\frac{1}{10000^{2k/d}}']],
  },
  {
    id: 'transformer-block', module: 'm17', file: 'content/deep-learning/transformer-block.md',
    title: 'The transformer block', minutes: 60, tasks: 3, needs: ['multi-head-and-positions', 'training-deep-networks'],
    summary: 'Look around, then think: the one building block behind almost every modern language model, and how to count its weights.',
    formulas: [['A block', 'x\\leftarrow x+\\text{Attention}(\\text{Norm}(x)),\\quad x\\leftarrow x+\\text{Think}(\\text{Norm}(x))'], ['Weights of a block', '\\approx 12\\,d^2']],
  },
  {
    id: 'bert-and-gpt', module: 'm17', file: 'content/deep-learning/bert-and-gpt.md',
    title: 'Readers and writers: BERT and GPT', minutes: 55, tasks: 3, needs: ['transformer-block'],
    summary: 'Cover a word and guess it. Whether the model may see what follows decides if it becomes a reader or a writer.',
    formulas: [['Temperature', 'P(k)=\\frac{\\exp(s_k/T)}{\\sum_j\\exp(s_j/T)}'], ['Perplexity', '\\exp(\\text{loss})']],
  },
  {
    id: 'tokenization', module: 'm18', file: 'content/language-models/tokenization.md',
    title: 'Tokens: how a model reads', minutes: 50, tasks: 3, needs: ['bert-and-gpt'],
    summary: 'A model sees neither letters nor words. Join the most frequent pairs again and again, and you get its alphabet.',
    formulas: [['The next pair to join', '\\arg\\max_{(a,b)}\\ \\text{count}(ab)']],
  },
  {
    id: 'next-token-prediction', module: 'm18', file: 'content/language-models/next-token-prediction.md',
    title: 'One task: guess the next token', minutes: 55, tasks: 3, needs: ['tokenization'],
    summary: 'Counting, a small network and GPT-2 play the same game. Why so much can be learned from guessing the next piece of a text.',
    formulas: [['Loss', '-\\frac{1}{n}\\sum_t\\log P(\\text{token}_t\\mid\\text{before})'], ['Perplexity', '\\exp(\\text{loss})']],
  },
  {
    id: 'sampling', module: 'm18', file: 'content/language-models/sampling.md',
    title: 'Choosing a word: temperature, top-k, top-p', minutes: 45, tasks: 3, needs: ['next-token-prediction'],
    summary: 'The model gives chances, and somebody has to draw. How careful or how daring a text becomes is decided here.',
    formulas: [['Temperature', 'P(k)=\\frac{\\exp(s_k/T)}{\\sum_j\\exp(s_j/T)}']],
  },
  {
    id: 'context-windows', module: 'm18', file: 'content/language-models/context-windows.md',
    title: 'The context window: what a model has in view', minutes: 55, tasks: 3, needs: ['next-token-prediction'],
    summary: 'Everything outside the window does not exist. Notes make reading fast, examples in the prompt teach, and long texts have their price.',
    formulas: [['Memory of the notes', 'n\\cdot 2\\cdot L\\cdot H\\cdot d\\cdot b']],
  },
  {
    id: 'instruction-tuning', module: 'm18', file: 'content/language-models/instruction-tuning.md',
    title: 'From a text predictor to an assistant', minutes: 60, tasks: 3, needs: ['next-token-prediction'],
    summary: 'Examples of good answers, then comparisons of two answers. How a model learns to help, and what can go wrong.',
    formulas: [['Reward from comparisons', 'P(a\\text{ is preferred to }b)=\\frac{1}{1+e^{-(r(a)-r(b))}}']],
  },
  {
    id: 'prompting', module: 'm19', file: 'content/llm-applications/prompting.md',
    title: 'Prompts and answers in a fixed form', minutes: 55, tasks: 3, needs: ['instruction-tuning'],
    summary: 'Say what you want, show how it looks, and force the form. Then a program can work with the answer.',
    formulas: [['Only allowed tokens', 'P_{\\text{filter}}(w)=\\frac{P(w)}{\\sum_{v\\in A}P(v)}']],
  },
  {
    id: 'semantic-search', module: 'm19', file: 'content/llm-applications/semantic-search.md',
    title: 'Search by words and by meaning', minutes: 60, tasks: 3, needs: ['word-embeddings'],
    summary: 'The old formula BM25 finds names, arrows find meaning, and both together find most. And how to search a million arrows quickly.',
    formulas: [['BM25', '\\sum_{w\\in q}\\ln\\!\\left(1+\\frac{N-n_w+0.5}{n_w+0.5}\\right)\\frac{f_w(k+1)}{f_w+k\\left(1-b+b\\frac{|d|}{\\text{average}}\\right)}'], ['Joining two rankings', '\\frac{1}{60+\\text{place}_1}+\\frac{1}{60+\\text{place}_2}']],
  },
  {
    id: 'retrieval-augmented-generation', module: 'm19', file: 'content/llm-applications/retrieval-augmented-generation.md',
    title: 'Answers from your own documents', minutes: 60, tasks: 3, needs: ['semantic-search', 'prompting'],
    summary: 'Cut, search, look again, answer. How a model speaks about texts that it has never learned, and where the chain breaks.',
    formulas: [['Two questions, one chain', 'P(\\text{right})\\approx P(\\text{found})\\cdot P(\\text{right}\\mid\\text{found})']],
  },
  {
    id: 'function-calling', module: 'm19', file: 'content/llm-applications/function-calling.md',
    title: 'Tools: a model that asks a program', minutes: 55, tasks: 3, needs: ['prompting'],
    summary: 'The model writes a request, your program checks and runs it. A small model learns to use a calculator.',
    formulas: [['A few attempts', '1-(1-p)^k']],
  },
  {
    id: 'evaluating-answers', module: 'm19', file: 'content/llm-applications/evaluating-answers.md',
    title: 'Grading a machine that writes', minutes: 60, tasks: 3, needs: ['retrieval-augmented-generation'],
    summary: 'Who grades the graders? A golden set, four kinds of judges, and a check whether an answer is supported by its source.',
    formulas: [['Cohen’s kappa', '\\kappa=\\frac{p_o-p_e}{1-p_e}']],
  },
  {
    id: 'llm-security', module: 'm19', file: 'content/llm-applications/llm-security.md',
    title: 'Keeping an assistant safe', minutes: 55, tasks: 3, needs: ['function-calling'],
    summary: 'Hidden orders in a mail, three doors that must not all be open, and a guard that does not ask the model.',
    formulas: [['One attack is enough', '1-d^{\\,n}']],
  },
  {
    id: 'lora', module: 'm20', file: 'content/generative-ai/lora.md',
    title: 'LoRA: teaching a large model cheaply', minutes: 60, tasks: 3, needs: ['instruction-tuning'],
    summary: 'The large model stays frozen. Narrow detours learn the new voice and fit into a small file.',
    formulas: [['With a detour', 'h=Wx+\\frac{\\alpha}{r}B(Ax)']],
  },
  {
    id: 'quantization-and-distillation', module: 'm20', file: 'content/generative-ai/quantization-and-distillation.md',
    title: 'Smaller models: rounding and teaching', minutes: 60, tasks: 3, needs: ['lora'],
    summary: 'Four bits instead of sixteen, and a small network that recognizes a digit it has never seen.',
    formulas: [['Rounding', '\\hat w=s\\cdot\\text{round}(w/s)']],
  },
  {
    id: 'serving', module: 'm20', file: 'content/generative-ai/serving.md',
    title: 'Fast answers for many people', minutes: 55, tasks: 3, needs: ['context-windows'],
    summary: 'Fetching is slow, calculating is fast. Shared trips, notes and good guesses make a model quick.',
    formulas: [['Speed limit', '\\frac{n\\cdot v}{M+n\\cdot C}']],
  },
  {
    id: 'agents', module: 'm20', file: 'content/generative-ai/agents.md',
    title: 'Agents: a model in a loop', minutes: 60, tasks: 3, needs: ['function-calling'],
    summary: 'Look, decide, act, look again. Why mistakes multiply, and why short notes help more than a cleverer model.',
    formulas: [['A long task', 'P(\\text{success})=q^{\\,n}']],
  },
  {
    id: 'multimodal-models', module: 'm20', file: 'content/generative-ai/multimodal-models.md',
    title: 'Pictures and words in one space', minutes: 55, tasks: 3, needs: ['word-embeddings', 'convolutional-networks'],
    summary: 'An eye and an ear learn together which caption belongs to which picture. Then a sentence can search your photographs.',
    formulas: [['Row loss', '-\\frac{1}{n}\\sum_i\\log\\frac{e^{\\tau s_{ii}}}{\\sum_j e^{\\tau s_{ij}}}']],
  },
  {
    id: 'diffusion-models', module: 'm20', file: 'content/generative-ai/diffusion-models.md',
    title: 'Pictures out of noise', minutes: 60, tasks: 3, needs: ['training-deep-networks'],
    summary: 'A network that can clean dirty pictures can also paint new ones. Build a painter of digits in one minute.',
    formulas: [['The mixture', 'x_t=(1-t)\\,x+t\\,\\varepsilon'], ['Guidance', 'v=v_0+g\\,(v_1-v_0)']],
  },
  {
    id: 'evaluating-generated-content', module: 'm20', file: 'content/generative-ai/evaluating-generated-content.md',
    title: 'Which picture is better?', minutes: 50, tasks: 3, needs: ['diffusion-models'],
    summary: 'Duels without names, a ranking with honest error bars, and a distance between whole crowds of pictures.',
    formulas: [['Who wins', 'P(a\\text{ beats }b)=\\frac{s_a}{s_a+s_b}']],
  },
];

export const moduleById = (id) => MODULES.find((x) => x.id === id);
export const lessonById = (id) => LESSONS.find((x) => x.id === id);
export const lessonsOf = (moduleId) => LESSONS.filter((l) => l.module === moduleId);
/** Phases whose modules are finished, so nothing in them is still to come. */
export const DONE_PHASES = [1, 2, 3, 4, 5, 6];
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
