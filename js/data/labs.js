export const LABS = [
  { id: 'regression', title: 'Linear regression laboratory', live: true, text: 'Drag the points. Watch the line, the loss surface and the gradient respond together, then train it, or break it.', topics: 'line fitting, residuals, loss surface, learning rate, divergence, outliers, feature scaling' },
  { id: 'boundary', title: 'Decision boundary field', live: true, text: 'Separate two classes by hand, then let logistic regression try from where you left off.', topics: 'classification, accuracy, confidence, log loss, logistic regression, misclassified' },
  { id: 'digits', title: 'Handwriting reader', live: true, text: 'Draw a digit, see which ink decided the answer, then correct the model and watch it learn.', topics: 'digits, softmax, logistic regression, pixels, image classification, confidence, explanation' },
  { id: 'descent', title: 'Gradient descent on a curve', live: true, text: 'Drop a ball on a curve, choose a step size, and see it settle, crawl, bounce or escape.', topics: 'slope, derivative, learning rate, local minimum, optimization' },
  { id: 'threshold', title: 'Rule against data', live: true, text: 'Choose a cut-off for ripe mangoes yourself, then see the search a machine would do.', topics: 'learning from examples, threshold, training error, test data, generalization' },
  { id: 'kmeans', title: 'K-means clustering', phase: 3, text: 'Move centroids, run iterations, change K.' },
  { id: 'tree', title: 'Decision tree visualizer', phase: 3, text: 'Choose splits, measure information gain, and grow a tree until it overfits.' },
  { id: 'classifiers', title: 'Compare classifiers', phase: 3, text: 'Paint your own points and compare algorithms on them.' },
  { id: 'pca', title: 'PCA laboratory', phase: 3, text: 'Flatten many dimensions into two and see what was lost.' },
  { id: 'network', title: 'Neural network laboratory', phase: 5, text: 'Add layers and neurons, train, and look inside.' },
  { id: 'convolution', title: 'Convolution laboratory', phase: 5, text: 'Slide filters over an image, one pixel at a time.' },
  { id: 'attention', title: 'Attention laboratory', phase: 5, text: 'Change queries, keys and values and watch attention move.' },
];
export const labById = (id) => LABS.find((l) => l.id === id);
