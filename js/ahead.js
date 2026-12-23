// The address already says which page comes first, so its files are ordered at once and not only after the shell has started.
(function () {
  var page = location.hash.split('/')[1] || 'home';
  var ahead = {
    home: ['views/home', 'visualizations/index', 'visualizations/boundary', 'terms', 'data/glossary', 'algorithms/datasets', 'algorithms/random', 'algorithms/digits', 'algorithms/logistic-regression'],
    learn: ['views/lesson', 'markdown', 'render', 'math', 'terms', 'data/glossary', 'highlight', 'quiz', 'visualizations/index', 'views/practice', 'practice', 'practice-check', 'views/not-found']
  };
  (ahead[page] || []).forEach(function (name) {
    document.head.appendChild(Object.assign(document.createElement('link'), { rel: 'modulepreload', href: 'js/' + name + '.js' }));
  });
})();
