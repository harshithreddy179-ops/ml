// Runs before first paint so the page never flashes the wrong theme.
(function () {
  try {
    var saved = JSON.parse(localStorage.getItem('mindcraft:v1') || '{}').theme;
    if (saved === 'light' || saved === 'dark') document.documentElement.dataset.theme = saved;
  } catch (e) { /* storage unavailable: follow the system theme */ }
})();
