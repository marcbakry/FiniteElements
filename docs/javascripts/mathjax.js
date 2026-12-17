// Equations: pymdownx.arithmatex marks them with the class "arithmatex", and MathJax reads these elements only.
window.MathJax = {
  startup: {
    typeset: false  // the function below sets the equations, once per page
  },
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  chtml: {
    scale: 0.92  // the letters of the equations have the size of those of the text
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

// Called at the first page and after each instant navigation, which replaces the content without a reload.
document$.subscribe(() => {
  MathJax.startup.promise.then(() => {
    MathJax.startup.output.clearCache();
    MathJax.typesetClear();
    MathJax.texReset();
    return MathJax.typesetPromise();
  });
});
