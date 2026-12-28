// Keeps a short parenthesis at the end of a label or a heading on one line, as in
// "Validation R² (mean of 5 folds)". The line can break before the parenthesis, not in it.
// A short heading of a table column, such as "Lowest fold", also stays on one line.
(function () {
    'use strict';

    const NAMES = 'label, th, dt, summary, legend, h2, h3, h4, h5, .narrative-label';
    const LONGEST = 32;
    const LONGEST_HEADING = 20;

    function kept(text) {
        const span = document.createElement('span');
        span.className = 'keep-together';
        span.textContent = text;
        return span;
    }

    function keep(text) {
        const element = text.parentElement;
        if (!element || !element.matches(NAMES)) return;
        const parts = text.data.match(/^([\s\S]*?)(\([^()]+\))([\s:*]*)$/);
        const words = parts ? parts[1] : text.data;
        const nodes = [];
        if (element.matches('th') && words.trim().includes(' ') && words.trim().length <= LONGEST_HEADING) {
            nodes.push(kept(words.trim()));
            if (parts) nodes.push(document.createTextNode(' '));
        } else if (parts && parts[2].length <= LONGEST) {
            nodes.push(document.createTextNode(words));
        }
        if (nodes.length === 0) return;
        if (parts) nodes.push(parts[2].length <= LONGEST ? kept(parts[2]) : document.createTextNode(parts[2]), document.createTextNode(parts[3]));
        text.replaceWith(...nodes);
    }

    function keepIn(root) {
        if (root.nodeType === Node.TEXT_NODE) { keep(root); return; }
        if (root.nodeType !== Node.ELEMENT_NODE) return;
        const found = [...root.querySelectorAll(NAMES)];
        if (root.matches(NAMES)) found.push(root);
        found.forEach((element) => [...element.childNodes]
            .filter((node) => node.nodeType === Node.TEXT_NODE && node.data.trim())
            .forEach(keep));
    }

    function start() {
        keepIn(document.body);
        new MutationObserver((changes) => changes.forEach((change) => change.addedNodes.forEach(keepIn)))
            .observe(document.body, { childList: true, subtree: true });
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
