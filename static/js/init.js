/**
 * DiGiTerra init: theme and fallback helpers. Load early (e.g. in head) for theme; sets goToModelPreprocessing for body.
 */
(function() {
    'use strict';
    // Theme: light by default; dark only when the toggle stored "dark".
    // The class goes on html at once (before first paint) and on body when it exists.
    var KEY = 'digiterra-theme';
    function stored() {
        try { return window.localStorage.getItem(KEY); } catch (e) { return null; }
    }
    function apply(dark) {
        document.documentElement.classList.toggle('dark-mode', dark);
        if (document.body) document.body.classList.toggle('dark-mode', dark);
        var btn = document.getElementById('themeToggle');
        if (btn) {
            btn.setAttribute('aria-pressed', dark ? 'true' : 'false');
            // A sun in the dark theme and a moon in the light one: each shows the
            // theme a click switches to. The label carries the words.
            btn.textContent = dark ? '\u2600\uFE0E' : '\u263E\uFE0E';
            btn.title = dark ? 'Switch to the light theme' : 'Switch to the dark theme';
            btn.setAttribute('aria-label', btn.title);
        }
    }
    apply(stored() === 'dark');
    document.addEventListener('DOMContentLoaded', function() {
        apply(stored() === 'dark');
        var btn = document.getElementById('themeToggle');
        if (!btn) return;
        btn.addEventListener('click', function() {
            var dark = !document.body.classList.contains('dark-mode');
            try { window.localStorage.setItem(KEY, dark ? 'dark' : 'light'); } catch (e) { /* storage blocked */ }
            apply(dark);
        });
    });
})();

// Fallback so "Continue to Model Preprocessing" works even if main script fails or is cached
window.goToModelPreprocessing = window.goToModelPreprocessing || function() {
    var s = document.getElementById('userInputSection');
    var u = document.getElementById('fileuploaddiv');
    if (s) {
        s.classList.remove('hidden');
        s.style.display = '';
    }
    if (u) {
        u.classList.add('hidden');
    }
    var tabs = document.querySelectorAll('.tab-button[data-tab]');
    if (tabs && tabs.forEach) {
        tabs.forEach(function(b) {
            b.classList.toggle('active', b.dataset.tab === 'model-preprocessing');
        });
    }
    window.scrollTo(0, 0);
};
