/* Computer check. At launch, one line on the Upload page states the RAM, CPU
   cores, free disk and system, and marks the computer as pass, warn or fail.
   On the Modeling page, when the planned run looks slow or too large for this
   computer, one line under the run button of the shown mode states the
   estimated memory and number of fits and names a lighter setting. */
(function () {
    const STATUS_CLASS = { pass: 'check-pass', warn: 'run-note-warn check-warn', fail: 'run-note-warn check-fail' };

    function paint(el, data) {
        if (!el) return;
        el.classList.remove('hidden', 'check-pass', 'check-warn', 'check-fail', 'run-note-warn');
        if (!data || !data.line) {
            el.classList.add('hidden');
            el.textContent = '';
            return;
        }
        (STATUS_CLASS[data.status] || 'check-pass').split(' ').forEach((c) => el.classList.add(c));
        const warn = data.status === 'warn' || data.status === 'fail';
        el.textContent = warn && !/^warning/i.test(data.line) ? `Warning: ${data.line}` : data.line;
    }

    function loadComputerLine() {
        const el = document.getElementById('computerCheckLine');
        if (!el) return;
        fetch(withApiRoot('/system-check'))
            .then((r) => (r.ok ? r.json() : null))
            .then((data) => paint(el, data))
            .catch(() => paint(el, null));
    }

    function visibleValue(ids) {
        for (const id of ids) {
            const el = document.getElementById(id);
            if (el && el.offsetParent !== null && el.value) return el.value;
        }
        return '';
    }

    function currentMode() {
        return document.querySelector('input[name="modelingMode"]:checked')?.value || 'simple';
    }

    function planForMode(mode) {
        if (mode === 'automl') {
            return {
                mode,
                model: visibleValue(['automlNModels', 'automlClassModels', 'automlClModels']) || 'auto',
                intensity: document.getElementById('automlIntensity')?.value || 'medium',
            };
        }
        if (mode === 'advanced') {
            return {
                mode,
                model: visibleValue(['advancedNModels', 'advancedClassModels', 'advancedClModels']),
                search: document.getElementById('hyperparameterSearch')?.value || 'none',
                iterations: document.getElementById('searchNIter')?.value,
                search_folds: document.getElementById('searchCVFolds')?.value,
                cv_folds: document.getElementById('advancedCrossValidationType')?.value === 'none'
                    ? 0 : document.getElementById('advancedCrossValidationFolds')?.value,
            };
        }
        return {
            mode: 'simple',
            model: visibleValue(['simpleNModels', 'simpleClassModels', 'simpleClModels', 'headerNModels', 'headerClassModels', 'headerClModels']),
        };
    }

    let timer = null;
    let requestNo = 0;
    function refreshRunEstimate() {
        clearTimeout(timer);
        timer = setTimeout(() => {
            const mode = currentMode();
            const el = document.getElementById(`${mode}RunEstimate`);
            ['simpleRunEstimate', 'advancedRunEstimate', 'automlRunEstimate'].forEach((id) => {
                if (id !== `${mode}RunEstimate`) paint(document.getElementById(id), null);
            });
            if (!el) return;
            const plan = planForMode(mode);
            if (mode !== 'automl' && !plan.model) {
                paint(el, null);
                return;
            }
            const mine = ++requestNo;
            fetch(withApiRoot('/system-check/run'), {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(plan),
            })
                .then((r) => (r.ok ? r.json() : null))
                // A run that fits this computer adds no line; the estimate is drawn
                // only when the run looks slow or too large.
                .then((data) => { if (mine === requestNo) paint(el, data && data.status !== 'pass' ? data : null); })
                .catch(() => paint(el, null));
        }, 250);
    }

    const WATCH = new Set([
        'simpleNModels', 'simpleClassModels', 'simpleClModels', 'headerNModels', 'headerClassModels', 'headerClModels',
        'advancedNModels', 'advancedClassModels', 'advancedClModels',
        'automlNModels', 'automlClassModels', 'automlClModels', 'automlIntensity',
        'hyperparameterSearch', 'searchNIter', 'searchCVFolds',
        'advancedCrossValidationType', 'advancedCrossValidationFolds',
    ]);
    document.addEventListener('change', (e) => {
        const t = e.target;
        if (!t) return;
        if (WATCH.has(t.id) || t.name === 'modelingMode') refreshRunEstimate();
    });
    document.addEventListener('input', (e) => {
        if (e.target && WATCH.has(e.target.id)) refreshRunEstimate();
    });
    // The Modeling view becomes visible after preprocessing; the estimate is
    // drawn when it appears.
    const modelingView = document.getElementById('modelingModeCard');
    if (modelingView && 'IntersectionObserver' in window) {
        new IntersectionObserver((entries) => {
            if (entries.some((en) => en.isIntersecting)) refreshRunEstimate();
        }).observe(modelingView);
    }
    window.refreshRunEstimate = refreshRunEstimate;

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', loadComputerLine);
    } else {
        loadComputerLine();
    }
})();
