/**
 * The application as a narrative: one rail down the left carrying navigation, the
 * loaded data and the choices for the run, with the views to its right.
 *
 * The rail is a sibling of the views, built once on DOMContentLoaded, so it is
 * there from a cold load rather than appearing after an upload. Its navigation is
 * the old top tab bar: the same button nodes are moved into it, so every id, every
 * listener and setActiveTab's NodeList keep working. Entries after Upload are
 * disabled until a file is loaded, and say why in their title.
 *
 * The five-step strip is not navigation. It stays inside the Modeling view and
 * reports where a run has got to.
 *
 * The rail reuses existing navigation and control nodes. The mode sections keep
 * their markup, element ids, and listeners, and nodes are moved rather than
 * rebuilt, so code that reads a control by id is not affected. The chosen model is read
 * from the model <select> elements rather than from a second list, so it cannot
 * drift from the registry. Depends on core.js.
 */

/* eslint-disable no-unused-vars */

// The five steps of a run, in order. Step labels match the page navigation.
const RUN_STEPS = [
    { key: 'upload', label: 'Data' },
    { key: 'preprocess', label: 'Preprocessing' },
    { key: 'setup', label: 'Model setup' },
    { key: 'run', label: 'Run' },
    { key: 'results', label: 'Results' },
];

// The views the rail navigates, in the order a run visits them. These are the
// buttons the header used to carry; the nodes are moved, not recreated, so the
// data-tab values and the handlers core.js bound to them are untouched.
const RAIL_VIEWS = ['upload', 'processing', 'model-preprocessing', 'modeling', 'historic'];

// Everything after Upload needs a file. The reason is what the entry says when a
// person hovers a disabled one, so the rail explains itself rather than going dead.
const RAIL_NEEDS_DATA = 'Upload a file first.';

// The model select of each mode, by task. switchModelingMode shows one mode at a
// time; the choices list reads whichever select belongs to the visible mode.
const MODEL_SELECTS = {
    simple: { regression: 'simpleNModels', classification: 'simpleClassModels', cluster: 'simpleClModels' },
    advanced: { regression: 'advancedNModels', classification: 'advancedClassModels', cluster: 'advancedClModels' },
    automl: { regression: 'automlNModels', classification: 'automlClassModels', cluster: 'automlClModels' },
};

function narrativeCurrentMode() {
    for (const mode of ['automl', 'simple', 'advanced']) {
        const radio = document.getElementById(mode + 'Mode');
        if (radio && radio.checked) return mode;
    }
    return 'simple';
}

/** The visible model select for the current mode, whatever the task type. */
/** The task the run is for, from the choice the app recorded. */
function narrativeTaskKey() {
    const el = document.getElementById('outputType1');
    const value = el && el.value ? el.value : '';
    if (value === 'Classifier') return 'classification';
    if (value === 'Cluster') return 'cluster';
    if (value === 'Numeric') return 'regression';
    return '';
}

/**
 * The model select the choices list reads.
 *
 * The task is read from outputType1. Visibility does not reliably identify the
 * task, because the visible select depends on the page that is open.
 */
function narrativeActiveSelect() {
    const byTask = MODEL_SELECTS[narrativeCurrentMode()] || {};
    const task = narrativeTaskKey();
    if (task && byTask[task]) {
        const el = document.getElementById(byTask[task]);
        if (el) return el;
    }
    // No task chosen yet. The regression select is the empty state the rail shows.
    for (const id of Object.values(byTask)) {
        const el = document.getElementById(id);
        if (el && el.offsetParent !== null) return el;
    }
    for (const id of Object.values(byTask)) {
        const el = document.getElementById(id);
        if (el) return el;
    }
    return null;
}

/** Two initials for the tile of an app, as KBase draws them. */
function narrativeInitials(label) {
    const words = String(label).replace(/[()]/g, '').split(/[\s_-]+/).filter(Boolean);
    if (!words.length) return '??';
    if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
    return (words[0][0] + words[1][0]).toUpperCase();
}

/** Whether the app has a loaded file, by the same test the views use. */
function narrativeHasData() {
    try {
        if (typeof checkHasDataForExploration === 'function') return Boolean(checkHasDataForExploration());
    } catch (err) {
        console.error('Data check failed:', err);
    }
    return Boolean(typeof uploadedFileName === 'string' && uploadedFileName);
}

/** Whether a task type has been chosen, which is what gives the model line a value. */
function narrativeTaskChosen() {
    const el = document.getElementById('outputType1');
    return Boolean(el && el.value);
}

/**
 * Put the page into a rail and a view column, once, on load.
 *
 * main's children are moved into the view column rather than re-created, so the
 * views keep their ids and their listeners. The rail becomes their sibling, which
 * is what lets it exist before any of them has anything in it.
 */
function narrativeBuildShell() {
    const main = document.getElementById('main-content');
    if (!main || document.getElementById('narrativePage')) return false;

    const page = document.createElement('div');
    page.id = 'narrativePage';
    page.className = 'narrative-page is-single';

    const rail = document.createElement('aside');
    rail.id = 'narrativeRail';
    rail.className = 'narrative-rail';
    rail.setAttribute('aria-label', 'Navigation and data');
    rail.innerHTML = `
        <nav class="narrative-nav" id="narrativeNav" aria-label="Main navigation"></nav>
        <section class="rail-results hidden" id="railResults">
            <button type="button" class="export-button" id="railResultsButton">Download Latest Results (.zip)</button>
            <p>Includes the most recent settings and results, not everything explored.</p>
        </section>
        <section class="narrative-panel" id="narrativeDataPanel">
            <h2 class="narrative-rail-title">Selections</h2>
            <div class="narrative-panel-head">
                <h3>Data</h3>
                <span class="narrative-count" id="narrativeDataCount">0</span>
            </div>
            <div class="narrative-panel-body" id="narrativeDataBody">
                <p class="narrative-empty">No data loaded.</p>
            </div>
        </section>
        <div class="narrative-rail-foot">
            <button type="button" class="rail-foot-button" id="railRestartButton">Restart</button>
            <a class="rail-foot-button" id="railReportBug" href="${BUG_REPORT_URL}" target="_blank" rel="noopener">Report a bug</a>
        </div>
    `;
    rail.querySelector('#railRestartButton').addEventListener('click', () => {
        if (typeof openResetPopup === 'function') openResetPopup();
    });
    prefillBugReport(rail.querySelector('#railReportBug'));
    rail.querySelector('#railResultsButton').addEventListener('click', downloadResultsSoFar);

    const views = document.createElement('div');
    views.id = 'narrativeViews';
    views.className = 'narrative-views';
    while (main.firstChild) views.appendChild(main.firstChild);

    // Shown by CSS only when the window is narrower than the layout was designed for.
    const note = document.createElement('div');
    note.id = 'narrowWindowNote';
    note.className = 'narrow-window-note';
    note.setAttribute('role', 'note');
    note.innerHTML = `
        <p>DiGiTerra is laid out for windows at least 900 pixels wide. At this width the page list moves to the top and some tables and plots are cramped. A wider window or a lower browser zoom restores the side rail.</p>
        <button type="button" class="narrow-window-close" aria-label="Hide this note">Hide</button>
    `;
    try {
        if (window.sessionStorage.getItem('digiterra-narrow-note') === 'hidden') note.hidden = true;
    } catch (e) { /* storage blocked */ }
    note.querySelector('button').addEventListener('click', () => {
        note.hidden = true;
        try { window.sessionStorage.setItem('digiterra-narrow-note', 'hidden'); } catch (e) { /* storage blocked */ }
    });
    views.insertBefore(note, views.firstChild);

    page.appendChild(rail);
    page.appendChild(views);
    main.appendChild(page);
    return true;
}

/** The zip with the report and the files of every step. The link names the run of the page,
    so the server refuses the zip after another tab trained a model. `results=1` says that the
    page shows the results of the run, and the zip then has them also after another tab has
    opened a new file. */
function downloadResultsSoFar() {
    const run = runsOfPage.results || runsOfPage.model;
    const link = document.createElement('a');
    link.href = withApiRoot('/download/results.zip') + (run ? `?run=${encodeURIComponent(run)}` : '')
        + (runsOfPage.results ? '&results=1' : '');
    link.hidden = true;
    document.body.appendChild(link);
    link.click();
    link.remove();
}

/**
 * Move the tab bar into the rail and retire the bar itself.
 *
 * The buttons are moved, not rebuilt: core.js captured them in a NodeList at load
 * and bound a click handler to each, and setActiveTab still writes to those same
 * nodes. Documentation goes last, in its own group.
 */
/* Report a bug opens the repository's bug form with the version and system
   filled in. Nothing from the uploaded data goes into the link. */
const BUG_REPORT_URL = 'https://github.com/rowanterra/DiGiTerra/issues/new?template=bug_report.yml';
function prefillBugReport(link) {
    if (!link || typeof fetch !== 'function') return;
    fetch(withApiRoot('/system-check'))
        .then((r) => (r.ok ? r.json() : null))
        .then((info) => {
            if (!info) return;
            const params = new URLSearchParams();
            if (info.version) params.set('version', info.version);
            const platform = [info.system, info.machine, info.python ? `Python ${info.python}` : '']
                .filter(Boolean).join(', ');
            if (platform) params.set('platform', platform);
            const extra = params.toString();
            if (extra) link.href = `${BUG_REPORT_URL}&${extra}`;
        })
        .catch(() => {});
}

function narrativeMoveNav() {
    const nav = document.getElementById('narrativeNav');
    if (!nav || nav.childElementCount) return;
    const bar = document.getElementById('appTabs');
    if (!bar) return;

    RAIL_VIEWS.forEach((tab) => {
        const btn = bar.querySelector(`.tab-button[data-tab="${tab}"]`);
        if (btn) nav.appendChild(btn);
    });
    const rest = Array.from(bar.querySelectorAll('.tab-button[data-tab]')).filter(
        (b) => b.dataset.tab !== 'documentation'
    );
    rest.forEach((b) => nav.appendChild(b));

    // Documentation sits in the header's right-hand group rather than in the bar,
    // so it is found on the page rather than inside it.
    // Documentation and Tutorial stay in the banner. They have to work with no data
    // loaded, and with no data there is no rail to put them in.
    // The bar keeps its node so core.js can still address it; empty, it draws nothing.
    bar.classList.add('is-retired');

    // The forward step lives at the foot of the rail, under the entry it leaves.
    const next = document.createElement('button');
    next.type = 'button';
    next.id = 'narrativeNext';
    next.className = 'success-button narrative-next hidden';
    next.addEventListener('click', () => {
        const source = narrativeNextSource();
        if (source && !source.disabled) source.click();
    });
    nav.appendChild(next);

    // The reason for a refused step goes under the button that was clicked. The settings
    // panel that had this message is closed when the page opens.
    const refusal = document.getElementById('stratErrorDiv');
    if (refusal) nav.appendChild(refusal);
}

// The in-page button that carries each view forward. The rail's forward button is
// a proxy for it: same label, same enabled state, same click. The page keeps its
// own button as the thing that holds the behaviour; the rail only repeats it.
const NEXT_SOURCE = {
    upload: 'continueToExplorationButton',
    processing: 'continueToPreprocessButton',
    'model-preprocessing': 'continueToModelingButton',
    modeling: 'continueToInferenceButton',
};

// The type shown on the file tile: the extension of the uploaded file, in capitals.
function narrativeFileType(name) {
    const match = /\.([A-Za-z0-9]{2,7})\s*(\.\.\.)?$/.exec(String(name || ''));
    return match ? match[1].toUpperCase() : 'FILE';
}

function narrativeNextSource() {
    const active = document.querySelector('#narrativeNav .tab-button.active');
    const id = active ? NEXT_SOURCE[active.dataset.tab] : null;
    const source = id ? document.getElementById(id) : null;
    // A source inside a hidden panel is not on offer, so neither is the proxy.
    return source && !source.closest('.hidden') ? source : null;
}

/** Repeat the current view's forward button in the rail, or hide the proxy. */
function narrativeRefreshNext() {
    const next = document.getElementById('narrativeNext');
    if (!next) return;
    const source = narrativeNextSource();
    const refusal = document.getElementById('stratErrorDiv');
    if (refusal && refusal.firstChild && (!source || source.id !== NEXT_SOURCE['model-preprocessing'])) {
        refusal.innerHTML = '';
    }
    const show = Boolean(source);
    if (next.classList.contains('hidden') === show) next.classList.toggle('hidden', !show);
    if (!source) return;
    const label = source.textContent.trim();
    if (next.textContent !== label) next.textContent = label;
    if (next.disabled !== source.disabled) next.disabled = source.disabled;
    const title = source.getAttribute('title') || '';
    if ((next.getAttribute('title') || '') !== title) {
        if (title) next.setAttribute('title', title);
        else next.removeAttribute('title');
    }
}

/**
 * Disable what the app would refuse.
 *
 * Everything past Upload needs a file. A disabled button does not fire its click,
 * so the rail cannot reach a view the app would turn away, and the title says why.
 */
function narrativeGateNav() {
    const nav = document.getElementById('narrativeNav');
    if (!nav) return;
    const ready = narrativeHasData();
    document.getElementById('railResults')?.classList.toggle('hidden', !ready && !narrativeLoadedModel());
    nav.querySelectorAll('.tab-button[data-tab]').forEach((btn) => {
        const tab = btn.dataset.tab;
        // A model opened from a file needs no table, so Inference stays open for it.
        const gated = tab !== 'upload' && tab !== 'documentation' && !ready
            && !(tab === 'historic' && narrativeLoadedModel());
        btn.disabled = gated;
        btn.classList.toggle('is-gated', gated);
        if (gated) {
            btn.setAttribute('title', RAIL_NEEDS_DATA);
            btn.setAttribute('aria-disabled', 'true');
        } else {
            btn.removeAttribute('title');
            btn.removeAttribute('aria-disabled');
        }
    });
}

/**
 * The run strip, inside the Modeling view.
 *
 * This is progress, not navigation: it says where a run has got to. It also takes
 * the page header, so Modeling carries one band rather than three.
 */
function narrativeBuildFlow() {
    const host = document.getElementById('columnSelection');
    if (!host || document.getElementById('narrativeFlow')) return false;

    const flow = document.createElement('nav');
    flow.id = 'narrativeFlow';
    flow.className = 'narrative-flow';
    flow.setAttribute('aria-label', 'Modeling and run progress');
    flow.innerHTML = `<ol>${RUN_STEPS.map(
        (s, i) =>
            `<li class="narrative-step" data-step="${s.key}"><span class="narrative-step-num">${i + 1}</span><span class="narrative-step-label">${s.label}</span></li>`
    ).join('')}</ol>`;

    host.insertBefore(flow, host.firstChild);
    // The page header is gone: the rail is the navigation and its active entry is the
    // title. The strip stays as one slim line of run progress at the top of the view.
    return true;
}

/** Mark the step the run has reached. Steps before it read as done. */
function narrativeSetStep(key) {
    const flow = document.getElementById('narrativeFlow');
    if (!flow) return;
    const order = RUN_STEPS.map((s) => s.key);
    const at = order.indexOf(key);
    flow.querySelectorAll('.narrative-step').forEach((li) => {
        const i = order.indexOf(li.dataset.step);
        li.classList.toggle('is-done', at > -1 && i < at);
        li.classList.toggle('is-current', i === at);
    });
    // Before a run the strip repeats the rail, so it is drawn only from the moment
    // a run starts: then it is progress the rail does not show.
    if (key === 'run' || key === 'results') flow.classList.add('is-live');
    if (key === 'upload' || key === 'preprocess' || key === 'setup') flow.classList.remove('is-live');
}

/** Draw the stages the server reports underneath the run strip.
 *
 * The five steps say where the run is; these say what it is doing inside the Run
 * step. The stage names and their state come from the same progress message the
 * loading area reads, so the two cannot disagree.
 */
function narrativeSetStages(progress) {
    const flow = document.getElementById('narrativeFlow');
    if (!flow) return;
    let host = document.getElementById('narrativeStages');
    if (!host) {
        host = document.createElement('div');
        host.id = 'narrativeStages';
        host.className = 'narrative-stages';
        flow.appendChild(host);
    }
    const stages = (progress && progress.stages) || {};
    const chips = Object.entries(stages)
        .filter(([, stage]) => stage.status !== 'skipped')
        .map(([name, stage]) => {
            const state = stage.status === 'running' ? 'running' : stage.status === 'completed' ? 'done' : 'waiting';
            const label = name.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
            const pct = state === 'running' ? ` ${Math.round(stage.progress || 0)}%` : '';
            return `<span class="narrative-stage is-${state}">${escapeHtml(label)}${pct}</span>`;
        });
    // The chips report a run in progress. Once every stage is done the strip's
    // Results step says the same thing, so the row goes away.
    const allDone = chips.length > 0 && Object.values(stages)
        .filter((stage) => stage.status !== 'skipped')
        .every((stage) => stage.status === 'completed');
    host.innerHTML = chips.length && !allDone ? chips.join('') : '';
    host.hidden = !chips.length || allDone;
}

/** Fill the data panel from what the page already knows about the upload. */
/** The letters a person typed, as a column range, and the name behind the first. */
function narrativeColumnLine() {
    const target = (document.getElementById('predictors') || {}).value || '';
    const indicators = (document.getElementById('indicators') || {}).value || '';
    if (!target && !indicators) return '';
    const named = (letters) => {
        const first = String(letters).trim().toUpperCase().match(/^[A-Z]+/);
        if (!first || typeof columnToIndex !== 'function') return '';
        const list = window.uploadedColumnNames;
        if (!Array.isArray(list)) return '';
        const name = list[columnToIndex(first[0])];
        return name ? ` (${name})` : '';
    };
    const parts = [];
    if (target) parts.push(`Target ${target.trim().toUpperCase()}${named(target)}`);
    if (indicators) parts.push(`features ${columnLettersFromIndices(featureIndices(indicators)) || 'none'}`);
    // A short part such as "features A-J" stays on one line.
    return parts.map((part) => (part.length <= 24 ? `<span class="keep-together">${escapeHtml(part)}</span>` : escapeHtml(part))).join(', ');
}

/** The record of a model opened from a file, or null. inference.js sets it. */
function narrativeLoadedModel() {
    const summary = window.loadedSharedModel;
    return summary && typeof summary === 'object' ? summary : null;
}

/** The rail entry of a model opened from a file. Every value from the file is escaped. */
function narrativeModelItemHtml(summary, withTable) {
    const name = String(summary.estimator || summary.name || 'Model');
    const targets = (summary.targets || []).join(', ');
    const predicts = summary.problem_type === 'cluster' ? 'Assigns a cluster number' : `Predicts ${targets || 'the target'}`;
    const count = (summary.inputs || []).length;
    return `
        <div class="narrative-item narrative-item-data narrative-item-model">
            <span class="narrative-tile">ZIP</span>
            <div>
                <strong>${escapeHtml(name)}</strong>
                <p>Model from a file. ${escapeHtml(predicts)}${count ? ` from ${count} feature columns` : ''}.</p>
                ${withTable ? '<p class="narrative-selection">Inference on New Data uses this model until a new run ends.</p>' : ''}
            </div>
        </div>`;
}

function narrativeRefreshData() {
    const body = document.getElementById('narrativeDataBody');
    const count = document.getElementById('narrativeDataCount');
    if (!body) return;
    const name = typeof uploadedFileName === 'string' && uploadedFileName ? uploadedFileName : '';
    const model = narrativeLoadedModel();
    if (!name) {
        body.innerHTML = model ? narrativeModelItemHtml(model, false) : '<p class="narrative-empty">No data loaded.</p>';
        if (count) count.textContent = model ? '1' : '0';
        return;
    }
    let shape = '';
    if (typeof uploadedShape === 'object' && uploadedShape && uploadedShape.rows) {
        shape = `${Number(uploadedShape.rows).toLocaleString()} \u00d7 ${uploadedShape.columns}`;
    }
    // The sentence the modeling page writes says the same thing at length. The panel
    // states the file, its shape, and which columns the run uses, once they are set.
    const columns = narrativeColumnLine();
    const joined = typeof uploadedJoinedFiles === 'object' && uploadedJoinedFiles.length
        ? `Joined with ${uploadedJoinedFiles.join(', ')}` : '';
    body.innerHTML = `
        <div class="narrative-item narrative-item-data">
            <span class="narrative-tile">${escapeHtml(narrativeFileType(name))}</span>
            <div>
                <strong class="narrative-file-name" title="${escapeHtml(name)}">${escapeHtml(name)}</strong>
                <button type="button" class="narrative-replace" id="narrativeReplaceFile">Replace</button>
                ${shape ? `<p>${escapeHtml(shape)}</p>` : ''}
                ${joined ? `<p class="narrative-selection narrative-file-name" title="${escapeHtml(joined)}">${escapeHtml(joined)}</p>` : ''}
                ${columns ? `<p class="narrative-selection">${columns}</p>` : ''}
            </div>
        </div>
        ${narrativeChoicesHtml()}
        ${model ? narrativeModelItemHtml(model, true) : ''}
    `;
    if (count) count.textContent = model ? '2' : '1';
}

/** The scaler name for the rail, with the target transform of a regression. */
function readScalerSetting() {
    const scaler = document.getElementById('scaler');
    if (!scaler) return '';
    const name = (scaler.options[scaler.selectedIndex] || {}).text || scaler.value;
    const transform = document.getElementById('targetTransform');
    const task = (document.getElementById('outputType1') || {}).value;
    return transform && transform.value === 'log' && task === 'Numeric' ? `${name}, log target` : name;
}

/** The train and test percentages for the rail, with the group column when one is set. */
function readSplitSetting() {
    const train = document.getElementById('trainSize');
    if (!train || !train.value) return '';
    const share = `${Math.round(Number(train.value) * 100)} / ${Math.round((1 - Number(train.value)) * 100)}`;
    const group = ((document.getElementById('groupSplitColumn') || {}).value || '').trim().toUpperCase();
    return group ? `${share}, groups in ${group}` : share;
}

/* The choices the run will use, read from the controls on each page and listed
   under the file. The list is the same whichever page is open, so a person can
   see what Preprocessing decided while on Modeling. "change" opens the page and
   the setting. */
const CHOICE_PAGES = [
    { tab: 'model-preprocessing', label: 'Preprocessing', items: [
        { name: 'Blanks', read: () => {
            const drop = document.getElementById('dropMissing');
            const impute = document.getElementById('imputeStrategy');
            if (!drop) return '';
            const scope = { indicatorAndTarget: 'features and target', indicator: 'features', target: 'target', all: 'all columns' }[drop.value];
            if (!scope) return 'kept';
            const fill = impute && impute.value && impute.value !== 'none' ? (/^[0-9.]+$/.test(impute.value) ? `filled with ${impute.value}` : `filled with the ${impute.value}`) : 'rows removed';
            return `${fill} (${scope})`;
        }, ids: ['dataCleaningMissingWrapper', 'imputeDiv'] },
        { name: 'Category columns', read: () => {
            const use = document.getElementById('useTransformer');
            const cols = document.getElementById('transformerColumn');
            if (!use) return '';
            if (use.value !== 'Yes' && use.value !== 'yes') return 'none';
            return cols && cols.value ? `one-hot: ${cols.value}` : 'one-hot encoded';
        }, ids: ['transformerOptionWrapper', 'transformerYes'] },
        { name: 'Stratify', read: () => {
            const yn = document.getElementById('scalingYesNo');
            const col = document.getElementById('specificVariableSelect');
            if (!yn) return '';
            return (yn.value === 'Yes' || yn.value === 'yes') ? (col && col.value ? `by ${(col.options && col.options[col.selectedIndex]) ? col.options[col.selectedIndex].text : col.value}` : 'yes') : 'no';
        }, ids: ['scalingQuestion', 'scalingYes'] },
        { name: 'Scaler', read: readScalerSetting, ids: ['preprocessScaler'] },
        { name: 'Split', read: readSplitSetting, ids: ['preprocessSplit'] },
        { name: 'Seed', read: () => { const e = document.getElementById('seedValue'); return e && e.value ? String(e.value) : ''; }, ids: ['preprocessSeed'] },
    ] },
    // The model is chosen on Modeling, so its lines appear from Modeling onward.
    { tab: 'modeling', label: 'Modeling', views: ['modeling', 'historic'], items: [
        { name: 'Mode', read: () => ({ automl: 'AutoML', simple: 'Simple', advanced: 'Advanced' }[narrativeCurrentMode()] || ''), ids: ['modelingModeCard'] },
        { name: 'Model', read: () => {
            if (!narrativeTaskChosen()) return '';
            const sel = narrativeActiveSelect();
            if (!sel) return '';
            const opt = sel.value ? sel.options[sel.selectedIndex] : null;
            if (opt) return opt.textContent.trim();
            return narrativeCurrentMode() === 'automl' ? 'best of the compared candidates' : 'not chosen';
        }, ids: () => { const sel = narrativeActiveSelect(); return sel ? [sel.id] : []; } },
        { name: 'Search', read: () => {
            if (narrativeCurrentMode() !== 'advanced') return '';
            const e = document.getElementById('hyperparameterSearch');
            return e && e.value && e.value !== 'none' ? (e.options[e.selectedIndex] || {}).text || e.value : '';
        }, ids: ['hyperparameterSearch'] },
    ] },
];

const CHOICE_VIEWS = new Set(['model-preprocessing', 'modeling', 'historic']);

function narrativeChoicesHtml() {
    if (typeof preprocessColumnsChosen === 'function' && !preprocessColumnsChosen()) return '';
    // Upload and Data Exploration come before the choices are made; listing
    // them there confuses a first run, so the list starts at Model Preprocessing.
    const active = document.querySelector('#narrativeNav .tab-button.active');
    if (!active || !CHOICE_VIEWS.has(active.dataset.tab)) return '';
    let html = '';
    CHOICE_PAGES.forEach((page) => {
        if (page.views && !page.views.includes(active.dataset.tab)) return;
        const rows = page.items.map((it) => ({ it, value: it.read() })).filter((r) => r.value);
        if (!rows.length) return;
        html += `<li class="narrative-choice-page">${escapeHtml(page.label)}</li>`;
        rows.forEach(({ it, value }) => {
            html += `<li><strong>${escapeHtml(it.name)}</strong> ${escapeHtml(value)}<button type="button" class="narrative-choice-change" aria-label="edit ${escapeHtml(it.name)}" data-tab="${page.tab}" data-ids="${(typeof it.ids === 'function' ? it.ids() : it.ids).join(',')}">edit</button></li>`;
        });
    });
    return html ? `<ul class="narrative-choices" aria-label="Choices for this run">${html}</ul>` : '';
}

document.addEventListener('click', (e) => {
    const btn = e.target.closest('.narrative-choice-change');
    if (!btn) return;
    const entry = document.querySelector(`#narrativeNav .tab-button[data-tab="${btn.dataset.tab}"]`);
    if (entry && !entry.disabled) entry.click();
    const ids = (btn.dataset.ids || '').split(',').filter(Boolean);
    if (typeof revealPreprocessBlocks === 'function') revealPreprocessBlocks(ids);
    const first = ids.map((id) => document.getElementById(id)).find((el) => el);
    if (first) {
        first.scrollIntoView({ block: 'center', behavior: 'smooth' });
        const fields = first.matches('select, input, textarea') ? [first] : [...first.querySelectorAll('select, input:not([type=hidden]), textarea')];
        // Some lists of columns keep a hidden select beside the picker, which takes no focus.
        const ctl = fields.find((el) => !el.disabled && el.tabIndex >= 0 && !el.closest('[aria-hidden="true"]') && el.getClientRects().length);
        if (ctl) ctl.focus({ preventScroll: true });
    }
});

// The list follows the controls: any change on the preprocessing form redraws it.
document.addEventListener('change', (e) => {
    if (e.target.closest && e.target.closest('#preprocessform')) narrativeRefreshData();
});
document.addEventListener('input', (e) => {
    if (e.target.closest && e.target.closest('#preprocessform') && (e.target.id === 'trainSize' || e.target.id === 'seedValue')) narrativeRefreshData();
});
document.addEventListener('click', (e) => {
    if (e.target.closest && e.target.closest('#narrativeNav .tab-button, .narrative-next, #continueToPreprocessButton, #continueToModelingButton, #continueToInferenceButton')) {
        window.setTimeout(narrativeRefreshData, 80);
    }
});

/**
 * Show the rail once a file is loaded, and keep it from then on.
 *
 * With no data the rail would carry an empty data panel and five
 * entries that all refuse, so the welcome and upload screens take the whole page
 * instead. The shell is the same one either way: a class collapses the grid to one
 * column rather than a second layout being built.
 */
function narrativeApplyLayout() {
    const page = document.getElementById('narrativePage');
    if (!page) return;
    // narrativeGateNav reads the same answer, so the rail appears exactly when its
    // entries stop refusing.
    const shown = narrativeHasData() || Boolean(narrativeLoadedModel());
    if (shown) page.classList.remove('is-single');
    else if (!page.dataset.railShown) page.classList.add('is-single');
    if (shown) page.dataset.railShown = 'true';
}

/** Bring the rail's parts up to date with whatever the app now knows. */
function narrativeSync() {
    narrativeApplyLayout();
    narrativeGateNav();
    narrativeRefreshNext();
    narrativeRefreshData();
}

function narrativeWire() {
    // The Data panel is redrawn, so the click is caught on the panel rather than
    // bound to a button that will not be the same node next time.
    const dataBody = document.getElementById('narrativeDataBody');
    if (dataBody) {
        dataBody.addEventListener('click', (e) => {
            if (!e.target.closest('#narrativeReplaceFile')) return;
            if (typeof openResetPopup === 'function') openResetPopup(true);
        });
    }

    ['indicators', 'predictors'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', narrativeRefreshData);
    });

    ['automlMode', 'simpleMode', 'advancedMode'].forEach((id) => {
        const radio = document.getElementById(id);
        if (radio) {
            radio.addEventListener('change', () => {
                narrativeRefreshData();
            });
        }
    });
    Object.values(MODEL_SELECTS).forEach((byTask) => {
        Object.values(byTask).forEach((id) => {
            const el = document.getElementById(id);
            if (el) el.addEventListener('change', narrativeRefreshData);
        });
    });
}

/** Build the shell once, then keep it in step with the app. */
function narrativeInit() {
    try {
        if (!narrativeBuildShell()) return;
        narrativeMoveNav();
        narrativeWire();
        narrativeSync();
    } catch (err) {
        // A rail that fails to build must not take the application with it.
        console.error('Narrative shell not built:', err);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    narrativeInit();

    // setActiveTab writes the active class on these same nodes, on every
    // navigation and once when an upload succeeds, so watching them is how the
    // rail learns that a file has arrived without anything having to call it.
    const nav = document.getElementById('narrativeNav');
    if (nav) {
        const watch = new MutationObserver(narrativeSync);
        nav.querySelectorAll('.tab-button[data-tab]').forEach((btn) =>
            watch.observe(btn, { attributes: true, attributeFilter: ['class'] })
        );
    }

    // The forward buttons change without navigation: Continue to Modeling is
    // enabled once a task type is chosen, and Continue to Inference is created when
    // a run finishes. Watching the views for those changes keeps the proxy honest.
    const views = document.getElementById('narrativeViews');
    if (views) {
        new MutationObserver(narrativeRefreshNext).observe(views, {
            subtree: true,
            childList: true,
            attributes: true,
            attributeFilter: ['disabled', 'class'],
        });
    }

    // The Modeling view is revealed by a class change rather than by navigation.
    // The run strip is built the first time it is shown and stays with it.
    const host = document.getElementById('columnSelection');
    if (!host) return;
    const build = () => {
        if (host.classList.contains('hidden')) return;
        narrativeBuildFlow();
        narrativeSetStep('setup');
        narrativeSync();
    };
    build();
    new MutationObserver(build).observe(host, { attributes: true, attributeFilter: ['class'] });
});


/* Documentation is reading, not the run, so it takes the whole page whether or
   not data is loaded. The section's own hidden class is the signal: the layout
   follows it, so every route into the documentation behaves the same. */
(function narrativeDocumentationLayout() {
    const start = () => {
        const doc = document.getElementById('documentation');
        const page = document.getElementById('narrativePage');
        if (!doc || !page) return false;
        const apply = () => page.classList.toggle('is-doc', !doc.classList.contains('hidden'));
        new MutationObserver(apply).observe(doc, { attributes: true, attributeFilter: ['class'] });
        apply();
        return true;
    };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => { if (!start()) setTimeout(start, 0); });
    else if (!start()) setTimeout(start, 0);
})();
