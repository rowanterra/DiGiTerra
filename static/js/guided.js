/* The guided page. One script, no framework.
 *
 * Four steps, one on screen at a time, each filling the window: upload,
 * target, model and run, result. The Guided and Full modes show the same
 * steps; Full also shows every setting the training route accepts. A step
 * opens when the one before it has produced what it needs; the step buttons
 * and the Continue button in the sidebar and the Back buttons move between opened steps, and
 * focus lands on the shown step's heading. Every control has an explanation
 * that opens on hover or focus of its help button (and is read by a screen
 * reader through aria-describedby), dismissed with Escape. Errors go to one
 * alert region; progress goes to a polite live region.
 */
(function () {
  'use strict';
  const API = (window.DIGITERRA_API_ROOT || '').replace(/\/$/, '');
  const $ = (id) => document.getElementById(id);
  const state = { columns: [], types: [], target: null, predictors: [], task: null, model: null, models: null, hyper: {}, opened: 1, current: 1 };

  // ---- explanations, one per control (plain language, one or two sentences)
  const HELP = {
    modeGroup: 'Guided uses default settings, and Full shows additional model and preprocessing options in the same four steps. The choice is stored in this browser.',
    file: 'A table with one header row. CSV, tab-separated text (.tsv), delimited text (.txt), Excel (.xlsx, .xlsm) and Parquet are read. Nothing is sent anywhere except this server.',
    detectionLimitRule: 'A laboratory reports a value below its detection limit as text, such as <0.5. The rule replaces these values with a number and keeps the column numeric. With Do not replace, the column is read as text. New rows at prediction follow the same rule.',
    target: 'The column to predict. The page proposes classification for a text column or a number with few distinct values, and regression for other numbers.',
    predictors: 'Columns used as model inputs. All columns except the target are used unless changed here. Identifier columns and anything that leaks the target should be removed.',
    task: 'Classification predicts a class label. Regression predicts a number. Clustering groups rows without a target. The page proposes a task from the target column, and a different task can be selected.',
    model: 'The estimator to fit, from scikit-learn. The Guided default is a random forest for regression and classification and k-means for clustering.',
    hyperTable: 'The parameters of the chosen estimator, as defined in scikit-learn. The table lists the default of each parameter. Typed values are passed to the estimator and recorded in the run manifest.',
    splitMethod: 'How rows are divided into training and test halves. Random is the usual choice. Time-ordered keeps the latest rows for the test. Grouped keeps every row of a group on one side, for data where several rows come from one site or sample.',
    splitColumn: 'The column used for a time-ordered or grouped split. Not used by the random split.',
    testSize: 'The fraction of rows held out as the test set. 0.20 keeps one row in five for testing.',
    stratify: 'Gives the training and test sets of a random split about the same proportions of the chosen column. For classification, the target column is the default.',
    targetTransform: 'Log fits the base 10 logarithm of the target, for a positive target that covers several orders of magnitude, such as a concentration. The metrics, figures, and predictions are reported in the units of the data. Regression only.',
    numberCodes: 'Numbers such as -999 that often stand for a missing value. Read as blanks treats them like empty cells, in this run and in a prediction file.',
    scaler: 'Rescales the features before fitting. Tree models do not need scaling, and distance and linear models often do. Standard centers to mean zero and unit variance, and min-max maps to 0 to 1. Robust uses the median and quartiles, and quantile maps to a uniform distribution.',
    dropMissing: 'Rows with a blank in a modeling column are removed, or the blank is filled with the column mean, median, or mode. Fill values are computed on the training rows only.',
    zeroHandle: 'Treatment of zeros in the modeling columns, for data where zero means "not measured". The zeros are kept, the rows are removed, or the zeros are filled with the column mean or median.',
    seed: 'The seed controls the split and the other randomized steps, and is written to the run record. A refit reproduces a result only with the same data, package versions, and processor type. With no seed, a random one is used and written to the run record.',
    sigfig: 'Decimal places shown for the metrics. The predictions file is written at full precision.',
    featureSelection: 'Keeps a subset of features before fitting: the k with the strongest univariate score, recursive elimination, or the ones a model weights. The chosen columns are named in the result.',
    featureK: 'How many features to keep when feature selection is on.',
    outlierMethod: 'Finds and removes outlying training rows before fitting, by interquartile range, z-score, an isolation forest, or the local outlier factor. The count removed is reported.',
    cvType: 'Cross-validation on all rows of the cleaned file, reported separately from the test score. The folds refit the missing-value fill, scaler, target transform, and replacement of zeros, but not feature selection or outlier removal. Stratified K-fold keeps the class mix in each fold.',
    cvFolds: 'How many folds the cross-validation uses.',
    search: 'Searches over hyperparameter values with cross-validation and keeps the best set. Randomized search tries a sample of combinations, and grid search tries all of them. The chosen values are written to the run record.',
    runBtn: 'Fits the model with the settings on this page. A blocking problem in the data stops the run, and the message states the reason.',
    result: 'The metrics on the held-out test rows, the baseline on the same rows, the data warnings, and the parameters as fitted. The bundle link downloads the run record and the model.',
    predictFile: 'A table with the same feature columns as the training file. Predictions are written with a novelty score and a note for rows outside the training range.',
  };
  const PARAM_HELP = {
    n_estimators: 'Number of trees or boosting rounds. More trees or rounds take longer.',
    max_depth: 'Deepest a tree may grow. Smaller values fit less closely to the training rows.',
    n_neighbors: 'Number of nearest training rows used for a prediction. Small values follow the training rows closely.',
    weights: 'With uniform, all neighbors have one vote. With distance, nearer neighbors have more weight.',
    learning_rate: 'How much each boosting round changes the model. Smaller needs more rounds. For a neural network, the schedule of the step size: constant, invscaling, or adaptive.',
    max_features: 'How many features each split or each estimator considers. A decimal is a share of the features. Where the default is 1.0, the value 1 also means all features.',
    max_samples: 'Number or share of the training rows that each estimator is fitted on. The value 1 means all rows.',
    C: 'Penalty on errors. A larger C fits the training rows more closely, and a smaller C gives a simpler model.',
    alpha: 'Regularization strength for linear models and neural networks. Larger values regularize more. For the quantile and Huber losses of gradient boosting, alpha is the quantile, between 0 and 1.',
    max_iter: 'Largest number of solver iterations.',
    tol: 'Stopping tolerance for the solver.',
    random_state: 'Seed for this estimator. The run seed is used when blank.',
    class_weight: 'Weight of each class. With balanced, rare classes have more weight.',
    criterion: 'The split quality measure the trees use.',
    min_samples_leaf: 'Fewest rows a leaf may contain. Larger values smooth the tree.',
    min_samples_split: 'Fewest rows a node needs before it can split.',
    kernel: 'The kernel function of the support vector machine.',
    gamma: 'Kernel coefficient for rbf, poly, and sigmoid kernels. A larger value for rbf limits the influence of a training row to nearer rows.',
    solver: 'The optimization routine of the estimator.',
    penalty: 'The regularization type.',
    n_jobs: 'CPU cores to use. The default is one core.',
    p: 'Power of the Minkowski distance: 1 is Manhattan, 2 is Euclidean.',
    metric: 'The distance measure between rows.',
  };

  // ---- helpers
  // The name of the table that this page read. The server refuses a column selection that
  // was made from an earlier table, for example after another tab opened another file.
  let tableOfPage = '';
  // The run that this page shows. The server refuses its files and predictions after another
  // tab gave the session another model.
  let runOfPage = '';
  const runQuery = () => (runOfPage ? '?run=' + encodeURIComponent(runOfPage) : '');
  function keepTable(r) { tableOfPage = r.headers.get('X-DiGiTerra-Table') || tableOfPage; }
  function csrfHeaders() {
    const own = location.port ? `digiterra_csrf_${location.port}` : 'digiterra_csrf';
    const m = document.cookie.match(new RegExp(`(?:^|;\\s*)${own}=([^;]*)`))
      || document.cookie.match(/(?:^|;\s*)digiterra_csrf=([^;]*)/);
    return Object.assign(m ? { 'X-DiGiTerra-CSRF': decodeURIComponent(m[1]) } : {}, tableOfPage ? { 'X-DiGiTerra-Table': tableOfPage } : {});
  }
  async function postJSON(path, body) {
    const r = await fetch(API + path, { method: 'POST', headers: Object.assign({ 'Content-Type': 'application/json' }, csrfHeaders()), body: JSON.stringify(body) });
    keepTable(r);
    const j = await r.json().catch(() => ({ error: 'The server answered with something that is not JSON.' }));
    if (!r.ok || j.error) throw Object.assign(new Error(j.error || ('HTTP ' + r.status)), { stoppedRun: Boolean(j.stopped_run), tableChanged: Boolean(j.table_changed) });
    return j;
  }
  async function getJSON(path) {
    const r = await fetch(API + path);
    const j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  }
  // columnNamesHtml escapes the text and draws the column names as badges.
  function named(t) { return columnNamesHtml(t, state.columns); }
  function showError(msg) { const e = $('errors'); e.innerHTML = named(msg); e.classList.remove('hidden'); e.focus(); }
  function clearError() { const e = $('errors'); e.textContent = ''; e.classList.add('hidden'); }
  // A number of a result with a minus sign in place of a hyphen, as in the report.
  function minusSign(t) { return String(t).replace(/^-(?=\d|\.\d|inf$)/, '\u2212'); }
  function esc(t) { return String(t).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

  // ---- help buttons and tooltips (WCAG 1.4.13: hoverable, dismissible with Escape, persistent)
  let tipCounter = 0;
  // The explanation opens on hover over the words it explains (a label, legend,
  // heading or table header), and on keyboard focus of the control the words
  // name; a target with no control of its own takes tabindex 0 so that a
  // keyboard reaches it too. The tooltip stays open while the pointer is over
  // it and closes on Escape (WCAG 1.4.13). It is never inside a label, legend or
  // heading, so the accessible name of the control stays the label alone.
  function attachHelp(target, text, labelText, control) {
    if (!target || !text) return null;
    const id = 'tip' + (++tipCounter);
    const tip = document.createElement('span');
    tip.className = 'tip'; tip.id = id; tip.setAttribute('role', 'tooltip'); tip.textContent = text;
    const wrap = document.createElement('span'); wrap.className = 'helpwrap';
    wrap.appendChild(tip);
    target.classList.add('tipword');
    if (['LABEL', 'LEGEND', 'H2', 'H3', 'BUTTON'].includes(target.tagName)) target.insertAdjacentElement('afterend', wrap);
    else target.appendChild(wrap);
    // A tooltip that would cross the right or lower edge of the window is moved back inside.
    const fit = () => {
        tip.style.transform = '';
        const box = tip.getBoundingClientRect();
        const at = target.getBoundingClientRect();
        const dx = Math.min(0, window.innerWidth - 8 - box.right) + Math.max(0, 8 - box.left);
        let dy = 0;
        // Moved sideways onto its label, or below the lower edge: the tooltip goes under
        // the label when there is room, otherwise above. The label stays clickable.
        const covers = dx !== 0 && box.left + dx < at.right && box.right + dx > at.left && box.top < at.bottom && box.bottom > at.top;
        if (covers) dy = at.bottom + 6 - box.top;
        if (box.bottom + dy > window.innerHeight - 8) dy = at.top - 6 - box.bottom;
        if (dx || dy) tip.style.transform = 'translate(' + dx + 'px, ' + dy + 'px)';
    };
    const open = () => { wrap.classList.remove('dismissed'); wrap.classList.add('open'); fit(); };
    const close = () => wrap.classList.remove('open');
    target.addEventListener('mouseenter', open);
    target.addEventListener('mouseleave', (ev) => { if (!wrap.contains(ev.relatedTarget)) close(); });
    wrap.addEventListener('mouseleave', (ev) => { if (ev.relatedTarget !== target && !target.contains(ev.relatedTarget)) close(); });
    const focusable = control || (target.hasAttribute('tabindex') ? target : null);
    if (focusable) {
      // focusin and focusout bubble, so a fieldset of radios opens one tooltip for the group.
      focusable.addEventListener('focusin', (ev) => { if (ev.target.matches(':focus-visible')) open(); });
      focusable.addEventListener('focusout', (ev) => { if (!focusable.contains(ev.relatedTarget)) close(); });
    } else {
      target.tabIndex = 0;
      target.setAttribute('aria-describedby', id);
      target.addEventListener('focus', open);
      target.addEventListener('blur', close);
    }
    if (labelText) wrap.dataset.for = labelText;
    return id;
  }
  // Escape closes every open tooltip; the one of the focused control stays closed
  // until focus moves on.
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Escape') return;
    document.querySelectorAll('.helpwrap.open').forEach((w) => { w.classList.remove('open'); w.classList.add('dismissed'); });
  });
  function helpForControl(id) {
    const ctl = $(id); if (!ctl) return;
    const label = document.querySelector('label[for="' + id + '"]') || (ctl.tagName === 'BUTTON' ? ctl : null);
    const tipId = attachHelp(label || ctl.parentElement, HELP[id], label ? label.textContent.trim() : id, ctl);
    if (tipId) ctl.setAttribute('aria-describedby', tipId);
  }
  ['file', 'detectionLimitRule', 'target', 'predictors', 'task', 'model', 'splitMethod', 'splitColumn', 'testSize', 'stratify', 'targetTransform', 'scaler', 'numberCodes', 'dropMissing', 'zeroHandle',
    'seed', 'sigfig', 'featureSelection', 'featureK', 'outlierMethod', 'cvType', 'cvFolds', 'search', 'runBtn', 'predictFile'].forEach(helpForControl);
  attachHelp(document.querySelector('#modeGroup legend'), HELP.modeGroup, 'the mode', $('modeGroup'));
  attachHelp(document.querySelector('#hyperBox h3'), HELP.hyperTable, 'the hyperparameter table');
  attachHelp(document.querySelector('#step4 h2'), HELP.result, 'the result');

  // ---- steps
  function showStep(n, focus) {
    state.current = n;
    document.querySelectorAll('section.step').forEach((s) => s.classList.toggle('current', s.id === 'step' + n));
    document.querySelectorAll('nav.steps button').forEach((b) => {
      const k = Number(b.dataset.step);
      if (k === n) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    });
    clearError();
    openStep(n);
    if (focus) $('h' + n + 's').focus();
  }
  function openStep(n) {
    if (n > state.opened) state.opened = n;
    document.querySelectorAll('nav.steps button[data-step]').forEach((b) => {
      b.disabled = Number(b.dataset.step) > state.opened;
      b.title = b.disabled ? 'This step opens when the step before it is done.' : '';
    });
    drawRail();
  }
  function startOver() {
    state.opened = 1; state.file = null; $('file').value = ''; $('uploadStatus').textContent = '';
    showStep(1, true);
  }

  // ---- the sidebar: the next step, the file, and the choices that a run would send
  const NEXT_STEP = { 1: 'Continue to Target', 2: 'Continue to Model and Run', 3: 'Continue to Result' };
  const nameOf = (i) => (state.types.find((c) => c.index === Number(i)) || {}).name || '';
  const chosenText = (id) => ($(id).selectedOptions[0] || {}).textContent || '';
  // A setting that is on the page in Full only has no edit link in Guided.
  function railChoices() {
    const full = document.body.dataset.mode === 'full';
    const req = buildRequest();
    const lower = (id) => chosenText(id).replace(/^./, (c) => c.toLowerCase());
    const texts = req.transformerCols.map(nameOf);
    const test = Math.round((Number(req.testSize) || 0) * 100);
    const split = { time: ', time-ordered', group: ', grouped' }[req.splitMethod] || '';
    const by = split && req.splitColumn !== '' ? ' by ' + nameOf(req.splitColumn) : '';
    return [
      ['Preprocessing', [
        ['Blanks', req.imputeStrategy === 'none' ? 'rows removed' : lower('dropMissing'), 'dropMissing', full],
        ['Zeros', req.zeroHandle === 'none' ? '' : lower('zeroHandle'), 'zeroHandle', full],
        ['Category columns', texts.length ? 'one-hot: ' + texts.join(', ') : 'none', 'predictors', full, 2],
        ['Stratify', req.stratifyBool ? 'by ' + nameOf(req.stratifyColumn) : 'no', 'stratify', full && req.splitMethod === 'random'],
        ['Scaler', chosenText('scaler') + (req.targetTransform === 'log' ? ', log target' : ''), 'scaler', true],
        ['Split', (100 - test) + ' / ' + test + split + by, 'testSize', full],
        ['Seed', req.seedValue === null ? 'random' : String(req.seedValue), 'seed', full],
      ]],
      ['Modeling', [
        ['Task', { classification: 'Classification', regression: 'Regression', cluster: 'Clustering' }[state.task] || '', 'task', true],
        ['Model', chosenText('model'), 'model', true],
        ['Search', req.hyperparameterSearch === 'none' || state.task === 'cluster' ? '' : chosenText('search'), 'search', full],
      ]],
    ];
  }
  function drawRail() {
    const next = $('railNext');
    const to = state.current + 1;
    next.classList.toggle('hidden', !NEXT_STEP[state.current] || to > state.opened);
    next.textContent = NEXT_STEP[state.current] || '';
    next.dataset.go = String(to);
    const zip = Boolean(runOfPage && $('result').innerHTML);
    $('railZipBox').classList.toggle('hidden', !zip);
    if (zip) $('railZip').href = API + '/download/results.zip' + runQuery() + '&results=1';
    $('railSelections').classList.toggle('hidden', !state.file);
    if (!state.file) return;
    const type = (/\.([A-Za-z0-9]{2,7})$/.exec(state.file.name) || [])[1] || 'file';
    $('railType').textContent = type.toUpperCase();
    $('railType').classList.toggle('is-long', type.length > 4);
    $('railFile').textContent = $('railFile').title = state.file.name;
    $('railShape').textContent = Number(state.file.rows).toLocaleString('en-US') + ' \u00d7 ' + state.file.columns;
    const count = state.predictors.length + (state.predictors.length === 1 ? ' feature' : ' features');
    $('railColumns').textContent = state.task === 'cluster' ? count : 'Target ' + nameOf(state.target) + ', ' + count;
    // The choices are listed from the step where they are made, as on the classic page.
    $('railChoices').classList.toggle('hidden', state.current < 3);
    const held = document.activeElement?.closest?.('#railChoices') ? document.activeElement.dataset.edit : '';
    $('railChoices').innerHTML = railChoices().map(([page, rows]) => '<li class="rail-page">' + page + '</li>'
      + rows.filter((row) => row[1]).map(([name, value, id, here, step]) => '<li><strong>' + name + '</strong> ' + esc(value)
        + (here ? ' <button type="button" class="rail-link" aria-label="edit ' + name + '" data-edit="' + id + '" data-at="' + (step || 3) + '">edit</button>' : '') + '</li>').join('')).join('');
    if (held) document.querySelector('#railChoices [data-edit="' + held + '"]')?.focus();
  }
  $('railChoices').addEventListener('click', (ev) => {
    const b = ev.target.closest('[data-edit]');
    if (!b) return;
    showStep(Number(b.dataset.at), false);
    $(b.dataset.edit).focus();
  });
  $('railReplace').addEventListener('click', () => { showStep(1, false); $('file').focus(); });
  $('railRestart').addEventListener('click', startOver);
  $('main').addEventListener('change', () => drawRail());
  document.querySelectorAll('nav.steps button, button.back').forEach((b) => {
    b.addEventListener('click', () => {
      const n = Number(b.dataset.step || b.dataset.go);
      if (b.classList.contains('back') && b.dataset.go === '1' && b.textContent.startsWith('Start over')) { startOver(); return; }
      if (n <= state.opened) showStep(n, true);
    });
  });

  // ---- mode
  function setMode(mode) {
    document.body.dataset.mode = mode;
    try { localStorage.setItem('digiterra.guided.mode', mode); } catch (e) { /* storage may be unavailable */ }
    document.querySelectorAll('input[name=mode]').forEach((r) => { r.checked = r.value === mode; });
    drawRail();
  }
  document.querySelectorAll('input[name=mode]').forEach((r) => r.addEventListener('change', () => setMode(r.value)));
  try { const saved = localStorage.getItem('digiterra.guided.mode'); if (saved === 'full' || saved === 'guided') setMode(saved); } catch (e) { /* ignore */ }

  // ---- step 1: upload
  $('uploadForm').addEventListener('submit', async (ev) => {
    ev.preventDefault(); clearError();
    const f = $('file').files[0];
    if (!f) { showError('Choose a file first.'); return; }
    $('uploadStatus').textContent = 'Uploading ' + f.name + '.';
    const fd = new FormData(); fd.append('file', f);
    const limitRule = $('detectionLimitRule');
    // No rule is preset. With no rule, the upload counts the values and replaces none.
    if (limitRule && limitRule.value) fd.append('detectionLimitRule', limitRule.value);
    try {
      const r = await fetch(API + '/upload', { method: 'POST', headers: csrfHeaders(), body: fd });
      keepTable(r);
      const j = await r.json();
      if (!r.ok || j.error) throw new Error(j.error || ('HTTP ' + r.status));
      if (j.detection_limit_count > 0) {
        $('uploadStatus').textContent = '';
        showError(String(j.detection_limits_note || '').replace(/\s*Select the rule for these values on Model Preprocessing\.?\s*$/, '') + ' Select a rule for these values under the file, then upload the file again.');
        $('detectionLimitBox').classList.remove('hidden');
        limitRule.focus();
        return;
      }
      state.columns = j.columns;
      state.scalerChosen = false;
      // The page goes on to step 2 after an upload, so a doubt about the table itself stands there too.
      $('tableHint').innerHTML = named([j.sheet_note, j.first_row_note].filter(Boolean).join(' '));
      $('numberCodes').value = 'number';
      $('numberCodesNote').innerHTML = j.number_codes_note ? named(j.number_codes_note) : '';
      $('numberCodesBox').classList.toggle('hidden', !j.number_codes_note);
      // The results on the page are of the earlier file.
      $('result').innerHTML = '';
      state.opened = Math.min(state.opened, 3);
      let t;
      try { t = await getJSON('/column-types'); } catch (e2) { throw new Error('The file was received, but its columns could not be read. ' + e2.message); }
      state.types = t.columns;
      state.file = { name: j.filename, rows: j.rows, columns: j.numcols };
      $('uploadStatus').innerHTML = esc(j.filename + ': ' + j.rows + ' rows, ' + j.numcols + ' columns.') + (j.warnings ? ' ' + named(j.warnings.join(' ').replace(/ Model Preprocessing has a choice for it\./, ' Step 3 has a choice for it.')) : '');
      fillColumns();
      openStep(3);   // target and model are filled with proposals, so both open at once
      showStep(2, true);
    } catch (e) { showError('Upload failed. ' + e.message); }
  });

  function fillColumns() {
    const target = $('target'); target.innerHTML = '';
    const pred = $('predictors'); pred.innerHTML = '';
    const split = $('splitColumn'); split.innerHTML = '<option value="">None</option>';
    const strat = $('stratify'); strat.innerHTML = '<option value="">None</option>';
    state.types.forEach((c) => {
      const o = document.createElement('option'); o.value = c.index; o.textContent = c.name + (c.numeric ? '' : c.true_false ? ' (True/False)' : ' (text)'); target.appendChild(o);
      const p = document.createElement('option'); p.value = c.index; p.textContent = c.name; p.selected = true; pred.appendChild(p);
      const s = document.createElement('option'); s.value = c.index; s.textContent = c.name; split.appendChild(s);
      const st = document.createElement('option'); st.value = c.index; st.textContent = c.name; strat.appendChild(st);
    });
    stratifyChosen = false;
    // The last column is proposed as the target, which is where most files keep it.
    target.value = String(state.types.length - 1);
    target.dispatchEvent(new Event('change'));
  }

  // ---- step 2: target and predictors
  // Stratify by defaults to the target for classification and to None for the other tasks,
  // as on the classic page. A choice of the person stays, except a target that is no longer one.
  let stratifyChosen = false, stratifyTarget = '';
  $('stratify').addEventListener('change', () => { stratifyChosen = true; });
  function applyStratifyDefault() {
    const list = $('stratify');
    if (!stratifyChosen || (list.value !== '' && [stratifyTarget, String(state.target)].includes(list.value))) {
      list.value = state.task === 'classification' ? String(state.target) : '';
      stratifyChosen = false;
    }
    stratifyTarget = String(state.target);
  }
  // The proposal leaves out dates and text that differs in almost every row.
  function skippedNote(target) {
    const names = state.types.filter((c) => c.skipped && c.index !== target).map((c) => c.name);
    if (!names.length) return '';
    const many = names.length > 1;
    return ' ' + (many ? names.slice(0, -1).join(', ') + ' and ' + names[names.length - 1] : names[0]) + (many ? ' have' : ' has') + ' dates or text that differs in almost every row, and the feature columns leave ' + (many ? 'them' : 'it') + ' out.';
  }
  $('target').addEventListener('change', () => {
    const idx = Number($('target').value);
    const c = state.types[idx];
    state.target = idx;
    state.predictors = state.types.filter((x) => x.index !== idx && !x.skipped).map((x) => x.index);
    Array.from($('predictors').options).forEach((o) => { o.selected = state.predictors.includes(Number(o.value)); o.disabled = Number(o.value) === idx; });
    const task = c.looks_categorical ? 'classification' : 'regression';
    $('targetHint').textContent = c.name + ' has ' + c.distinct + ' distinct values' + (c.missing ? ', ' + c.missing + ' missing' : '') + '. Proposed task: ' + task + '.' + skippedNote(idx);
    $('task').value = task;
    state.task = task;
    applyStratifyDefault();
    window.syncShownSettings?.();
    ensureModels().then(fillModels).catch((e) => { showError('The model list could not be read. ' + e.message); $('runBtn').disabled = true; });
  });
  $('predictors').addEventListener('change', () => {
    state.predictors = Array.from($('predictors').selectedOptions).map((o) => Number(o.value)).filter((i) => state.task === 'cluster' || i !== state.target);
  });
  // Clustering has no target, so the column proposed as the target is a feature column
  // that can be selected. A supervised task takes the column out of the features again.
  function syncTargetColumnForTask() {
    const cluster = state.task === 'cluster';
    Array.from($('predictors').options).forEach((o) => {
      if (Number(o.value) !== state.target) return;
      o.disabled = !cluster;
      o.selected = cluster;
    });
    state.predictors = Array.from($('predictors').selectedOptions).map((o) => Number(o.value)).filter((i) => cluster || i !== state.target);
  }
  $('task').addEventListener('change', () => { state.task = $('task').value; syncTargetColumnForTask(); applyStratifyDefault(); ensureModels().then(fillModels).catch((e) => showError('The model list could not be read. ' + e.message)); });

  // ---- step 3: model, hyperparameters, run
  async function ensureModels() { if (!state.models) state.models = await getJSON('/models'); }
  const GUIDED_DEFAULT = { classification: 'RF_classifier', regression: 'RF', cluster: 'kmeans' };
  function fillModels() {
    const sel = $('model'); sel.innerHTML = '';
    const list = (state.models && state.models[state.task]) || [];
    list.forEach((m) => { const o = document.createElement('option'); o.value = m.name; o.textContent = m.label; sel.appendChild(o); });
    const wanted = GUIDED_DEFAULT[state.task];
    if (list.some((m) => m.name === wanted)) sel.value = wanted;
    sel.dispatchEvent(new Event('change'));
    drawRail();
  }
  // A typed value is sent as the estimator expects it: a whole number, a decimal,
  // a boolean or None, and otherwise the text. Parameters whose default is None
  // (max_depth, random_state, n_jobs) take numbers this way; min_samples_leaf
  // keeps a fraction rather than being truncated to a whole number.
  function typedValue(v) {
    const t = String(v).trim();
    if (t === '') return undefined;
    if (/^-?\d+$/.test(t)) return parseInt(t, 10);
    if (/^-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(t)) return parseFloat(t);
    if (t === 'true' || t === 'false') return t === 'true';
    if (t.toLowerCase() === 'none') return null;
    return t;
  }
  // Trees split one feature at a time, and naive Bayes, discriminant analysis and plain least squares
  // give the same result at any scale. Every other model starts with the standard scaler.
  const NO_SCALING = /^(RF|ExtraTrees|gradient_boosting|GradientBoosting|HistGradientBoosting|AdaBoost|Bagging|DecisionTree|XGB|CatBoost|LightGBM|LGBM|TabICL|TabPFN|[A-Za-z]*NB|LDA|QDA|Linear|RANSAC|TheilSen|ARDRegression|BayesianRidge)(_|$)/;
  function proposeScaler() {
    const needed = !NO_SCALING.test(state.model || '');
    if (!state.scalerChosen) $('scaler').value = needed ? 'standard' : 'none';
    $('scalerNote').textContent = needed
      ? 'This model compares or penalizes features by their size. Scaling is on unless changed here.'
      : 'This model gives about the same result with and without scaling.';
  }
  $('scaler').addEventListener('change', () => { state.scalerChosen = true; });

  $('model').addEventListener('change', async () => {
    state.model = $('model').value; state.hyper = {}; state.passthrough = false;
    proposeScaler();
    $('runBtn').disabled = !state.model;
    const asked = state.model;
    try {
      const d = await getJSON('/model-defaults/' + encodeURIComponent(asked));
      if (asked !== state.model) return;   // a later choice has taken over; its own response fills the table
      const tb = $('hyperTable').querySelector('tbody'); tb.innerHTML = '';
      if (!d.editable) { $('hyperNote').textContent = d.note || ''; $('hyperTable').classList.add('hidden'); return; }
      state.passthrough = Boolean(d.passthrough);
      const lowAlpha = /^(Lasso|LassoLars|ElasticNet|Quantile)$/.test(asked);
      $('hyperNote').textContent = 'The defaults are those of scikit-learn.'
        + (lowAlpha ? ' Alpha starts lower, because the scikit-learn value of 1 reduces all coefficients to 0 on scaled data.' : '');
      d.params.forEach((p) => {
        const tr = document.createElement('tr');
        const id = 'hp_' + p.name;
        tr.innerHTML = '<th scope="row"><label for="' + id + '">' + esc(p.name) + '</label></th><td>' + esc(p.default === null ? 'None' : p.kind === 'float' && Number.isInteger(p.default) ? p.default.toFixed(1) : p.default) + '</td><td></td>';
        let input;
        if (p.kind === 'bool') { input = document.createElement('select'); ['', 'true', 'false'].forEach((v) => { const o = document.createElement('option'); o.value = v; o.textContent = v || '(default)'; input.appendChild(o); }); }
        else { input = document.createElement('input'); input.type = p.kind === 'int' || p.kind === 'float' ? 'number' : 'text'; if (p.kind !== 'bool') input.step = 'any'; }
        input.id = id; input.addEventListener('change', () => {
          const v = input.value;
          const typed = p.kind === 'bool' ? (v === '' ? undefined : v === 'true') : typedValue(v);
          if (typed === undefined) { delete state.hyper[p.name]; return; }
          state.hyper[p.name] = typed;
        });
        tr.lastElementChild.appendChild(input); tb.appendChild(tr);
        const text = PARAM_HELP[p.name] || ('Parameter ' + p.name + ' of ' + d.estimator + '; the default is shown.');
        const tipId = attachHelp(tr.firstElementChild, text, p.name, input);
        input.setAttribute('aria-describedby', tipId);
      });
      $('hyperTable').classList.remove('hidden');
    } catch (e) { $('hyperNote').textContent = 'Hyperparameters could not be read: ' + e.message; }
  });

  // A cleared number field is sent as null, so the route applies its default;
  // Number('') is 0, which read as seed 0, no decimal places, or zero folds.
  function numOrNull(v) { return String(v).trim() === '' ? null : Number(v); }
  function buildRequest() {
    const full = document.body.dataset.mode === 'full';
    const missing = full ? $('dropMissing').value : 'none';
    const zeros = full ? $('zeroHandle').value : 'none';
    // Text predictors go to the transformer, which one-hot encodes them; without
    // this the pipelines keep numeric columns only and drop text ones silently.
    const textCols = state.predictors.filter((i) => { const t = state.types.find((c) => c.index === i); return t && !t.numeric; });
    // Guided stratifies a classification by its target. Full uses the list, which only a random split has.
    const inFull = $('splitMethod').value === 'random' ? $('stratify').value : '';
    const stratify = full ? inFull : (state.task === 'classification' ? String(state.target) : '');
    // Clustering has no target. A choice made before for another task is off the page, so it stays out of the run.
    const scored = state.task !== 'cluster';
    const selection = full && scored ? $('featureSelection').value : 'none';
    const req = {
      indicators: state.predictors, predictors: state.task === 'cluster' ? [] : [state.target], models: state.model,
      // The pass-through classifiers read the typed values through their trainers;
      // every model also takes them by scikit-learn name, set on the built estimator.
      hyperparameters: full && state.passthrough ? state.hyper : {}, nonreq: full && state.passthrough && Object.keys(state.hyper).length > 0,
      estimatorParams: full ? state.hyper : {},
      targetTransform: full && state.task === 'regression' ? $('targetTransform').value : 'none',
      scaler: $('scaler').value, numberCodes: $('numberCodes').value, units: '', sigfig: full ? numOrNull($('sigfig').value) : 3,
      seedValue: full ? numOrNull($('seed').value) : 33, testSize: full ? String($('testSize').value) : '0.20',
      stratifyBool: stratify !== '',
      dropMissing: 'indicatorAndTarget', imputeStrategy: missing === 'none' ? 'none' : missing,
      dropZero: zeros === 'none' ? 'none' : 'indicatorAndTarget', zeroHandle: zeros === 'none' ? 'none' : (zeros === 'drop' ? 'drop' : zeros),
      quantileBinDict: { quantile: 0, bin: 0, binsLabel: '' }, useTransformer: textCols.length ? 'Yes' : 'No', transformerCols: textCols,
      filename: ($('file').files[0] || {}).name || 'upload', modelingMode: full ? 'advanced' : 'simple',
      crossValidationType: full && scored ? $('cvType').value : 'None', crossValidationFolds: full ? numOrNull($('cvFolds').value) : 5,
      hyperparameterSearch: full && scored ? $('search').value : 'none',
      featureSelectionMethod: selection, featureSelectionK: ['SelectKBest', 'RFE'].includes(selection) ? numOrNull($('featureK').value) ?? 5 : null,
      outlierMethod: full ? $('outlierMethod').value : 'none', outlierAction: 'remove',
      splitMethod: full ? $('splitMethod').value : 'random', splitColumn: full && $('splitColumn').value !== '' ? Number($('splitColumn').value) : '',
    };
    if (req.stratifyBool) req.stratifyColumn = Number(stratify);
    return req;
  }
  $('runBtn').addEventListener('click', async () => {
    clearError();
    if (!state.model) { showError('Choose a model first.'); return; }
    $('runBtn').disabled = true;
    $('progressBox').classList.remove('hidden'); $('progress').value = 0; $('progressText').textContent = 'Starting.';
    try {
      // The preprocess route wants a stratify column that is not the target; the
      // first predictor stands in, and the run only stratifies when asked to.
      await postJSON('/preprocess', { indicators: state.predictors, predictors: state.task === 'cluster' ? [] : [state.target], stratify: state.predictors[0] });
      let j;
      try { j = await postJSON('/process', buildRequest()); } catch (first) {
        if (first.tableChanged) throw first;
        // A run left by a reload of the page holds the session. The run is stopped and the request is sent once more.
        const stop = await postJSON('/stop-run', {}).catch(() => ({}));
        if (!stop.stopped) throw first;
        j = await postJSON('/process', buildRequest());
      }
      if (j.status === 'queued') $('progressText').textContent = j.message || 'Queued.';
      listen(j.session_id);
    } catch (e) {
      showError('The run did not start. ' + e.message);
      $('runBtn').disabled = false;
      if (e.stoppedRun) replaceErrorWhenASlotIsFree();
    }
  });
  // A run was refused because a stopped run had not ended. When it has ended, say so.
  function replaceErrorWhenASlotIsFree() {
    const shown = $('errors').textContent;
    const ask = async () => {
      if ($('errors').textContent !== shown) return;
      const answer = await getJSON('/run-slot').catch(() => ({}));
      if ($('errors').textContent !== shown) return;
      if (answer.free) $('errors').textContent = 'The stopped run has ended, and a new run can start now.';
      else setTimeout(ask, 3000);
    };
    setTimeout(ask, 3000);
  }
  let runStream = null;
  function stopRunOnLeave() {
    if (!runStream) return;
    // A beacon is sent even while the page unloads. A beacon has no headers, so the token goes in the form.
    const form = new FormData();
    form.append('csrf_token', csrfHeaders()['X-DiGiTerra-CSRF'] || '');
    navigator.sendBeacon(API + '/stop-run', form);
    runStream.close();
    runStream = null;
  }
  window.addEventListener('pagehide', stopRunOnLeave);
  // A click on a download link starts a navigation that does not leave the page, so the
  // run goes on. Any other navigation away from the page (reload, Back, another address) ends the run.
  let lastDownloadClickGuided = 0;
  document.addEventListener('click', (event) => {
      const link = event.target && event.target.closest ? event.target.closest('a[href]') : null;
      if (!link) return;
      if (link.hasAttribute('download') || /\/(download|export-bundle|user-visualizations)(\/|\?|$)/.test(link.getAttribute('href'))) {
          lastDownloadClickGuided = Date.now();
      }
  }, true);
  window.addEventListener('beforeunload', () => {
      if (Date.now() - lastDownloadClickGuided > 3000) stopRunOnLeave();
  });
  function listen(sid, failures = 0) {
    const es = new EventSource(API + '/progress/' + sid);
    runStream = es;
    let finished = false;
    let dropped = failures;
    es.onmessage = (ev) => {
      dropped = 0;
      let d;
      try { d = JSON.parse(ev.data); } catch (e) { es.close(); showError('The progress stream sent something that is not JSON: ' + e.message); $('runBtn').disabled = false; return; }
      if (d.error) { finished = true; runStream = null; es.close(); showError(d.error); $('runBtn').disabled = false; return; }
      if (d.type === 'result') {
        finished = true; runStream = null; es.close();
        try { showResult(d.data); } catch (e) { showError('The result could not be shown: ' + e.message); $('runBtn').disabled = false; }
        return;
      }
      const pct = Math.round(d.overall_progress || 0);
      $('progress').value = pct;
      const stage = d.current_stage || d.stage || '';
      const msg = d.message || (d.stages && stage && d.stages[stage] && d.stages[stage].message) || '';
      const inStep = Math.floor(d.seconds_in_step || 0);
      const stepTime = inStep >= 10 && pct < 100
        ? ' This step has run for ' + (inStep >= 60 ? Math.floor(inStep / 60) + 'm ' : '') + (inStep % 60) + 's.'
        : '';
      $('progressText').textContent = pct + '%' + (stage ? ', ' + stage.replace(/_/g, ' ') : '') + (msg ? ': ' + msg : '') + stepTime;
    };
    es.onerror = () => {
      es.close();
      if (finished || runStream !== es) return;
      // The server ends a stream after a time limit and the run goes on, so the page
      // connects again. After several failures in a row the page says so.
      dropped += 1;
      if (dropped < 8) { setTimeout(() => { if (runStream === es) listen(sid, dropped); }, 2000); return; }
      runStream = null;
      showError('The progress stream stopped. The run may still be going on the server. Reload the page and run again if no result appears.');
      $('runBtn').disabled = false;
    };
  }

  // ---- step 4: result
  const METRIC_LABELS = {
    valscore: 'Test R²', valrmse: 'Test RMSE', valmae: 'Test MAE', trainscore: 'Train R²', trainrmse: 'Train RMSE', trainmae: 'Train MAE',
    accuracy: 'Accuracy', precision: 'Precision (weighted)', recall: 'Recall (weighted)', f1score: 'F1 (weighted)',
    test_silhouette: 'Test silhouette', train_silhouette: 'Train silhouette', test_davies_bouldin: 'Test Davies-Bouldin', test_calinski_harabasz: 'Test Calinski-Harabasz',
  };
  const METRIC_HELP = {
    valscore: 'R² on the test rows: 1 is a perfect fit, 0 is no better than the mean, negative is worse than the mean.',
    valrmse: 'Root mean squared error on the test rows, in the units of the target.',
    valmae: 'Mean absolute error on the test rows, in the units of the target.',
    trainscore: 'R² on the training rows. Much higher than the test value means the model fits the training rows too closely.',
    trainrmse: 'Root mean squared error on the training rows.', trainmae: 'Mean absolute error on the training rows.',
    accuracy: 'Share of test rows whose class was predicted correctly.',
    precision: 'Of the rows predicted as each class, the share that were that class, averaged by class size.',
    recall: 'Of the rows of each class, the share that were found, averaged by class size.',
    f1score: 'The harmonic mean of precision and recall, averaged by class size.',
    test_silhouette: 'How well separated the clusters are, from −1 to 1. Higher is better.',
    train_silhouette: 'Silhouette on the training rows.',
    test_davies_bouldin: 'Ratio of within-cluster spread to between-cluster distance. Lower is better.',
    test_calinski_harabasz: 'Ratio of between-cluster to within-cluster dispersion. Higher is better.',
  };
  function showResult(res) {
    runOfPage = res.run_id || '';
    $('runBtn').disabled = false;
    const out = [];
    const rows = Object.keys(METRIC_LABELS).filter((k) => res[k] !== undefined && res[k] !== null && res[k] !== 'N/A');
    if (rows.length) {
      out.push('<table><caption>Metrics</caption><thead><tr><th scope="col">Metric</th><th scope="col" class="num">Value</th></tr></thead><tbody>');
      rows.forEach((k) => out.push('<tr><th scope="row" data-metric="' + k + '">' + METRIC_LABELS[k] + '</th><td class="num">' + esc(minusSign(res[k])) + '</td></tr>'));
      out.push('</tbody></table>');
    }
    if (res.train_n !== undefined) out.push('<p>' + esc(res.train_n) + ' training rows, ' + esc(res.test_n) + ' test rows.' + (res.split_note ? ' ' + named(res.split_note) : '') + '</p>');
    if (res.target_transform === 'log10') out.push('<p>The model fitted the base 10 logarithm of the target, and the metrics and figures are in the units of the data.</p>');
    if (res.detection_limits_note) out.push('<p>' + named(res.detection_limits_note) + '</p>');
    if (res.number_codes_note) out.push('<p>' + named(res.number_codes_note) + '</p>');
    if (res.baseline) {
      const b = res.baseline;
      out.push('<p>' + esc(b.description || 'The baseline') + ' scores ' + esc(b.metric || '') + ' ' + esc(minusSign(b.baseline_value)) + ' on the test set, and the model scores ' + esc(minusSign(b.model_value)) + '. ' + (b.model_beats_baseline ? 'The model scores higher than the baseline.' : esc(b.verdict || 'The model does not score higher than the baseline.')) + '</p>');
    }
    if (res.score_ranges && res.score_ranges.text) out.push('<p>' + esc(res.score_ranges.text) + '</p>');
    if (res.test_rows_file) out.push('<p><a href="' + API + '/download/' + encodeURIComponent(res.test_rows_file) + runQuery() + '" download>Download all test rows with measured and predicted values (CSV)</a></p>');
    const dc = res.data_checks;
    if (dc) {
      const blocking = dc.blocking || [], warnings = dc.warnings || [], notes = dc.notes || [];
      const line = (kind) => (c) => '<tr class="' + kind + '"><th scope="row">' + esc(c.title || (kind === 'block' ? 'Blocking' : 'Warning')) + '</th><td>' + named(c.message) + '</td></tr>';
      const lines = [...blocking.map(line('block')), ...warnings.map(line('warn')), ...notes.map(line('note'))];
      const found = blocking.length + warnings.length;
      const count = 'Data warnings (' + found + ')' + (notes.length ? ', notes (' + notes.length + ')' : '');
      out.push(lines.length
        ? '<details class="data-warnings-region' + (found ? '' : ' notes') + '"' + (blocking.length ? ' open' : '') + '><summary>' + count + '</summary><table class="data-warnings"><tbody>' + lines.join('') + '</tbody></table></details>'
        : '<p>Data warnings: none for ' + esc(dc.n_rows) + ' rows and ' + esc(dc.n_features) + ' features.</p>');
    }
    if (res.model_params) {
      out.push('<details><summary>Estimator parameters as fitted</summary><table><thead><tr><th scope="col">Parameter</th><th scope="col">Value</th></tr></thead><tbody>');
      Object.keys(res.model_params).forEach((k) => out.push('<tr><th scope="row">' + esc(k) + '</th><td>' + esc(res.model_params[k] === null ? 'None' : res.model_params[k]) + '</td></tr>'));
      out.push('</tbody></table></details>');
    }
    out.push('<p><a href="' + API + '/export-bundle' + runQuery() + '">Download the run record and model (bundle)</a>' + (res.model_card_url ? ' &middot; <a href="' + API + esc(res.model_card_url) + runQuery() + '" target="_blank" rel="noopener">Model card</a>' : '') + '</p>');
    out.push('<p><a href="' + API + '/download/results.zip' + runQuery() + (runOfPage ? '&results=1' : '') + '">Download results so far (ZIP)</a>. Includes the most recent settings and results, not everything explored.</p>');
    $('result').innerHTML = out.join('');
    $('result').querySelectorAll('th[data-metric]').forEach((th) => attachHelp(th, METRIC_HELP[th.dataset.metric], th.textContent.trim()));
    $('resultRaw').textContent = JSON.stringify(res, null, 1);
    $('predictFile').disabled = false; $('predictBtn').disabled = false;
    openStep(4); showStep(4, true);
  }

  // ---- downloads in the desktop app
  // The desktop window does not tell the page how a download ended, so a file is saved with
  // the Save dialog of the app, which answers whether the file was saved.
  async function saveInTheApp(href) {
    const url = new URL(href, location.origin);
    let name = decodeURIComponent(url.pathname.replace(/^.*\//, ''));
    let as = url.searchParams.get('download_name') || name;
    if (name === 'export-bundle' || name === 'results.zip') {
      // The server writes the file into the session folder when the link is opened.
      const r = await fetch(href);
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        return { saved: false, message: body.error || 'The file could not be written.' };
      }
      const sent = /filename="?([^";]+)/.exec(r.headers.get('Content-Disposition') || '');
      if (name === 'export-bundle') name = 'model_bundle.zip';
      as = sent ? sent[1] : name;
    }
    return window.pywebview.api.save_file(name, as, { run: url.searchParams.get('run') || '' });
  }
  // The sentence of the server for a file that it does not give, or '' when it gives the file.
  async function refusalOfFile(href) {
    const asked = await fetch(href, { method: 'HEAD' }).catch(() => ({ ok: true }));
    if (asked.ok) return '';
    const r = await fetch(href);
    if (r.ok) return '';
    const body = await r.json().catch(() => ({}));
    return body.error || 'DiGiTerra could not give the file.';
  }
  // In a browser a link to a refused file would replace the page with the answer of the server.
  let linkIsChecked = false;
  document.addEventListener('click', (event) => {
    const api = window.pywebview && window.pywebview.api;
    if (linkIsChecked || (api && api.save_file) || event.button || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const link = event.target.closest ? event.target.closest('a[href]') : null;
    if (!link || !/\/(download\/[^/]+|export-bundle)$/.test(link.getAttribute('href').split('?')[0])) return;
    event.preventDefault();
    clearError();
    refusalOfFile(link.getAttribute('href')).then((refusal) => {
      if (refusal) { showError(refusal); return; }
      linkIsChecked = true;
      try { link.click(); } finally { linkIsChecked = false; }
    });
  });
  document.addEventListener('click', (event) => {
    const api = window.pywebview && window.pywebview.api;
    const link = event.target.closest ? event.target.closest('a[href]') : null;
    if (!api || !api.save_file || !link) return;
    const href = link.getAttribute('href');
    if (!/\/(download\/[^/]+|export-bundle)$/.test(href.split('?')[0])) return;
    event.preventDefault();
    clearError();
    refusalOfFile(href).then((refusal) => (refusal ? { message: refusal } : saveInTheApp(href)))
      .then((answer) => {
        if (answer.message) showError(answer.message);
        else if (!answer.saved && !answer.cancelled) throw new Error('no answer');
      })
      .catch((error) => {
        console.error('Error saving the file:', error);
        showError('DiGiTerra could not save the file. Select another folder and save again.');
      });
  });

  // ---- predict
  $('predictForm').addEventListener('submit', async (ev) => {
    ev.preventDefault(); clearError();
    const f = $('predictFile').files[0];
    if (!f) { showError('Choose a file to predict on.'); return; }
    const fd = new FormData(); fd.append('predictFile', f); fd.append('preprocessMode', 'none');
    $('predictStatus').textContent = 'Predicting.'; $('predictNotes').textContent = '';
    try {
      const r = await fetch(API + '/predict', { method: 'POST', headers: Object.assign(csrfHeaders(), runOfPage ? { 'X-DiGiTerra-Run': runOfPage } : {}), body: fd });
      const j = await r.json();
      if (!r.ok || j.error) throw new Error(j.error || ('HTTP ' + r.status));
      const a = j.applicability_summary || {};
      $('predictStatus').innerHTML = 'Predictions written for ' + esc(a.rows !== undefined ? a.rows : '') + ' rows' + (a.out_of_range ? ', ' + esc(a.out_of_range) + ' outside the training range' : '') + '. <a href="' + API + '/download/' + (/^predictions_[0-9a-f]{16}\.csv$/.test(j.results_file || '') ? j.results_file : 'predictions.csv') + '?download_name=predictions.csv">Download predictions.csv</a>';
      const notes = [j.detection_limits_note, j.past_values_note, j.outlier_capping_note].concat(j.prediction_notes || []).filter(Boolean);
      $('predictNotes').innerHTML = notes.map((note) => '<p>' + named(note) + '</p>').join('');
    } catch (e) { showError('Prediction failed. ' + e.message); $('predictStatus').textContent = ''; }
  });

  showStep(1, false);
})();
