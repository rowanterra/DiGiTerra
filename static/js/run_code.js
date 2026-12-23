// --- Code of the run ---------------------------------------------------------
// A region at the end of the results that the user opens to read the Python code
// of the run. The server writes the code from the settings of the run (/run-code).
// When a setting of the run has no code, the region lists the setting instead.

const RUN_CODE_FILE = 'run_code.py';

function runCodeCopy(text, button) {
    const done = (ok) => {
        button.textContent = ok ? 'Copied' : 'Copy did not work';
        window.setTimeout(() => { button.textContent = 'Copy code'; }, 2500);
    };
    const fallback = () => {
        const area = document.createElement('textarea');
        area.value = text;
        area.setAttribute('readonly', '');
        area.style.position = 'fixed';
        area.style.opacity = '0';
        document.body.appendChild(area);
        area.select();
        let ok = false;
        try { ok = document.execCommand('copy'); } catch (error) { ok = false; }
        area.remove();
        done(ok);
    };
    try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(text).then(() => done(true), fallback);
            return;
        }
    } catch (error) { /* the fallback below copies the text */ }
    fallback();
}

function runCodeRegion(data) {
    const region = document.createElement('details');
    region.className = 'run-code-region';
    const summary = document.createElement('summary');
    summary.textContent = 'Code for this run';
    region.appendChild(summary);
    const body = document.createElement('div');
    body.className = 'run-code-body';
    region.appendChild(body);

    const source = document.createElement('a');
    source.href = data.source_url;
    source.target = '_blank';
    source.rel = 'noopener';
    source.className = 'run-code-source';
    source.textContent = 'DiGiTerra source for these steps on GitHub';

    if (!data.available) {
        const note = document.createElement('div');
        note.className = 'run-code-none';
        const lead = document.createElement('strong');
        lead.textContent = 'No code is shown for this run.';
        note.appendChild(lead);
        note.appendChild(document.createTextNode(
            ' Code is shown only for settings whose code gives the scores of DiGiTerra in a test. These settings of the run have no such code yet.'));
        const list = document.createElement('ul');
        (data.reasons || []).forEach((reason) => {
            const item = document.createElement('li');
            item.textContent = reason;
            list.appendChild(item);
        });
        note.appendChild(list);
        body.appendChild(note);
        const where = document.createElement('p');
        where.textContent = 'The Model Card lists the settings of the run.';
        body.appendChild(where);
        body.appendChild(source);
        return region;
    }

    const intro = document.createElement('p');
    intro.textContent = 'Python code for the steps of this run, with the settings of this run. The code uses pandas and scikit-learn. The same file gives the same scores as the tables above when the package versions are the same.';
    body.appendChild(intro);

    const actions = document.createElement('div');
    actions.className = 'run-code-actions';
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'export-button';
    copy.textContent = 'Copy code';
    copy.addEventListener('click', () => runCodeCopy(data.code, copy));
    actions.appendChild(copy);
    const downloadName = `run_code_${formatDateTimeForFilename()}.py`;
    const link = document.createElement('a');
    link.href = `${withApiRoot('/download/' + RUN_CODE_FILE)}?download_name=${encodeURIComponent(downloadName)}`;
    link.addEventListener('click', (event) => {
        if (!downloadFile(RUN_CODE_FILE, downloadName)) event.preventDefault();
    });
    const save = document.createElement('button');
    save.type = 'button';
    save.className = 'export-button';
    save.textContent = 'Download Code (.py)';
    link.appendChild(save);
    actions.appendChild(link);
    actions.appendChild(source);
    body.appendChild(actions);

    const pre = document.createElement('pre');
    pre.className = 'run-code-text';
    pre.tabIndex = 0;
    pre.setAttribute('aria-label', 'Python code of the run');
    const code = document.createElement('code');
    data.code.replace(/\n$/, '').split('\n').forEach((text) => {
        const line = document.createElement('span');
        line.className = text.startsWith('#') ? 'run-code-line run-code-comment' : 'run-code-line';
        line.textContent = text + '\n';
        code.appendChild(line);
    });
    pre.appendChild(code);
    body.appendChild(pre);

    const scope = document.createElement('dl');
    scope.className = 'run-code-scope';
    [['In the code', data.included], ['Not in the code', data.not_included]].forEach(([term, text]) => {
        const dt = document.createElement('dt');
        dt.textContent = term;
        const dd = document.createElement('dd');
        dd.textContent = text;
        scope.appendChild(dt);
        scope.appendChild(dd);
    });
    body.appendChild(scope);
    return region;
}

/* eslint-disable-next-line no-unused-vars */
function showRunCode() {
    const panels = ['', 'Advanced', 'AutoML'].flatMap(
        (mode) => ['NumericResultDiv', 'ClusterResultDiv', 'ClassifierResultDiv'].map((name) => mode + name));
    const panel = panels.map((id) => document.getElementById(id))
        .find((el) => el && !el.classList.contains('hidden') && !el.closest('.hidden'));
    document.querySelectorAll('.run-code-region').forEach((old) => old.remove());
    if (!panel) return;
    // The closed region is on the page as soon as the results are, so the text of the results
    // does not change when the code arrives.
    const shell = document.createElement('details');
    shell.className = 'run-code-region';
    const title = document.createElement('summary');
    title.textContent = 'Code for this run';
    shell.appendChild(title);
    // The button that leads to Inference stays the last item of the results.
    const forward = panel.querySelector('.results-forward');
    if (forward) panel.insertBefore(shell, forward);
    else panel.appendChild(shell);
    fetch(withApiRoot('/run-code'), { credentials: 'same-origin' })
        .then((response) => (response.ok ? response.json() : null))
        .then((data) => {
            if (!document.body.contains(shell)) return;
            if (!data) { shell.remove(); return; }
            const region = runCodeRegion(data);
            region.open = shell.open;
            shell.replaceWith(region);
        })
        .catch((error) => {
            shell.remove();
            console.error('Run code not loaded:', error);
        });
}
