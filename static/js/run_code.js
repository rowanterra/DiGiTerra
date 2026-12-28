// --- Code of the run ---------------------------------------------------------
// A region at the end of the results that the user opens to read the Python code
// of the run. The server writes the code from the settings of the run (/run-code).
// When a setting of the run has no code, the region lists the setting instead.

const RUN_CODE_FILE = 'run_code.py';
const COPY_CODE_LABEL = 'Copy All Code';

function runCodeCopy(text, button) {
    const done = (ok) => {
        button.focus();
        button.textContent = ok ? 'Copied' : 'Code selected: press Ctrl+C or Cmd+C';
        announceToScreenReader(ok ? 'The code is copied.' : 'The code is selected. Press Control C or Command C.');
        // The page could not write to the clipboard, so the code is selected for the copy keys.
        if (!ok) runCodeSelect(button);
        window.setTimeout(() => { button.textContent = COPY_CODE_LABEL; }, ok ? 2500 : 8000);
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

function runCodeSelect(button) {
    const holder = button.closest('.run-code-holder');
    const code = holder && holder.querySelector('.run-code-text');
    if (!code) return;
    holder.querySelector('.run-code-region').open = true;
    window.getSelection().selectAllChildren(code);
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
            ' The code export does not cover:'));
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
    intro.textContent = 'Python code for this run, with pandas and scikit-learn. With the same file and package versions, the code reproduces the test scores above.';
    body.appendChild(intro);

    const actions = document.createElement('div');
    actions.className = 'run-code-actions';
    const downloadName = `run_code_${formatDateTimeForFilename()}.py`;
    const link = document.createElement('a');
    link.href = `${withApiRoot('/download/' + RUN_CODE_FILE)}?download_name=${encodeURIComponent(downloadName)}${resultQuery()}`;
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

/* The button is on the title line of the region, so the code can be copied while the region is closed. */
function runCodeCopyButton(text) {
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'export-button run-code-copy';
    copy.textContent = COPY_CODE_LABEL;
    copy.addEventListener('click', () => runCodeCopy(text, copy));
    return copy;
}

/* eslint-disable-next-line no-unused-vars */
function showRunCode() {
    const panels = ['', 'Advanced', 'AutoML'].flatMap(
        (mode) => ['NumericResultDiv', 'ClusterResultDiv', 'ClassifierResultDiv'].map((name) => mode + name));
    const panel = panels.map((id) => document.getElementById(id))
        .find((el) => el && !el.classList.contains('hidden') && !el.closest('.hidden'));
    document.querySelectorAll('.run-code-holder').forEach((old) => old.remove());
    if (!panel) return;
    // The closed region is on the page as soon as the results are, so the text of the results
    // does not change when the code arrives.
    const holder = document.createElement('div');
    holder.className = 'run-code-holder';
    const shell = document.createElement('details');
    shell.className = 'run-code-region';
    const title = document.createElement('summary');
    title.textContent = 'Code for this run';
    shell.appendChild(title);
    holder.appendChild(shell);
    // The button that leads to Inference stays the last item of the results.
    const forward = panel.querySelector('.results-forward');
    if (forward) panel.insertBefore(holder, forward);
    else panel.appendChild(holder);
    fetch(withApiRoot('/run-code'), { credentials: 'same-origin', headers: runHeader(runsOfPage.results) })
        .then((response) => (response.ok ? response.json() : null))
        .then((data) => {
            if (!document.body.contains(shell)) return;
            if (!data) { holder.remove(); return; }
            const region = runCodeRegion(data);
            region.open = shell.open;
            shell.replaceWith(region);
            if (data.available) holder.prepend(runCodeCopyButton(data.code));
        })
        .catch((error) => {
            holder.remove();
            console.error('Run code not loaded:', error);
        });
}
