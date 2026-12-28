// --- Join a second file ----------------------------------------------------------
// A card on Data Exploration. The user selects a second file and the matching
// columns. The server counts the rows that match (/join/check), and the page shows
// the counts before the join. Join the Files sends the same file and columns to
// /join/apply, and the joined table then is the table of the session.

const JOIN_ACCEPTED = ['.csv', '.tsv', '.txt', '.xlsx', '.xlsm', '.parquet'];
const JOIN_MAX_PAIRS = 5;
let joinColumns = { first: [], second: [] };
let joinLastCheck = null;
let joinRequest = 0;

function joinEl(id) { return document.getElementById(id); }

function joinFile() {
    const input = joinEl('joinFile');
    return input && input.files && input.files.length ? input.files[0] : null;
}

function joinShowError(message) {
    const box = joinEl('joinError');
    if (!box) return;
    box.textContent = message || '';
    box.classList.toggle('hidden', !message);
}

function joinOption(select, value, label) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = label;
    select.appendChild(option);
}

function joinPairRow(first, second) {
    const row = document.createElement('div');
    row.className = 'join-pair';
    const number = joinEl('joinPairs').children.length + 1;
    [['first', joinColumns.first, first, 'first file'], ['second', joinColumns.second, second, 'second file']]
        .forEach(([side, names, chosen, words], index) => {
            const select = document.createElement('select');
            select.className = `join-column join-column-${side}`;
            select.setAttribute('aria-label', `Matching column ${number} of the ${words}`);
            joinOption(select, '', `-- Column of the ${words} --`);
            names.forEach((name) => joinOption(select, name, name));
            select.value = names.includes(chosen) ? chosen : '';
            select.addEventListener('change', joinRunCheck);
            row.appendChild(select);
            if (index === 0) {
                const equals = document.createElement('span');
                equals.className = 'join-equals';
                equals.textContent = '=';
                row.appendChild(equals);
            }
        });
    if (number > 1) {
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'join-remove';
        remove.textContent = 'Remove';
        remove.setAttribute('aria-label', `Remove matching column ${number}`);
        remove.addEventListener('click', () => { row.remove(); joinRunCheck(); });
        row.appendChild(remove);
    }
    joinEl('joinPairs').appendChild(row);
}

/** The selected pairs. null when a row has one column selected and the other empty. */
function joinSelectedPairs() {
    const first = [];
    const second = [];
    let complete = true;
    joinEl('joinPairs').querySelectorAll('.join-pair').forEach((row) => {
        const a = row.querySelector('.join-column-first').value;
        const b = row.querySelector('.join-column-second').value;
        if (!a && !b) return;
        if (!a || !b) { complete = false; return; }
        first.push(a);
        second.push(b);
    });
    return complete && first.length ? { first, second } : null;
}

function joinFormData(pairs) {
    const form = new FormData();
    form.append('file', joinFile());
    if (pairs) {
        form.append('firstColumns', JSON.stringify(pairs.first));
        form.append('secondColumns', JSON.stringify(pairs.second));
    }
    if (joinEl('joinIgnoreCase').checked) form.append('ignoreCase', 'true');
    return form;
}

async function joinPost(route, form) {
    const response = await fetch(withApiRoot(route), { method: 'POST', body: form });
    let data = null;
    try { data = await response.json(); } catch (error) { data = null; }
    if (!response.ok) {
        throw new Error((data && data.error) || `The server returned ${response.status}.`);
    }
    return data;
}

/** Rows of the joined table for the selected settings. */
function joinRowCount(check) {
    const keep = joinEl('joinKeep').value;
    const every = check.rows_multiply && joinEl('joinRepeated').value === 'all';
    return (every ? check.rows_if_all_repeats : check.rows_if_one_row_per_value)[keep];
}

function joinRenderCheck() {
    const box = joinEl('joinCheck');
    const check = joinLastCheck;
    const repeatedDiv = joinEl('joinRepeatedDiv');
    const apply = joinEl('joinApply');
    box.innerHTML = '';
    if (!check) {
        repeatedDiv.classList.add('hidden');
        apply.disabled = true;
        return;
    }
    repeatedDiv.classList.toggle('hidden', !check.rows_multiply);
    const ruleMissing = check.rows_multiply && !joinEl('joinRepeated').value;
    const number = (value) => Number(value).toLocaleString();
    const rows = [
        ['First file rows with a match', `${number(check.first_rows_matched)} of ${number(check.first_rows)}`],
        ['Second file rows with a match', `${number(check.second_rows - check.second_rows_unmatched - check.second_rows_blank)} of ${number(check.second_rows)}`],
        ['Columns added', number(check.added_columns.length)],
        ['Rows of the joined table', ruleMissing ? 'Select a rule for repeated values' : number(joinRowCount(check))],
    ];
    if (check.rows_multiply) rows.splice(2, 0, ['Values repeated in the second file', number(check.multiplying_values)]);
    const table = document.createElement('table');
    table.className = 'column-summary-table join-check-table';
    const body = document.createElement('tbody');
    rows.forEach(([label, value]) => {
        const tr = document.createElement('tr');
        const th = document.createElement('th');
        th.scope = 'row';
        th.textContent = label;
        const td = document.createElement('td');
        td.textContent = value;
        tr.appendChild(th);
        tr.appendChild(td);
        body.appendChild(tr);
    });
    table.appendChild(body);
    box.appendChild(table);
    // The first sentence repeats the second row of the table.
    const notes = (check.messages || []).slice(1).filter((text) => String(text || '').trim());
    const renamed = Object.entries(check.renamed_columns || {});
    if (renamed.length) {
        const shown = renamed.slice(0, 5).map(([from, to]) => `${from} is added as ${to}`).join(', ');
        notes.push(`Column names in both files: ${shown}${renamed.length > 5 ? ', and more' : ''}.`);
    }
    if (notes.length) {
        const list = document.createElement('ul');
        list.className = 'join-notes';
        notes.forEach((text) => {
            const item = document.createElement('li');
            item.textContent = text;
            list.appendChild(item);
        });
        // The table has the counts. The sentences name example values and renamed columns, in a
        // region that is open only when no row matches.
        const details = document.createElement('details');
        details.className = 'app-details join-match-details';
        details.open = !check.first_rows_matched;
        const summary = document.createElement('summary');
        summary.textContent = 'Details of the match';
        details.appendChild(summary);
        details.appendChild(list);
        box.appendChild(details);
    }
    apply.disabled = !check.first_rows_matched || ruleMissing;
}

async function joinRunCheck() {
    joinShowError('');
    const file = joinFile();
    if (!file) return;
    const pairs = joinSelectedPairs();
    const settings = joinEl('joinSettings');
    const known = !settings.classList.contains('hidden');
    if (known && !pairs) {
        joinLastCheck = null;
        joinRenderCheck();
        return;
    }
    const request = ++joinRequest;
    try {
        const data = await joinPost('/join/check', joinFormData(known ? pairs : null));
        if (request !== joinRequest) return;
        if (!known) {
            joinColumns = { first: data.first_columns || [], second: data.second_columns || [] };
            joinEl('joinPairs').innerHTML = '';
            const suggested = data.suggested || [];
            joinPairRow(suggested[0] || '', suggested[1] || '');
            joinEl('joinRepeated').value = '';
            settings.classList.remove('hidden');
        }
        joinLastCheck = data.check || null;
        joinRenderCheck();
    } catch (error) {
        if (request !== joinRequest) return;
        joinLastCheck = null;
        joinRenderCheck();
        joinShowError(error.message || 'The check of the join failed.');
    }
}

function joinResetForm() {
    joinRequest += 1;
    joinLastCheck = null;
    const input = joinEl('joinFile');
    if (input) input.value = '';
    joinEl('joinSettings').classList.add('hidden');
    joinEl('joinPairs').innerHTML = '';
    joinEl('joinIgnoreCase').checked = false;
    joinEl('joinKeep').value = 'all';
    joinEl('joinRepeated').value = '';
    joinEl('joinCheck').innerHTML = '';
    joinShowError('');
}

async function joinApply() {
    const pairs = joinSelectedPairs();
    if (!joinFile() || !pairs) return;
    const apply = joinEl('joinApply');
    const form = joinFormData(pairs);
    form.append('keep', joinEl('joinKeep').value);
    form.append('repeated', joinEl('joinRepeated').value || 'stop');
    apply.disabled = true;
    joinShowError('');
    try {
        const data = await joinPost('/join/apply', form);
        uploadedJoinedFiles.push(data.second_filename || 'second file');
        joinResetForm();
        // The charts and tables of Data Exploration describe the table before the join.
        ['explorationOutput', 'dataExploration'].forEach((id) => {
            const el = joinEl(id);
            if (el) el.innerHTML = '';
        });
        applyUploadedTable(data, uploadedFileName);
        if (data.past_values_removed && typeof resetPastValues === 'function') {
            // The join removed the past-value columns, so the page state of those columns ends.
            resetPastValues();
            const pastResult = document.getElementById('pastValuesResult');
            if (pastResult) pastResult.textContent = data.past_values_removed_note || '';
        }
        const done = joinEl('joinDone');
        // The notes on the cells of the second file follow the sentence of the join.
        done.textContent = [data.join_note || 'The files are joined.', ...(data.warnings || [])].join(' ');
        done.classList.remove('hidden');
        joinEl('advancedToolsDetails').open = true;
        keepFileMarks(data);
        joinShowDownload(data.table_file);
    } catch (error) {
        joinShowError(error.message || 'The join failed.');
        joinRenderCheck();
    }
}

/** The button that saves the joined table. No file name, no button. */
function joinShowDownload(fileName) {
    const box = joinEl('joinDownload');
    box.innerHTML = '';
    box.classList.toggle('hidden', !fileName);
    if (!fileName) return;
    const downloadName = `joined_table_${formatDateTimeForFilename()}.csv`;
    const link = document.createElement('a');
    link.href = `${withApiRoot('/download/' + fileName)}?download_name=${encodeURIComponent(downloadName)}${fileQuery(fileName)}`;
    link.addEventListener('click', (event) => {
        if (!downloadFile(fileName, downloadName)) event.preventDefault();
    });
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'export-button';
    button.textContent = 'Joined Table CSV';
    link.appendChild(button);
    box.appendChild(link);
}

function joinWire() {
    const input = joinEl('joinFile');
    if (!input) return;
    input.addEventListener('change', () => {
        joinRequest += 1;
        joinLastCheck = null;
        joinEl('joinSettings').classList.add('hidden');
        joinEl('joinCheck').innerHTML = '';
        joinShowError('');
        const file = joinFile();
        if (!file) return;
        if (!JOIN_ACCEPTED.some((ext) => file.name.toLowerCase().endsWith(ext))) {
            joinShowError('Accepted file types are .csv, .tsv, .txt, .xlsx, .xlsm, and .parquet.');
            return;
        }
        joinRunCheck();
    });
    joinEl('joinAddPair').addEventListener('click', () => {
        if (joinEl('joinPairs').children.length < JOIN_MAX_PAIRS) joinPairRow('', '');
    });
    joinEl('joinIgnoreCase').addEventListener('change', joinRunCheck);
    joinEl('joinKeep').addEventListener('change', joinRenderCheck);
    joinEl('joinRepeated').addEventListener('change', joinRenderCheck);
    joinEl('joinApply').addEventListener('click', joinApply);
    // A new upload starts with no join.
    document.addEventListener('digiterra:upload-complete', (event) => {
        if (event.detail && event.detail.joined) return;
        joinResetForm();
        const done = joinEl('joinDone');
        done.textContent = '';
        done.classList.add('hidden');
        joinShowDownload(null);
        const details = joinEl('joinDetails');
        if (details) details.open = false;
        joinEl('advancedToolsDetails').open = false;
    });
}

joinWire();
