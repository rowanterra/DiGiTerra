/**
 * The uploaded table as a sheet on Upload and View File. Depends on core.js, column_names.js
 * and the category choices of preprocess.js.
 *
 * The page has the rows and columns that are in view, with empty space for the others, so a
 * table with many cells scrolls without delay. The cells come from the server in blocks.
 */
const SHEET_ROW_HEIGHT = 25;
const SHEET_BLOCK_ROWS = 100;
const SHEET_BLOCK_COLUMNS = 50;
const SHEET_BLOCKS_KEPT = 60;
// A browser limits the height of one element, so the sheet ends at this row.
const SHEET_MOST_ROWS = 500000;
const SHEET_ROW_NUMBER_WIDTH = 58;
const SHEET_TYPES = { number: 'Number', category: 'Category', date: 'Date', text: 'Text', true_false: 'True/False', blank: 'Blank' };

const SHEET_WAS = { number: 'a number', category: 'a category', date: 'a date', text: 'text', true_false: 'True and False' };
let sheet = null;

const sheetEl = (id) => document.getElementById(id);

/** Show or hide the sheet. A new table, a join or new columns load the sheet again. */
// eslint-disable-next-line no-unused-vars
function showSheet(shown) {
    const section = sheetEl('sheetSection');
    if (!section) return;
    section.classList.toggle('hidden', !shown);
    if (!shown) return;
    if (!sheet || sheet.serial !== (window.uploadSerial || 0)) loadSheet();
    // The page of the sheet is still hidden here, and a hidden box has no size to draw in.
    else requestAnimationFrame(() => drawSheet(true));
}

async function sheetAnswer(path) {
    const response = await fetch(withApiRoot(path));
    const answer = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(answer.error || `The server returned ${response.status}.`);
    return answer;
}

/** The types of the columns are known. The table of a join is read here too. */
// eslint-disable-next-line no-unused-vars
async function sheetReady() {
    if (!checkHasDataForExploration()) return;
    if (!sheet || sheet.serial !== (window.uploadSerial || 0)) loadSheet();
    await sheet.loading;
}

/** Dates, and text that differs in almost every row. */
// eslint-disable-next-line no-unused-vars
function sheetSkipsByDefault(index) {
    const column = sheet && sheet.serial === (window.uploadSerial || 0) ? sheet.columns[index] : null;
    return Boolean(column) && ['date', 'text'].includes(column.kind);
}

function loadSheet() {
    const mine = { serial: window.uploadSerial || 0, columns: [], rows: 0, blocks: new Map(), picked: null };
    sheet = mine;
    mine.loading = readSheet(mine);
}

async function readSheet(mine) {
    sheetEl('sheetName').textContent = uploadedFileName;
    sheetEl('sheetShape').textContent = '';
    sheetEl('sheetNextOdd').classList.add('hidden');
    sheetEl('sheetBox').innerHTML = '';
    sheetEl('sheetReason').textContent = 'Reading the columns...';
    try {
        const answer = await sheetAnswer('/table-view');
        if (sheet !== mine) return;
        mine.columns = answer.columns;
        mine.rows = answer.rows;
    } catch (error) {
        if (sheet === mine) {
            sheet = null;
            sheetEl('sheetReason').textContent = error.message;
        }
        return;
    }
    mine.lefts = [0];
    mine.columns.forEach((column, i) => {
        const letters = Math.max(column.name.length + 1, column.longest, 11);
        mine.lefts.push(mine.lefts[i] + Math.min(210, Math.round(letters * 7.4) + 22));
    });
    const rows = `${mine.rows.toLocaleString()} ${mine.rows === 1 ? 'row' : 'rows'}`;
    const columns = `${mine.columns.length.toLocaleString()} ${mine.columns.length === 1 ? 'column' : 'columns'}`;
    const cut = mine.rows > SHEET_MOST_ROWS ? ` (the first ${SHEET_MOST_ROWS.toLocaleString()} rows are shown)` : '';
    sheetEl('sheetShape').textContent = `${rows}, ${columns}${cut}`;
    const box = sheetEl('sheetBox');
    box.innerHTML = `<table class="sheet-table" aria-rowcount="${mine.rows + 2}" aria-colcount="${mine.columns.length + 1}"></table>`;
    box.scrollTop = 0;
    box.scrollLeft = 0;
    sheetEl('sheetReason').textContent = '';
    drawSheet(true);
}

/** Whether the column is encoded as categories: the choice of a person, or else the default. */
function sheetEncoded(column) {
    const chosen = categoryChoicesOfTheTable().get(column.index);
    return chosen === undefined ? isSheetText(column) : chosen;
}

const isSheetText = (column) => ['category', 'text', 'date'].includes(column.kind);

/** The type that the menu shows. */
function sheetType(column) {
    if (column.kind === 'blank') return 'blank';
    if (isSkippedFeature(column.index)) return column.kind === 'date' ? 'date' : 'text';
    if (sheetEncoded(column)) return 'category';
    return isSheetText(column) ? 'text' : column.kind;
}

/** A person changed the type, so the reason has its answer. */
const sheetChanged = (column) => sheetType(column) !== column.kind || Boolean(column.read_as_number);
const sheetIsOdd = (column) => Boolean(column.reason) && !sheetChanged(column);

const SHEET_MENUS = {
    number: ['number', 'category', 'text'],
    category: ['number', 'category', 'text'],
    text: ['number', 'category', 'text'],
    true_false: ['true_false', 'category', 'text'],
    date: ['date', 'category'],
    blank: ['blank'],
};

function sheetMenu(column) {
    const now = sheetType(column);
    const options = SHEET_MENUS[column.kind].map((t) => `<option value="${t}"${t === now ? ' selected' : ''}>${SHEET_TYPES[t]}</option>`).join('');
    const label = `Type of column ${getColumnLetter(column.index)}, ${column.name}`;
    return `<select class="sheet-type${sheetChanged(column) ? ' is-changed' : ''}" data-column="${column.index}" aria-label="${escapeHtml(label)}"${now === 'blank' ? ' disabled' : ''}>${options}</select>`;
}

function sheetBlock(row, column) {
    const key = `${row},${column}`;
    const mine = sheet;
    if (!mine.blocks.has(key)) {
        const block = { cells: null, marks: new Set() };
        mine.blocks.set(key, block);
        if (mine.blocks.size > SHEET_BLOCKS_KEPT) mine.blocks.delete(mine.blocks.keys().next().value);
        const part = `row=${row}&rows=${SHEET_BLOCK_ROWS}&column=${column}&columns=${SHEET_BLOCK_COLUMNS}`;
        sheetAnswer(`/table-view/cells?${part}`).then((answer) => {
            block.cells = answer.cells;
            answer.marks.forEach(([r, c]) => block.marks.add(`${r},${c}`));
            if (sheet === mine) drawSheet(true);
        }).catch((error) => {
            if (sheet !== mine) return;
            mine.blocks.delete(key);
            sheetEl('sheetReason').textContent = error.message;
        });
    }
    return mine.blocks.get(key);
}

/** Draw the part of the table that is in view. */
function drawSheet(always) {
    const box = sheetEl('sheetBox');
    const table = box.querySelector('table');
    if (!sheet || !sheet.lefts || !table || !box.clientHeight) return;
    const { columns, lefts } = sheet;
    const rows = Math.min(sheet.rows, SHEET_MOST_ROWS);
    const firstRow = Math.max(0, Math.floor(box.scrollTop / SHEET_ROW_HEIGHT) - 8);
    const lastRow = Math.min(rows, Math.ceil((box.scrollTop + box.clientHeight) / SHEET_ROW_HEIGHT) + 8);
    let first = lefts.findIndex((left, i) => i === columns.length - 1 || lefts[i + 1] > box.scrollLeft);
    let last = lefts.findIndex((left) => left > box.scrollLeft + box.clientWidth);
    first = Math.max(0, first - 2);
    last = last < 0 ? columns.length : Math.min(columns.length, last + 2);
    const part = [firstRow, lastRow, first, last].join();
    if (!always && part === sheet.part) return;
    // A menu that has the focus keeps it when the cells arrive.
    const focused = document.activeElement && document.activeElement.closest('.sheet-type');
    const focusedColumn = focused ? focused.dataset.column : null;
    sheet.part = part;
    const shown = columns.slice(first, last);
    const before = lefts[first];
    const after = lefts[columns.length] - lefts[last];
    const space = (tag) => [before ? `<${tag} class="sheet-space" aria-hidden="true"></${tag}>` : '', after ? `<${tag} class="sheet-space" aria-hidden="true"></${tag}>` : ''];
    const [thBefore, thAfter] = space('th');
    const [tdBefore, tdAfter] = space('td');
    const classOf = (c) => [sheetIsOdd(c) ? 'is-odd' : '', sheet.picked === c.index ? 'is-picked' : ''].join(' ');
    const widths = `<col style="width:${SHEET_ROW_NUMBER_WIDTH}px">${before ? `<col style="width:${before}px">` : ''}`
        + shown.map((c) => `<col style="width:${lefts[c.index + 1] - lefts[c.index]}px">`).join('')
        + (after ? `<col style="width:${after}px">` : '');
    const letters = shown.map((c) => `<th scope="col" class="${classOf(c)}" aria-colindex="${c.index + 2}" data-column="${c.index}">${getColumnLetter(c.index)}</th>`).join('');
    const names = shown.map((c) => `<th scope="col" class="${classOf(c)}" aria-colindex="${c.index + 2}" data-column="${c.index}"><bdi class="sheet-column-name" title="${escapeHtml(c.name)}">${escapeHtml(c.name)}</bdi>${sheetMenu(c)}</th>`).join('');
    let body = '';
    for (let r = firstRow; r < lastRow; r += 1) {
        const blockRow = Math.floor(r / SHEET_BLOCK_ROWS) * SHEET_BLOCK_ROWS;
        const cells = shown.map((c) => {
            const blockColumn = Math.floor(c.index / SHEET_BLOCK_COLUMNS) * SHEET_BLOCK_COLUMNS;
            const block = sheetBlock(blockRow, blockColumn);
            const text = block.cells ? (block.cells[r - blockRow] || [])[c.index - blockColumn] || '' : '';
            const right = !isSheetText(c) && sheetType(c) !== 'category' ? 'is-number' : '';
            const marked = sheetIsOdd(c) && block.marks.has(`${r - blockRow},${c.index - blockColumn}`) ? 'is-odd' : '';
            return `<td class="${right} ${marked}" aria-colindex="${c.index + 2}" title="${escapeHtml(text)}">${escapeHtml(text)}</td>`;
        }).join('');
        body += `<tr aria-rowindex="${r + 3}"><th scope="row">${(r + 1).toLocaleString()}</th>${tdBefore}${cells}${tdAfter}</tr>`;
    }
    const gap = (height) => (height > 0 ? `<tr aria-hidden="true" class="sheet-gap"><td colspan="${shown.length + 3}" style="height:${height}px"></td></tr>` : '');
    table.style.width = `${SHEET_ROW_NUMBER_WIDTH + lefts[columns.length]}px`;
    table.innerHTML = `<colgroup>${widths}</colgroup><thead>`
        + `<tr class="sheet-letters"><th></th>${thBefore}${letters}${thAfter}</tr>`
        + `<tr class="sheet-names"><th></th>${thBefore}${names}${thAfter}</tr></thead>`
        + `<tbody>${gap(firstRow * SHEET_ROW_HEIGHT)}${body}${gap((rows - lastRow) * SHEET_ROW_HEIGHT)}</tbody>`;
    if (focusedColumn !== null) {
        const again = table.querySelector(`.sheet-type[data-column="${focusedColumn}"]`);
        if (again) again.focus({ preventScroll: true });
    }
    const odd = columns.filter(sheetIsOdd).length;
    const next = sheetEl('sheetNextOdd');
    next.classList.toggle('hidden', !odd);
    next.textContent = `${odd} ${odd === 1 ? 'column' : 'columns'} to check ›`;
}

function sheetSay(html) {
    sheetEl('sheetReason').innerHTML = html;
}

function sheetButton(text, action) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'link-button';
    button.textContent = text;
    button.addEventListener('click', action);
    sheetEl('sheetReason').append(' ', button);
}

/** Say why the column is marked, or which type was changed. */
function pickSheetColumn(index, scroll) {
    const column = sheet.columns[index];
    sheet.picked = index;
    const name = columnNameHtml(column.name);
    if (sheetChanged(column)) {
        const now = sheetType(column);
        const was = column.read_as_number ? 'text' : SHEET_WAS[column.kind];
        const blanks = column.blanks_made
            ? ` ${column.blanks_made.toLocaleString()} ${column.blanks_made === 1 ? 'cell with other text is' : 'cells with other text are'} blank.` : '';
        sheetSay(`${name} was read as ${was} and now has the type ${SHEET_TYPES[now]}${now === 'text' ? ', and the models skip the column' : ''}.${blanks}`);
        sheetButton('Undo', () => undoSheetType(index));
    } else if (column.reason) {
        const rule = column.limits || column.codes ? ' The rule for these values is on Model Preprocessing.' : '';
        const skip = isSkippedFeature(index) ? ', and the models skip the column until the type is changed' : '';
        sheetSay(`${name} ${escapeHtml(column.reason)}${skip}.${rule}`);
    } else {
        sheetSay('');
    }
    if (scroll) {
        const box = sheetEl('sheetBox');
        box.scrollLeft = Math.max(0, sheet.lefts[index] - 150);
        if (column.first_row !== null) box.scrollTop = Math.max(0, (column.first_row - 3) * SHEET_ROW_HEIGHT);
    }
    drawSheet(true);
}

async function postColumnType(body) {
    const response = await fetch(withApiRoot('/column-type'), {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    const answer = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(answer.error || `The server returned ${response.status}.`);
    return answer;
}

/** The server read the cells of a column again. The other choices of the page stay. */
async function applyColumnType(index, type) {
    const mine = sheet;
    const answer = await postColumnType({ column: index, type });
    window.uploadDetectionLimitNote = answer.detection_limits_note || '';
    window.uploadDetectionLimitCount = Number(answer.detection_limit_count) || 0;
    if (window.resetDetectionLimitRule) window.resetDetectionLimitRule();
    window.showColumnsWithLimits(answer.detection_limit_columns || {});
    clearDataExploration();
    const view = await sheetAnswer('/table-view');
    if (sheet !== mine) return;
    mine.columns = view.columns;
    mine.blocks.clear();
    chooseColumnType(index, isSheetText(mine.columns[index]), sheetSkipsByDefault(index), isSheetText(mine.columns[index]));
    pickSheetColumn(index, false);
}

function sheetFailed(index) {
    return (error) => {
        sheet.picked = index;
        drawSheet(true);
        sheetSay(columnNamesHtml(error.message));
    };
}

function undoSheetType(index) {
    const column = sheet.columns[index];
    if (column.read_as_number) {
        applyColumnType(index, 'file').catch(sheetFailed(index));
        return;
    }
    chooseColumnType(index, isSheetText(column), sheetSkipsByDefault(index), isSheetText(column));
    pickSheetColumn(index, false);
}

/** Text to Number: say what becomes blank before the table changes. */
async function askForNumbers(index) {
    const column = sheet.columns[index];
    const info = await postColumnType({ column: index, type: 'number', check: true });
    if (!info.blanks) {
        await applyColumnType(index, 'number');
        return;
    }
    sheet.picked = index;
    drawSheet(true);
    const cells = info.blanks === 1 ? '1 cell that is not a number' : `${info.blanks.toLocaleString()} cells that are not numbers`;
    sheetSay(`${columnNameHtml(column.name)} has ${cells}, such as ${escapeHtml(info.codes[0])}. The type Number makes ${info.blanks === 1 ? 'it' : 'them'} blank.`);
    sheetButton('Change to Number', () => applyColumnType(index, 'number').catch(sheetFailed(index)));
    sheetButton('Cancel', () => pickSheetColumn(index, false));
}

function changeSheetType(index, type) {
    const column = sheet.columns[index];
    if (type === 'number' && isSheetText(column)) {
        askForNumbers(index).catch(sheetFailed(index));
        return;
    }
    const text = isSheetText(column);
    const skipped = type === 'text' || type === 'date';
    // A skipped column keeps its default, so a later change back needs no record.
    chooseColumnType(index, skipped ? text : type === 'category', skipped, text);
    pickSheetColumn(index, false);
}

(function wireSheet() {
    const box = sheetEl('sheetBox');
    if (!box) return;
    let waiting = false;
    box.addEventListener('scroll', () => {
        if (waiting) return;
        waiting = true;
        requestAnimationFrame(() => { waiting = false; drawSheet(false); });
    });
    window.addEventListener('resize', () => drawSheet(false));
    box.addEventListener('change', (event) => {
        const menu = event.target.closest('.sheet-type');
        if (menu) changeSheetType(Number(menu.dataset.column), menu.value);
    });
    box.addEventListener('click', (event) => {
        const head = event.target.closest('thead th[data-column]');
        if (head && !event.target.closest('select')) pickSheetColumn(Number(head.dataset.column), false);
    });
    sheetEl('sheetNextOdd').addEventListener('click', () => {
        const odd = sheet.columns.filter(sheetIsOdd).map((c) => c.index);
        const next = odd.find((i) => sheet.picked === null || i > sheet.picked);
        pickSheetColumn(next === undefined ? odd[0] : next, true);
    });
    sheetEl('continueToExplorationButton').addEventListener('click', () => showTab('processing'));
})();
