/* Column names in the messages of the page.
   A server message names a column in single quotes, as in: The column 'sex' is in text
   format. The page draws the name as a badge in place of the quotes. The full page and
   the guided page both load this file, so it uses nothing from the other scripts. */

function columnNameEscape(text) {
    const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
    return String(text).replace(/[&<>"']/g, (c) => entities[c]);
}

/** The HTML of one column name. */
function columnNameHtml(name) {
    return `<code class="column-name">${columnNameEscape(name)}</code>`;
}

/** The HTML of a list of column names: a, b, and c. */
/* eslint-disable-next-line no-unused-vars */
function columnListHtml(names) {
    const badges = names.map(columnNameHtml);
    if (badges.length < 3) return badges.join(' and ');
    return `${badges.slice(0, -1).join(', ')}, and ${badges[badges.length - 1]}`;
}

/* The names of the uploaded table and of a model opened from a file. */
function knownColumnNames() {
    const model = window.loadedSharedModel || {};
    const inputs = (model.inputs || []).map((input) => input && input.name);
    return [...(window.uploadedColumnNames || []), ...inputs, ...(model.targets || [])];
}

/** The HTML of a message, with each quoted column name as a badge.
    A quoted text is a column name when it is one of `names`, or when the words before
    it say so ("column 'x'"). A cell value after "such as" keeps its quotes. */
/* eslint-disable-next-line no-unused-vars */
function columnNamesHtml(message, names) {
    const text = String(message);
    const known = [...new Set((names || knownColumnNames()).map(String))]
        .filter(Boolean)
        .sort((a, b) => b.length - a.length);
    let html = '';
    let plain = '';
    let afterName = false;
    let i = 0;
    while (i < text.length) {
        let name = null;
        if (text[i] === "'" && !/\w$/.test(plain) && !/such as $/.test(plain)) {
            name = known.find((n) => text.startsWith(`${n}'`, i + 1)) || null;
            const stated = /\bcolumns? $/i.test(plain) || (afterName && /^(, | and |, and )$/.test(plain));
            if (name === null && stated) {
                const end = text.indexOf("'", i + 1);
                if (end > i + 1) name = text.slice(i + 1, end);
            }
        }
        if (name === null) {
            plain += text[i];
            i += 1;
        } else {
            html += columnNameEscape(plain) + columnNameHtml(name);
            plain = '';
            afterName = true;
            i += name.length + 2;
        }
    }
    return html + columnNameEscape(plain);
}
