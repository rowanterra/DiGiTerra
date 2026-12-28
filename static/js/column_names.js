/* Column names in the messages of the page.
   A server message names a column in single quotes, as in: The column 'sex' is in text
   format. The page draws the name as a badge in place of the quotes. The full page and
   the guided page both load this file, so it uses nothing from the other scripts. */

/* A direction character of a column name, such as the right-to-left override, would turn the
   order of the letters after it. Outside a badge the characters are left out. A badge is
   a <bdi> element, which ends their effect at its edge and keeps the name for a copy. */
const DIRECTION_CHARACTERS = /[\u202a-\u202e\u2066-\u2069]/g;

function columnNameEscape(text) {
    const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
    return String(text).replace(/[&<>"']/g, (c) => entities[c]);
}

/** The HTML of one column name. */
function columnNameHtml(name) {
    return `<bdi><code class="column-name">${columnNameEscape(name)}</code></bdi>`;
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
    it say so ("column 'x'"). Cell values after "such as" keep their quotes. */
/* eslint-disable-next-line no-unused-vars */
function columnNamesHtml(message, names) {
    const text = String(message);
    const known = [...new Set((names || knownColumnNames()).map(String))]
        .filter(Boolean)
        .sort((a, b) => b.length - a.length);
    let html = '';
    let plain = '';
    let afterName = false;
    let valueEnd = -1;
    const plainHtml = () => columnNameEscape(plain.replace(DIRECTION_CHARACTERS, ''));
    let i = 0;
    while (i < text.length) {
        let name = null;
        const separator = valueEnd < 0 ? '' : plain.slice(valueEnd);
        if (text[i] === "'" && (/such as $/.test(plain) || /^(, | and |, and | or |, or )$/.test(separator))) {
            // A cell value. The value ends at a quote with no letter or digit after it.
            const value = /^'.*?'(?!\w)/s.exec(text.slice(i));
            if (value) {
                plain += value[0];
                i += value[0].length;
                valueEnd = plain.length;
                continue;
            }
        }
        if (text[i] === "'" && !/\w$/.test(plain)) {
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
            html += plainHtml() + columnNameHtml(name);
            plain = '';
            valueEnd = -1;
            afterName = true;
            i += name.length + 2;
        }
    }
    return html + plainHtml();
}
