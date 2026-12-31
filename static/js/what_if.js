// The value of a slider. A slider moves in steps, so a position next to the smallest or the
// largest value of the column gives that value.
function whatIfSliderValue(slider, field) {
    const value = Number(slider.value);
    const near = (Number(slider.step) || 0) * 0.5;
    if (field.min !== null && Math.abs(value - field.min) <= near) return whatIfRounded(field.min, field, 6);
    if (field.max !== null && Math.abs(value - field.max) <= near) return whatIfRounded(field.max, field, 6);
    return whatIfRounded(value, field, 6);
}

// --- What If: the prediction for one typed row --------------------------------
// A region of the Inference view. Each feature column of the session's model has a
// slider and a number field, or a list for a category column. The server predicts
// the row (/what-if) with the steps of a prediction file. No file is written.

const WHAT_IF_CLASS_COLORS = ['#4878d0', '#ee854a', '#6acc64', '#d65f5f', '#956cb4', '#8c613c', '#dc7ec0', '#797979'];
const WHAT_IF_CLASS_DASHES = ['', '6 3', '2 3', '8 3 2 3', '4 2', '1 2', '10 4', '3 5'];
const WHAT_IF_SVG = 'http://www.w3.org/2000/svg';

function whatIfNumber(value) {
    if (value === null || value === undefined || value === '') return '';
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    if (number === 0) return '0';
    const size = Math.abs(number);
    if (size >= 1e7 || size < 1e-4) return number.toExponential(3);
    return String(Number(number.toPrecision(5)));
}

// The value with 12 digits, or with the stated count. A value at the edge of the range is not
// rounded past the edge, because the row would then be marked as outside the range.
function whatIfRounded(value, field, digits) {
    const rounded = Number(value.toPrecision(digits || 12));
    const inside = (v) => (field.min === null || v >= field.min) && (field.max === null || v <= field.max);
    return String(inside(value) && !inside(rounded) ? value : rounded);
}

function whatIfElement(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
}

function whatIfSvg(tag, attributes) {
    const node = document.createElementNS(WHAT_IF_SVG, tag);
    Object.keys(attributes || {}).forEach((key) => node.setAttribute(key, attributes[key]));
    return node;
}

// Round tick values that cover [low, high].
function whatIfTicks(low, high, count) {
    if (!(high > low)) return [low];
    const raw = (high - low) / Math.max(1, count);
    const power = Math.pow(10, Math.floor(Math.log10(raw)));
    const unit = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw) || raw;
    const ticks = [];
    for (let t = Math.ceil(low / unit) * unit; t <= high + unit * 1e-9; t += unit) {
        ticks.push(Math.abs(t) < unit * 1e-9 ? 0 : t);
    }
    return ticks;
}

// One chart: lines over a number column. series = [{label, y: [...], color, dash}],
// band = {lower, upper} or null, yLabels = class names for a class axis or null.
function whatIfChart(options) {
    const width = 460;
    const height = 250;
    const left = options.yLabels ? 96 : 58;
    const right = 14;
    const top = 12;
    const bottom = 40;
    const xs = options.x;
    const xLow = xs[0];
    const xHigh = xs[xs.length - 1];
    let yLow = Infinity;
    let yHigh = -Infinity;
    const take = (v) => { if (v !== null && Number.isFinite(v)) { yLow = Math.min(yLow, v); yHigh = Math.max(yHigh, v); } };
    options.series.forEach((s) => s.y.forEach(take));
    if (options.band) { options.band.lower.forEach(take); options.band.upper.forEach(take); }
    if (options.yFixed) { yLow = options.yFixed[0]; yHigh = options.yFixed[1]; }
    if (!Number.isFinite(yLow)) { yLow = 0; yHigh = 1; }
    if (yHigh === yLow) { const pad = Math.abs(yLow) * 0.05 || 1; yLow -= pad; yHigh += pad; }
    if (!options.yFixed && !options.yLabels) { const pad = (yHigh - yLow) * 0.06; yLow -= pad; yHigh += pad; }
    const px = (x) => left + ((x - xLow) / (xHigh - xLow || 1)) * (width - left - right);
    const py = (y) => top + (1 - (y - yLow) / (yHigh - yLow)) * (height - top - bottom);

    const svg = whatIfSvg('svg', { viewBox: `0 0 ${width} ${height}`, class: 'what-if-chart', role: 'img', 'aria-label': options.label });
    // Outside the range of the model development file.
    const [rangeLow, rangeHigh] = options.range || [null, null];
    if (rangeLow !== null && rangeLow > xLow) {
        svg.appendChild(whatIfSvg('rect', { x: left, y: top, width: Math.max(0, px(rangeLow) - left), height: height - top - bottom, class: 'what-if-chart-outside' }));
    }
    if (rangeHigh !== null && rangeHigh < xHigh) {
        svg.appendChild(whatIfSvg('rect', { x: px(rangeHigh), y: top, width: Math.max(0, width - right - px(rangeHigh)), height: height - top - bottom, class: 'what-if-chart-outside' }));
    }
    const yTicks = options.yLabels ? options.yLabels.map((_, i) => i) : whatIfTicks(yLow, yHigh, 5);
    yTicks.forEach((t) => {
        svg.appendChild(whatIfSvg('line', { x1: left, x2: width - right, y1: py(t), y2: py(t), class: 'what-if-chart-grid' }));
        const label = whatIfSvg('text', { x: left - 6, y: py(t) + 4, 'text-anchor': 'end', class: 'what-if-chart-tick' });
        const text = options.yLabels ? String(options.yLabels[t]) : whatIfNumber(t);
        label.textContent = text.length > 13 ? `${text.slice(0, 12)}…` : text;
        svg.appendChild(label);
    });
    whatIfTicks(xLow, xHigh, 5).forEach((t) => {
        svg.appendChild(whatIfSvg('line', { x1: px(t), x2: px(t), y1: height - bottom, y2: height - bottom + 4, class: 'what-if-chart-axis' }));
        const label = whatIfSvg('text', { x: px(t), y: height - bottom + 16, 'text-anchor': 'middle', class: 'what-if-chart-tick' });
        label.textContent = whatIfNumber(t);
        svg.appendChild(label);
    });
    svg.appendChild(whatIfSvg('line', { x1: left, x2: width - right, y1: height - bottom, y2: height - bottom, class: 'what-if-chart-axis' }));
    svg.appendChild(whatIfSvg('line', { x1: left, x2: left, y1: top, y2: height - bottom, class: 'what-if-chart-axis' }));
    const xTitle = whatIfSvg('text', { x: (left + width - right) / 2, y: height - 6, 'text-anchor': 'middle', class: 'what-if-chart-title' });
    xTitle.textContent = options.xTitle.length > 48 ? `${options.xTitle.slice(0, 47)}…` : options.xTitle;
    svg.appendChild(xTitle);

    if (options.band) {
        const points = [];
        xs.forEach((x, i) => { if (options.band.upper[i] !== null) points.push(`${px(x)},${py(options.band.upper[i])}`); });
        for (let i = xs.length - 1; i >= 0; i -= 1) {
            if (options.band.lower[i] !== null) points.push(`${px(xs[i])},${py(options.band.lower[i])}`);
        }
        svg.appendChild(whatIfSvg('polygon', { points: points.join(' '), class: 'what-if-chart-band' }));
    }
    options.series.forEach((s) => {
        let path = '';
        let pen = false;
        xs.forEach((x, i) => {
            const y = s.y[i];
            if (y === null || !Number.isFinite(y)) { pen = false; return; }
            if (options.step && pen) path += `L${px(x)},${py(s.y[i - 1])}`;
            path += `${pen ? 'L' : 'M'}${px(x)},${py(y)}`;
            pen = true;
        });
        const line = whatIfSvg('path', { d: path, class: 'what-if-chart-line' });
        if (s.color) line.setAttribute('style', `stroke:${s.color}`);
        if (s.dash) line.setAttribute('stroke-dasharray', s.dash);
        svg.appendChild(line);
    });
    // The value of the row.
    if (options.at !== null && options.at >= xLow && options.at <= xHigh) {
        svg.appendChild(whatIfSvg('line', { x1: px(options.at), x2: px(options.at), y1: top, y2: height - bottom, class: 'what-if-chart-at' }));
        (options.atY || []).forEach((y) => {
            if (y !== null && Number.isFinite(y)) svg.appendChild(whatIfSvg('circle', { cx: px(options.at), cy: py(y), r: 4, class: 'what-if-chart-dot' }));
        });
    }
    return svg;
}

(function wireWhatIf() {
    const panel = document.getElementById('whatIfPanel');
    const details = document.getElementById('whatIfDetails');
    const body = document.getElementById('whatIfBody');
    const host = document.getElementById('predictionDiv');
    if (!panel || !details || !body) return;

    let fields = null;       // the answer of GET /what-if
    let signature = '';
    let startNote = null;
    let startText = '';
    let controls = {};       // column name -> {field, slider, box, select, mark}
    let curveColumn = null;
    let startOutputs = null; // outputs of the start row
    let measured = null;     // {file_row, measured} when the row came from the table
    let waiting = null;
    let busy = false;
    let again = false;
    let resultHost = null;
    let curveHost = null;
    let statusLine = null;
    let curveSelect = null;
    // A server profile limits the requests of one address in a minute.
    const spacing = (typeof csrfToken === 'function' && csrfToken()) ? 600 : 120;

    const values = () => {
        const out = {};
        Object.keys(controls).forEach((name) => {
            const c = controls[name];
            out[name] = c.field.kind === 'number' ? (c.box.value === '' ? null : Number(c.box.value)) : (c.select || c.box).value;
        });
        return out;
    };

    const markOutside = (name) => {
        const c = controls[name];
        if (!c || c.field.kind !== 'number' || c.field.min === null || c.field.max === null) return;
        const v = Number(c.box.value);
        const outside = c.box.value !== '' && Number.isFinite(v) && (v < c.field.min || v > c.field.max);
        c.mark.classList.toggle('hidden', !outside);
        c.row.classList.toggle('what-if-outside', outside);
    };

    const setValue = (name, value) => {
        const c = controls[name];
        if (!c) return;
        if (c.field.kind === 'number') {
            c.box.value = value === null || value === undefined ? '' : whatIfRounded(Number(value), c.field);
            if (c.slider) c.slider.value = c.box.value;
            markOutside(name);
        } else if (c.select) {
            if (![...c.select.options].some((o) => o.value === String(value))) {
                c.select.appendChild(new Option(String(value), String(value)));
            }
            c.select.value = String(value);
        } else {
            c.box.value = String(value ?? '');
        }
    };

    const showError = (text) => {
        if (statusLine) { statusLine.textContent = text; statusLine.classList.toggle('hidden', !text); }
        // A prediction under an error would read as the prediction of the typed row.
        if (text && resultHost) resultHost.textContent = '';
        if (text && curveHost) curveHost.textContent = '';
    };

    const outputLabel = (entry, problem) => (problem === 'cluster' ? 'Cluster' : `Predicted ${entry.name}`);

    const drawResult = (data) => {
        if (!resultHost) return;
        resultHost.textContent = '';
        curveHost.textContent = '';
        const problem = data.problem_type;
        const units = fields.units ? ` ${fields.units}` : '';
        (data.outputs || []).forEach((entry, index) => {
            const line = whatIfElement('p', 'what-if-value');
            line.appendChild(document.createTextNode(`${outputLabel(entry, problem)}: `));
            const strong = whatIfElement('strong', null, problem === 'regression' ? `${whatIfNumber(entry.value)}${units}` : String(entry.value));
            strong.id = index === 0 ? 'whatIfPrediction' : '';
            line.appendChild(strong);
            resultHost.appendChild(line);
            if (entry.lower !== undefined && entry.lower !== null && entry.upper !== null) {
                resultHost.appendChild(whatIfElement('p', 'what-if-detail', `90 percent interval: ${whatIfNumber(entry.lower)} to ${whatIfNumber(entry.upper)}${units}`));
            }
            const start = (startOutputs || [])[index];
            if (problem === 'regression' && start && Number.isFinite(start.value) && Number.isFinite(entry.value)) {
                const difference = entry.value - start.value;
                const sign = difference > 0 ? '+' : '';
                if (difference !== 0) resultHost.appendChild(whatIfElement('p', 'what-if-detail', `Start row: ${whatIfNumber(start.value)}${units}. Difference: ${sign}${whatIfNumber(difference)}${units}.`));
            } else if (problem !== 'regression' && start && String(start.value) !== String(entry.value)) {
                resultHost.appendChild(whatIfElement('p', 'what-if-detail', `Start row: ${start.value}.`));
            }
            if (entry.probabilities && entry.probabilities.length) {
                const table = whatIfElement('table', 'what-if-probabilities');
                const head = whatIfElement('thead');
                head.innerHTML = '<tr><th scope="col">Class</th><th scope="col">Probability</th></tr>';
                table.appendChild(head);
                const rows = whatIfElement('tbody');
                [...entry.probabilities].sort((a, b) => (b.value || 0) - (a.value || 0)).slice(0, 12).forEach((p) => {
                    const row = whatIfElement('tr');
                    row.appendChild(whatIfElement('th', null, p.label)).setAttribute('scope', 'row');
                    row.appendChild(whatIfElement('td', null, p.value === null ? '' : Number(p.value).toFixed(3)));
                    rows.appendChild(row);
                });
                table.appendChild(rows);
                resultHost.appendChild(table);
            }
        });
        if (measured && measured.measured && measured.measured.length) {
            const text = measured.measured.map((m) => `${m.name} ${typeof m.value === 'number' ? whatIfNumber(m.value) : m.value}`).join(', ');
            resultHost.appendChild(whatIfElement('p', 'what-if-detail', `Measured in file row ${measured.file_row}: ${text}.`));
        }
        const cautions = [];
        if ((data.outside || []).length) {
            cautions.push(`Outside the range of the model development file: ${data.outside.join(', ')}, so the prediction is an extrapolation.`);
        }
        if ((data.unseen_categories || []).length) {
            cautions.push(`Category not in the training rows: ${data.unseen_categories.join(', ')}, so the model reads the value as none of its categories.`);
        }
        (data.outside_target || []).forEach((t) => {
            cautions.push(`The prediction of ${t.name} is outside the range of the model development file (${whatIfNumber(t.min)} to ${whatIfNumber(t.max)}).`);
        });
        if (data.novel_row) cautions.push('The novelty detector marks this row as unlike the training rows.');
        if ((data.capped_columns || []).length) {
            cautions.push(`Outlier capping limited the value of: ${data.capped_columns.join(', ')}, so the model uses the limit in place of the typed value.`);
        }
        (data.notes || []).forEach((note) => cautions.push(note));
        if (cautions.length) {
            const box = whatIfElement('div', 'what-if-caution');
            box.id = 'whatIfCaution';
            cautions.forEach((text) => box.appendChild(whatIfElement('p', null, text)));
            resultHost.appendChild(box);
        }
        drawCurve(data);
    };

    const drawCurve = (data) => {
        const curve = data.curve;
        if (!curve || !curve.x || curve.x.length < 2) return;
        const problem = data.problem_type;
        const at = Number(controls[curve.column].box.value);
        (curve.outputs || []).forEach((entry, index) => {
            const figure = whatIfElement('figure', 'what-if-figure');
            const current = (data.outputs || [])[index] || {};
            let caption = '';
            if (problem === 'regression') {
                figure.appendChild(whatIfChart({
                    x: curve.x, range: curve.range, at, atY: [current.value],
                    series: [{ label: entry.name, y: entry.values }],
                    band: entry.lower ? { lower: entry.lower, upper: entry.upper } : null,
                    xTitle: curve.column,
                    label: `Predicted ${entry.name} across the range of ${curve.column}`,
                }));
                caption = `Predicted ${entry.name} across ${curve.column}, with the other columns unchanged.${entry.lower ? ' The band is the 90 percent interval.' : ''}`;
            } else if (entry.probabilities && entry.probabilities.length) {
                const series = entry.probabilities.map((p, i) => ({
                    label: p.label, y: p.values,
                    color: WHAT_IF_CLASS_COLORS[i % WHAT_IF_CLASS_COLORS.length],
                    dash: WHAT_IF_CLASS_DASHES[i % WHAT_IF_CLASS_DASHES.length],
                }));
                const here = (current.probabilities || []).filter((p) => series.some((s) => s.label === p.label)).map((p) => p.value);
                figure.appendChild(whatIfChart({
                    x: curve.x, range: curve.range, at, atY: here, series, band: null, yFixed: [0, 1],
                    xTitle: curve.column,
                    label: `Probability of each class across the range of ${curve.column}`,
                }));
                const legend = whatIfElement('ul', 'what-if-legend');
                series.forEach((s) => {
                    const item = whatIfElement('li');
                    const swatch = whatIfSvg('svg', { viewBox: '0 0 28 8', class: 'what-if-swatch', 'aria-hidden': 'true' });
                    const stroke = whatIfSvg('line', { x1: 0, x2: 28, y1: 4, y2: 4, style: `stroke:${s.color}`, 'stroke-width': 2.5 });
                    if (s.dash) stroke.setAttribute('stroke-dasharray', s.dash);
                    swatch.appendChild(stroke);
                    item.appendChild(swatch);
                    item.appendChild(document.createTextNode(s.label));
                    legend.appendChild(item);
                });
                figure.appendChild(legend);
                caption = `Probability of each class across ${curve.column}, with the other columns unchanged.`;
                if (entry.classes_left_out) caption += ` ${entry.classes_left_out} classes with lower probabilities are not plotted.`;
            } else {
                const labels = [];
                entry.values.forEach((v) => { if (!labels.includes(v)) labels.push(v); });
                if (labels.length > 12) return;
                figure.appendChild(whatIfChart({
                    x: curve.x, range: curve.range, at, atY: [labels.indexOf(String(current.value))],
                    series: [{ label: entry.name, y: entry.values.map((v) => labels.indexOf(v)) }],
                    band: null, yLabels: labels, yFixed: [-0.5, labels.length - 0.5], step: true,
                    xTitle: curve.column,
                    label: `${outputLabel(entry, problem)} across the range of ${curve.column}`,
                }));
                caption = `${outputLabel(entry, problem)} across ${curve.column}, with the other columns unchanged.`;
            }
            caption += ' The shaded sides are outside the range of the model development file.';
            figure.appendChild(whatIfElement('figcaption', 'field-note', caption));
            curveHost.appendChild(figure);
        });
    };

    const send = async (asStart) => {
        if (!fields || !fields.available) return;
        if (busy) { again = true; return; }
        const row = values();
        if (Object.keys(row).some((k) => row[k] === null || row[k] === '' || (typeof row[k] === 'number' && !Number.isFinite(row[k])))) {
            showError('Each column needs a value.');
            return;
        }
        busy = true;
        let changed = false;
        try {
            const response = await fetch('/what-if', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json', ...runHeader(runsOfPage.model) },
                body: JSON.stringify({ values: row, curve: curveColumn, token: fields.token }),
            });
            const data = await response.json();
            if (response.status === 429) {
                showError('The server limits the requests of one minute, so the prediction updates in a few seconds.');
                window.setTimeout(() => send(asStart), 3000);
            } else if (data.model_changed) {
                // Another tab trained or opened a model. The fields are read again.
                changed = true;
            } else if (!response.ok) {
                showError(data.error || 'The prediction failed.');
            } else {
                showError('');
                if (asStart) startOutputs = data.outputs;
                drawResult(data);
            }
        } catch (error) {
            showError('DiGiTerra did not answer. Check that the application is open.');
        } finally {
            busy = false;
            if (changed) { again = false; signature = ''; sync(); } else if (again) { again = false; schedule(); }
        }
    };

    const schedule = () => {
        window.clearTimeout(waiting);
        waiting = window.setTimeout(() => send(false), spacing);
    };

    const touched = (name) => {
        const c = controls[name];
        if (c && c.field.kind === 'number' && c.field.slider_min !== null && curveSelect && curveSelect.dataset.follow !== 'no') {
            curveColumn = name;
            curveSelect.value = name;
        }
        markOutside(name);
        schedule();
    };

    const rangeText = (field) => {
        if (field.kind === 'number') {
            return field.min === null ? 'The run record states no range.' : `${whatIfNumber(field.min)} to ${whatIfNumber(field.max)}`;
        }
        if (field.kind === 'category') {
            const more = field.level_count > field.levels.length ? ` of ${field.level_count}` : '';
            return `${field.levels.length}${more} categories`;
        }
        return 'The run record states no kind.';
    };

    const inputRow = (field, index) => {
        const row = whatIfElement('div', 'what-if-row');
        const id = `whatIfValue${index}`;
        const label = whatIfElement('label', 'what-if-name');
        // A long name such as flipper_length_mm breaks after an underscore, not inside a word.
        (field.name.match(/[^_./-]+[_./-]*|[_./-]+/g) || []).forEach((part, i) => {
            if (i) label.appendChild(document.createElement('wbr'));
            label.appendChild(document.createTextNode(part));
        });
        label.htmlFor = id;
        row.appendChild(label);
        const c = { field, row };
        if (field.kind === 'number') {
            if (field.slider_min !== null) {
                c.slider = whatIfElement('input', 'what-if-slider');
                c.slider.type = 'range';
                c.slider.min = field.slider_min;
                c.slider.max = field.slider_max;
                c.slider.step = field.step || 'any';
                c.slider.setAttribute('aria-label', `${field.name}, slider`);
                c.slider.addEventListener('input', () => {
                    c.box.value = whatIfSliderValue(c.slider, field);
                    touched(field.name);
                });
                row.appendChild(c.slider);
            } else {
                row.appendChild(whatIfElement('span', 'what-if-slider'));
            }
            c.box = whatIfElement('input', 'what-if-box');
            c.box.type = 'number';
            c.box.step = 'any';
            c.box.id = id;
            c.box.addEventListener('input', () => {
                if (c.slider && c.box.value !== '') c.slider.value = c.box.value;
                touched(field.name);
            });
            row.appendChild(c.box);
        } else if (field.kind === 'category' && field.levels.length && field.level_count <= field.levels.length) {
            c.select = whatIfElement('select', 'what-if-select');
            c.select.id = id;
            field.levels.forEach((level) => c.select.appendChild(new Option(level, level)));
            c.select.addEventListener('change', () => touched(field.name));
            row.appendChild(c.select);
        } else {
            c.box = whatIfElement('input', 'what-if-select');
            c.box.type = 'text';
            c.box.id = id;
            c.box.maxLength = 200;
            c.box.addEventListener('input', () => touched(field.name));
            row.appendChild(c.box);
        }
        const range = whatIfElement('span', 'what-if-range', rangeText(field));
        row.appendChild(range);
        c.mark = whatIfElement('span', 'what-if-mark hidden', 'Outside the range');
        row.appendChild(c.mark);
        controls[field.name] = c;
        return row;
    };

    const toStart = () => {
        measured = null;
        if (startNote) startNote.textContent = startText;
        fields.inputs.forEach((f) => setValue(f.name, f.start));
        send(true);
    };

    const useFileRow = async (input) => {
        const number = Number(input.value);
        if (!Number.isInteger(number)) { showError('The row is a whole number, as in 12.'); return; }
        try {
            const response = await fetch(`/what-if?row=${encodeURIComponent(number)}`, { headers: runHeader(runsOfPage.model) });
            const data = await response.json();
            if (!response.ok) { showError(data.error || 'The row was not read.'); return; }
            measured = data.row;
            if (startNote) startNote.textContent = `The sliders start at the values of file row ${number}, and the prediction updates after each change.`;
            Object.keys(data.row.values).forEach((name) => setValue(name, data.row.values[name]));
            if ((data.row.blank_columns || []).length) {
                showError(`File row ${number} has a blank in: ${data.row.blank_columns.join(', ')}, so these columns keep the start value.`);
            }
            await send(true);
        } catch (error) {
            showError('DiGiTerra did not answer. Check that the application is open.');
        }
    };

    const build = () => {
        body.textContent = '';
        controls = {};
        startOutputs = null;
        measured = null;
        if (!fields.available) {
            body.appendChild(whatIfElement('p', 'field-note', fields.reason || 'This model cannot predict a typed row.'));
            return;
        }
        const start = whatIfElement('div', 'what-if-start');
        const startTexts = {
            median: fields.inputs.some((f) => f.kind === 'category')
                ? 'The sliders start at the column medians and the most frequent categories, and the prediction updates after each change.'
                : 'The sliders start at the column medians, and the prediction updates after each change.',
            middle: 'The sliders start at the middle of each range, and the prediction updates after each change.',
            middle_table_changed: 'The sliders start at the middle of each range, because the table has changed since the run.',
        };
        startText = startTexts[fields.start_from] || startTexts.middle;
        startNote = whatIfElement('p', 'field-note', startText);
        start.appendChild(startNote);
        const actions = whatIfElement('div', 'what-if-actions');
        const reset = whatIfElement('button', 'export-button', 'Reset to the Start Values');
        reset.type = 'button';
        reset.id = 'whatIfReset';
        reset.addEventListener('click', toStart);
        actions.appendChild(reset);
        if (fields.table_rows > 0) {
            const label = whatIfElement('label', 'what-if-file-row', 'File row ');
            const input = whatIfElement('input');
            input.type = 'number';
            input.id = 'whatIfFileRow';
            input.min = fields.first_file_row;
            input.max = fields.last_file_row;
            input.step = 1;
            input.placeholder = `${fields.first_file_row} to ${fields.last_file_row}`;
            label.appendChild(input);
            actions.appendChild(label);
            const use = whatIfElement('button', 'export-button', 'Start From This Row');
            use.type = 'button';
            use.id = 'whatIfUseRow';
            use.addEventListener('click', () => useFileRow(input));
            input.addEventListener('keydown', (event) => { if (event.key === 'Enter') { event.preventDefault(); useFileRow(input); } });
            actions.appendChild(use);
        }
        start.appendChild(actions);
        body.appendChild(start);

        const grid = whatIfElement('div', 'what-if-grid');
        const inputs = whatIfElement('div', 'what-if-inputs');
        inputs.setAttribute('role', 'group');
        inputs.setAttribute('aria-label', 'Values of the row');
        const head = whatIfElement('div', 'what-if-row what-if-head');
        ['Column', 'Value', '', 'Range', ''].forEach((t) => head.appendChild(whatIfElement('span', null, t)));
        inputs.appendChild(head);
        fields.inputs.forEach((field, index) => inputs.appendChild(inputRow(field, index)));
        grid.appendChild(inputs);

        const side = whatIfElement('div', 'what-if-side');
        side.appendChild(whatIfElement('h4', null, 'Prediction for This Row'));
        statusLine = whatIfElement('p', 'what-if-error hidden');
        statusLine.setAttribute('role', 'alert');
        side.appendChild(statusLine);
        const sweepable = fields.inputs.filter((f) => f.kind === 'number' && f.slider_min !== null);
        resultHost = whatIfElement('div', 'what-if-result');
        resultHost.setAttribute('aria-live', 'polite');
        side.appendChild(resultHost);
        if (sweepable.length) {
            const label = whatIfElement('label', 'what-if-curve-choice', 'Curve for ');
            curveSelect = whatIfElement('select');
            curveSelect.id = 'whatIfCurveColumn';
            sweepable.forEach((f) => curveSelect.appendChild(new Option(f.name, f.name)));
            curveColumn = sweepable.some((f) => f.name === curveColumn) ? curveColumn : sweepable[0].name;
            curveSelect.value = curveColumn;
            curveSelect.addEventListener('change', () => {
                curveColumn = curveSelect.value;
                curveSelect.dataset.follow = 'no';
                schedule();
            });
            label.appendChild(curveSelect);
            side.appendChild(label);
        } else {
            curveSelect = null;
            curveColumn = null;
        }
        curveHost = whatIfElement('div', 'what-if-curve');
        side.appendChild(curveHost);
        grid.appendChild(side);
        body.appendChild(grid);
        toStart();
    };

    const load = async () => {
        try {
            const response = await fetch('/what-if', { headers: runHeader(runsOfPage.model) });
            const data = await response.json();
            if (data.model_changed) {
                // Another tab trained or opened a model. This page shows an earlier one.
                signature = '';
                fields = null;
                body.textContent = '';
                body.appendChild(whatIfElement('p', 'what-if-error', data.error));
                return;
            }
            const next = JSON.stringify([data.available, data.token, data.model, data.problem_type, data.targets, data.inputs, data.reason]);
            if (next === signature) return;
            signature = next;
            fields = data;
            build();
        } catch (error) {
            body.textContent = '';
            body.appendChild(whatIfElement('p', 'field-note', 'DiGiTerra did not answer. Check that the application is open.'));
        }
    };

    // The region is shown when the session has a model, and the fields are read
    // when the region is opened.
    const sync = () => fetch('/loaded-model')
        .then((r) => r.json())
        .then((state) => {
            pageUsesSessionModel(state);
            panel.classList.toggle('hidden', !(state && state.has_model));
            if (state && state.has_model && details.open) load();
        })
        .catch(() => {});
    details.addEventListener('toggle', () => { if (details.open) load(); });
    if (host) {
        new MutationObserver(() => { if (!host.classList.contains('hidden')) sync(); })
            .observe(host, { attributes: true, attributeFilter: ['class'] });
    }
    window.refreshWhatIf = sync;
    sync();
}());
