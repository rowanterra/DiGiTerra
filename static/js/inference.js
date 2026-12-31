/**
 * Inference tab: prediction form, AutoML/advanced forms. Depends on core.js.
 */
predictionForm.addEventListener('submit', async (e) => {
    e.preventDefault()
    let predictionErrorDiv = document.getElementById('predictionErrorDiv')
    let uploadPredictDf = document.getElementById('uploadPredictDf')
    let predictionResults = document.getElementById('predictionResults')

    //const predictFile = document.getElementById('predictFile').files[0];
    const formData = new FormData(predictionForm);
    formData.append('indicators', 'indicators')
    const resultTimestamp = formatDateTimeForFilename() 
    const predictionDownloadName = `predictions_${resultTimestamp}.csv`

    try{
        const response = await fetch('/predict', {
            method: 'POST',
            headers: runHeader(runsOfPage.model),
            body: formData,
        });
        let data = await response.json();
        if (response.ok === true) {
            keepFileMarks(data);
            const query = (name) => fileQuery(name, data.run_id);
            predictionErrorDiv.classList.add('hidden')
            predictionResults.classList.remove('hidden')
            // The prediction column is named Predicted_<target column> in the CSV. On the
            // page it reads "Predicted <target column>", and "Cluster" for a cluster model.
            const isCluster = data.model_type === 'cluster';
            const summary = (data.summary || []).map(row => (
                row && typeof row.column === 'string' && row.column.startsWith('Predicted_')
                    ? { ...row, column: isCluster ? 'Cluster' : `Predicted ${row.column.slice('Predicted_'.length)}` } : row));
            const preview = data.predictions_preview || {};
            const trainingViz = data.training_visualization;
            const trainingVizVersion = data.training_visualization_version || Date.now();
            const inferenceViz = data.inference_visualization;
            const inferenceVizVersion = data.inference_visualization_version || Date.now();
            let trainingVizUrl = '';
            let trainingPerfUrl = '';
            let inferenceVizUrl = ''; // server-regenerated plot with train + test + inference points (no overlay)
            if (trainingViz) {
                const base = withApiRoot('/user-visualizations/' + trainingViz);
                const cacheQuery = '?v=' + encodeURIComponent(trainingVizVersion) + '&t=' + Date.now() + query('');
                trainingVizUrl = base + cacheQuery;
                let predActualName = trainingViz;
                const modelTypeForPerf = data.model_type || 'regression';
                if (modelTypeForPerf === 'regression') {
                    predActualName = predActualName
                        .replace('target_plot_1_advanced', 'target_plot_pred_actual_1_advanced')
                        .replace('target_plot_1', 'target_plot_pred_actual_1');
                }
                trainingPerfUrl = withApiRoot('/user-visualizations/' + predActualName) + cacheQuery;
            }
            if (inferenceViz) {
                inferenceVizUrl = withApiRoot('/user-visualizations/' + inferenceViz) + '?v=' + encodeURIComponent(inferenceVizVersion) + '&t=' + Date.now() + query(inferenceViz);
            }

            let summaryTableHtml = '';
            if (summary.length > 0) {
                const numericKeys = ['column', 'n', 'min', '50', 'mean', 'max'];
                const hasNumeric = summary.some(row => row.mean != null || row.min != null);
                if (hasNumeric) {
                    summaryTableHtml = `
                        <table class="stats-table model-stats-table">
                            <thead><tr>${numericKeys.map(k => `<th>${k === '50' ? 'median' : k}</th>`).join('')}</tr></thead>
                            <tbody>
                                ${summary.filter(r => r.mean != null || r.min != null).map(row => `
                                    <tr>${numericKeys.map(k => `<td>${row[k] != null ? (typeof row[k] === 'number' ? (k === 'n' ? String(Math.round(row[k])) : minusSign(Number(row[k]).toFixed(3))) : escapeHtml(String(row[k]))) : ''}</td>`).join('')}</tr>
                                `).join('')}
                            </tbody>
                        </table>`;
                } else {
                    summaryTableHtml = summary.map(row => `
                        <div style="margin-bottom: 12px;">
                            <strong>${escapeHtml(row.column)}</strong> (n=${row.n})
                            ${row.value_counts && row.value_counts.length ? `
                                <table class="stats-table model-stats-table" style="margin-top: 6px;">
                                    <tr><th>Value</th><th>Count</th></tr>
                                    ${row.value_counts.map(vc => `<tr><td>${escapeHtml(vc.value)}</td><td>${vc.count}</td></tr>`).join('')}
                                </table>
                            ` : ''}
                        </div>
                    `).join('');
                }
            } else {
                summaryTableHtml = '<p>No inference summary available.</p>';
            }

            const numericKeysForPanels = ['column', 'n', 'min', '50', 'mean', 'max'];
            const trainingSummaryForPanel = data.training_target_summary && data.training_target_summary.summary;
            function renderSummaryTable(rows, numericKeys) {
                if (!rows || rows.length === 0) return '<p>No data.</p>';
                const hasNumeric = rows.some(r => r.mean != null || r.min != null);
                if (hasNumeric) {
                    return `<table class="stats-table model-stats-table"><thead><tr>${numericKeys.map(k => `<th>${k === '50' ? 'median' : k}</th>`).join('')}</tr></thead><tbody>
                        ${rows.filter(r => r.mean != null || r.min != null).map(row => `
                            <tr>${numericKeys.map(k => `<td>${row[k] != null ? (typeof row[k] === 'number' ? (k === 'n' ? String(Math.round(row[k])) : minusSign(Number(row[k]).toFixed(3))) : escapeHtml(String(row[k]))) : ''}</td>`).join('')}</tr>
                        `).join('')}
                    </tbody></table>`;
                }
                return rows.map(row => `
                    <div class="inference-counts">
                        <strong>${escapeHtml(row.column)}</strong> (n=${row.n})
                        ${row.value_counts && row.value_counts.length ? `
                            <table class="stats-table model-stats-table"><tr><th>Value</th><th>Count</th></tr>
                                ${row.value_counts.map(vc => `<tr><td>${escapeHtml(vc.value)}</td><td>${vc.count}</td></tr>`).join('')}
                            </table>
                        ` : ''}
                    </div>
                `).join('');
            }
            const trainingSummaryTableHtml = trainingSummaryForPanel && trainingSummaryForPanel.length ? `
                <h3>Training target</h3>
                <div class="model-stats-table-wrapper">${renderSummaryTable(trainingSummaryForPanel, numericKeysForPanels)}</div>
            ` : '';
            const versioned = (name, version) => withApiRoot('/user-visualizations/' + name) + '?v=' + encodeURIComponent(version || Date.now()) + query(name);
            const mapUrl = data.map_visualization ? versioned(data.map_visualization, data.map_visualization_version) : '';
            const spreadUrl = data.spread_visualization ? versioned(data.spread_visualization, data.spread_visualization_version) : '';
            const perfUrl = trainingViz ? (trainingPerfUrl || trainingVizUrl) : '';
            const graphicChoices = [
                mapUrl ? { key: 'map', label: 'Feature space', url: mapUrl, alt: 'New rows on the first two principal components of the training features', note: data.model_type === 'cluster'
                    ? 'Training rows are gray and new rows are outlined, and new rows outside the training points are extrapolations.'
                    : 'Training rows are colored by the target and new rows are outlined, and new rows outside the training points are extrapolations.' } : null,
                inferenceVizUrl ? { key: 'measured', label: 'Predicted and measured values', url: inferenceVizUrl, alt: 'Predicted and measured values for the training, test, and new rows', note: 'New rows with a measured value in the file are plotted at that value with the 90% interval, and the right panel shows every new row.' } : null,
                spreadUrl ? { key: 'spread', label: 'Feature spread', url: spreadUrl, alt: 'Feature spread of training rows and new rows', note: 'Each feature in the training rows (filled) and the new rows (hatched).' } : null,
                perfUrl ? { key: 'performance', label: 'Model performance', url: perfUrl, alt: 'Training performance', note: 'Training and test performance of the model.' } : null,
            ].filter(Boolean);
            // A model from a model file: the server drew graphics that need no training rows.
            const fileModelGraphics = Array.isArray(data.file_model_graphics) ? data.file_model_graphics : [];
            fileModelGraphics.forEach((g) => {
                if (g && /^file_model_[a-z]+\.png$/.test(g.file || '')) {
                    graphicChoices.push({ key: String(g.key), label: String(g.label), url: versioned(g.file, g.version), alt: String(g.alt || g.label), note: String(g.note || '') });
                }
            });
            const fileModelLine = fileModelGraphics.length && graphicChoices.length
                ? '<p class="field-note" id="inferenceFileModelLine">No graphic shows training rows because the model file has none.</p>' : '';
            const graphicHtml = graphicChoices.length ? `
                <label for="inferenceGraphicSelect" class="sr-only">Graphic</label>
                <select id="inferenceGraphicSelect">
                    ${graphicChoices.map(g => `<option value="${g.key}">${escapeHtml(g.label)}</option>`).join('')}
                </select>
                <img id="inferenceGraphic" src="${graphicChoices[0].url}" alt="${escapeHtml(graphicChoices[0].alt)}" class="inference-model-graphic-img">
                <p class="field-note" id="inferenceGraphicNote">${escapeHtml(graphicChoices[0].note)}</p>
                ${fileModelLine}
            ` : (document.body.classList.contains('model-from-file')
                ? '<p class="field-note">No graphic, because the model file does not contain the training rows that the graphics show.</p>'
                : '<p class="field-note">No graphic for this run.</p>');
            const rowCount = summary.length && summary[0].n != null ? summary[0].n : null;

            // The file of this response. A later prediction of the session writes another file.
            const predictionFile = /^predictions_[0-9a-f]{16}\.csv$/.test(data.results_file || '') ? data.results_file : 'predictions.csv';
            predictionResults.innerHTML = `
                <div class="model-card inference-card">
                    <h2>Inference Results</h2>
                    <div class="run-notes" id="inferenceNotes">
                        <p class="run-note field-note" id="inferenceNoteLine"><span id="predictedRows">${rowCount != null ? `${rowCount} ${rowCount === 1 ? 'row' : 'rows'}` : 'The rows'} of <strong>${escapeHtml(data.filename || 'file')}</strong> ${rowCount === 1 ? 'was' : 'were'} predicted.</span></p>
                    </div>
                    <div class="inference-actions">
                        <a class="predictionresultButton export-button" href="${withApiRoot('/download/' + predictionFile)}?download_name=${encodeURIComponent(predictionDownloadName)}" onclick="return downloadFile('${predictionFile}', '${predictionDownloadName}')">Predictions CSV</a>
                        <button type="button" class="secondary-button" onclick="newPredict()">Predict another file</button>
                    </div>
                    <div class="inference-layout">
                        <section class="inference-graphic">
                            <h3>Graphics</h3>
                            ${graphicHtml}
                        </section>
                        <section class="inference-summary-section">
                            <h3>Predictions</h3>
                            <div class="model-stats-table-wrapper">${summaryTableHtml}</div>
                            ${trainingSummaryTableHtml}
                        </section>
                    </div>
                </div>
            `
            showPredictedRowsSentence(data.applicability_summary, data.uncertainty_summary)
            showDetectionLimitLine(data.detection_limits_note)
            showPastValuesLine(data.past_values_note)
            showCappingLine(data.outlier_capping_note)
            showPredictionNotes(data.prediction_notes)
            if (data.model_type !== 'cluster') showCheckBlock(data.check)
            // The example rows were drawn from a known species each, so the page can
            // say how many came back the way they were drawn. Only for those rows:
            // a person's own file has no key to compare against.
            if (window.digiterraExampleRows) {
                window.digiterraExampleRows = false
                showExampleRowAgreement(preview)
            }
            const graphicSelect = document.getElementById('inferenceGraphicSelect')
            if (graphicSelect) {
                graphicSelect.addEventListener('change', () => {
                    const g = graphicChoices.find(x => x.key === graphicSelect.value)
                    const img = document.getElementById('inferenceGraphic')
                    if (g && img) { img.src = g.url; img.alt = g.alt }
                    const noteEl = document.getElementById('inferenceGraphicNote')
                    if (g && noteEl) noteEl.textContent = g.note
                })
            }
            uploadPredictDf.classList.add('hidden')
        }
        else {
            predictionErrorDiv.classList.remove('hidden')
            // columnNamesHtml escapes the message
            const safeError = columnNamesHtml(data.error || 'Unknown error');
            predictionErrorDiv.innerHTML = `<p>Error: ${safeError}</p>`
            predictionResults.classList.add('hidden')
        }
    }
    catch (e) {
        predictionErrorDiv.classList.remove('hidden')
        // Sanitize error message to prevent XSS
        const safeError = escapeHtml(String(e));
        predictionErrorDiv.innerHTML = `<p>Error: ${safeError}</p>`
    }
    


});

// AutoML form submission handler
const automlForm = document.getElementById('automlForm');
if (automlForm) {
    automlForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (aRunIsGoingOn()) return;
        clearModeErrors();

        // AutoML mode is selected - trigger processForm submission with AutoML defaults
        // The processForm handler will detect AutoML mode and set appropriate defaults
        const automlModeRadio = document.getElementById('automlMode');
        if (automlModeRadio) {
            automlModeRadio.checked = true;
            switchModelingMode('automl');
        }
        
        // Check if processForm exists
        if (!processForm) {
            const errorDiv = getCachedElement('errorDiv');
            if (errorDiv) {
                showError(errorDiv, 'DiGiTerra has no model configuration. Configure the data first.');
                errorDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
            return;
        }
        
        // Disable the submit button and show initial status
        const submitButton = document.getElementById('automlSubmitButton');
        if (submitButton) {
            submitButton.disabled = true;
            submitButton.textContent = 'Running AutoML...';
        }
        
        // Show loading indicator immediately with enhanced visibility
        const automlLoading = document.getElementById('automlLoading');
        if (automlLoading) {
            automlLoading.classList.remove('hidden');
            automlLoading.style.display = 'block';
            automlLoading.innerHTML = `
                <div style="padding: 24px; background-color: #fff3cd; border: 2px solid #ffc107; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                    <p style="font-size: 1.3em; font-weight: 700; margin-bottom: 12px; color: #856404; display: flex; align-items: center; gap: 10px;">
                        <span>AutoML is running...</span>
                    </p>
                    <p style="color: #856404; margin-bottom: 16px; font-size: 1.05em;">Setting up automated model selection and optimization, which may take several hours for large datasets.</p>
                    <div class="spinner" style="margin: 0 auto; border-top-color: #856404;"></div>
                    <p style="color: var(--app-muted); margin-top: 16px; font-size: 0.95em; font-style: italic;">Progress updates will appear here as AutoML evaluates different models and configurations.</p>
                </div>
            `;
        }
        
        // Show stop button
        const stopButton = document.getElementById('stopAutomlButton');
        if (stopButton) stopButton.style.display = 'inline-block';
        
        // Programmatically trigger the processForm submission
        // processForm will detect AutoML mode and set defaults
        const submitEvent = new Event('submit', { bubbles: true, cancelable: true });
        processForm.dispatchEvent(submitEvent);
        
        // Note: Button will be re-enabled by processForm handler when complete or on error
    });
}

// Advanced Optimization forms (unified Modeling tab + legacy full-page panel) — same training flow as processForm
function wireAdvancedOptimizationFormSubmit(form) {
    if (!form) return;
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (aRunIsGoingOn()) return;
        clearModeErrors();

        // Switch to Advanced mode if not already selected
        const advancedModeRadio = document.getElementById('advancedMode');
        if (advancedModeRadio && !advancedModeRadio.checked) {
            advancedModeRadio.checked = true;
            switchModelingMode('advanced');
        }

        // Check if a model has been selected
        const advancedNModels = getCachedElement('advancedNModels');
        const advancedClModels = getCachedElement('advancedClModels');
        const advancedClassModels = getCachedElement('advancedClassModels');

        const selectedModel = advancedNModels?.value || advancedClModels?.value || advancedClassModels?.value;

        if (!selectedModel) {
            const errorDiv = getCachedElement('errorDiv');
            if (errorDiv) {
                showError(errorDiv, 'Select a model before you run with advanced options.');
                errorDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
            return;
        }

        if (!processForm) {
            const errorDiv = getCachedElement('errorDiv');
            if (errorDiv) {
                showError(errorDiv, 'DiGiTerra has no model configuration. Configure the data first.');
                errorDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
            return;
        }

        const submitEvent = new Event('submit', { bubbles: true, cancelable: true });
        processForm.dispatchEvent(submitEvent);
        // The button works again when the run ends, or now when a check on the page refused the run.
        syncRunLock();
    });
}
wireAdvancedOptimizationFormSubmit(document.getElementById('advancedOptimizationForm'));
wireAdvancedOptimizationFormSubmit(document.getElementById('advancedOptimizationLegacyForm'));


/* A model file is opened in two steps where the server allows it (desktop builds).
   The first step sends the file to POST /inspect-bundle, which reads the run record
   alone, and the page shows what the record states. The second step, on the click of
   Open This Model, sends the file to POST /import-bundle, which reads the model. A
   file from another copy of DiGiTerra is read only when the page sends accept_other. */
const SHARED_MODEL_TASK = { regression: 'a number', classification: 'a class', cluster: 'a cluster number' };

function sharedModelNumber(value) {
    if (typeof value !== 'number' || !isFinite(value)) return String(value);
    return String(Number(value.toPrecision(4)));
}

function sharedModelColumnRow(input) {
    let kind = '';
    let values = '';
    if (input.kind === 'number') {
        kind = 'Number';
        values = `${sharedModelNumber(input.min)} to ${sharedModelNumber(input.max)}`;
    } else if (input.kind === 'category') {
        kind = 'Category';
        const listed = (input.levels || []).join(', ');
        const more = input.level_count > (input.levels || []).length ? `, and ${input.level_count - input.levels.length} more` : '';
        values = listed + more;
    } else {
        kind = 'Not stated';
    }
    return `<tr><th scope="row">${escapeHtml(String(input.name))}</th><td>${escapeHtml(kind)}</td><td>${escapeHtml(values)}</td></tr>`;
}

/* The sender line of a summary. The state comes from the check of the sender
   signature on the server; a name from the file is a claim of the file. */
/* What a signature of the file covers. A file of the current version lists the
   hash of each file of the zip in the signed run record. A file of an earlier
   version lists the hash of the model alone. */
function sharedModelScope(summary) {
    return summary.members && summary.members.listed
        ? { are: 'the contents are', tail: '' }
        : { are: 'the model and the run record are', tail: ' The file is from an earlier version of DiGiTerra, whose signature does not cover the model card page or an added file.' };
}

function sharedModelSenderHtml(summary, loaded) {
    const sender = summary.sender || { state: 'none' };
    const scope = sharedModelScope(summary);
    if (summary.members && summary.members.problem) {
        return `${escapeHtml(String(summary.members.problem))} The zip was changed after the file was written.`;
    }
    if (summary.origin === 'this_altered') {
        return 'This copy of DiGiTerra wrote the file, but the run record was changed afterwards.';
    }
    const code = sender.code ? escapeHtml(String(sender.code)) : '';
    const name = sender.name ? escapeHtml(String(sender.name)) : '';
    if (sender.state === 'trusted') {
        return `<strong>${name || 'Trusted sender'}</strong> (code ${code}) is on the trusted list, and ${scope.are} unchanged since this sender wrote the file.${scope.tail}`;
    }
    if (sender.state === 'own') return `This copy of DiGiTerra wrote the file (sender code ${code}), and ${scope.are} unchanged.${scope.tail}`;
    if (sender.state === 'unknown') {
        const stated = name ? `The file gives the name ${name}, and` : 'The file gives no name, and';
        const trust = loaded ? '' : `
            <details class="app-details shared-model-trust"><summary>Add this sender to the trusted list</summary>
                <label for="trustSenderName">Name for the trusted list</label>
                <input type="text" id="trustSenderName" maxlength="80" value="${name}">
                <button type="button" id="trustSenderButton">Trust This Sender</button>
                <span class="field-note">Compare the code with the sender by phone or in person first. The Share This Model window on the sender’s computer shows the same code.</span>
            </details>`;
        return `Not confirmed, because sender code <strong>${code}</strong> is not on the trusted list. ${stated} ${scope.are} unchanged since the file was signed.${scope.tail}${trust}`;
    }
    if (sender.state === 'invalid') {
        return 'The sender signature does not match because the file was changed after signing.';
    }
    if (sender.state === 'unavailable') return 'This copy cannot check sender signatures, because the cryptography package is not installed.';
    return 'Without a sender signature, DiGiTerra cannot confirm who wrote the file or that the contents are unchanged.';
}

/* The summary of a run record as HTML. Every value from the file is escaped. */
/** The column names of the record, which is not the record of the uploaded table. */
function sharedModelNames(summary) {
    return [...(summary.inputs || []).map((input) => input.name), ...(summary.targets || [])];
}

function sharedModelSummaryHtml(summary, loaded) {
    const targets = (summary.targets || []).join(', ');
    const units = summary.units ? ` (${summary.units})` : '';
    const task = SHARED_MODEL_TASK[summary.problem_type] || 'a value';
    // The Sender row states who signed the file, so the line under the table repeats that only without the row.
    const senderRow = summary.shared || (summary.sender && summary.sender.state !== 'none');
    // The first rows stay in view. The others are in a part that opens on a click.
    const first = [];
    const rows = [];
    const line = (term, text) => `<dt>${escapeHtml(term)}</dt><dd>${text}</dd>`;
    const row = (term, text) => rows.push(line(term, text));
    const predicts = summary.problem_type === 'cluster'
        ? 'A cluster number for each new row'
        : `${escapeHtml(targets || 'the target')}${escapeHtml(units)}, ${escapeHtml(task)} for each new row`;
    first.push(line('Predicts', predicts));
    const outputs = (summary.outputs || []).filter((o) => o && o.kind);
    outputs.forEach((o) => {
        if (o.kind === 'category') {
            const more = o.level_count > (o.levels || []).length ? `, and ${o.level_count - o.levels.length} more` : '';
            row(`Classes of ${o.name}`, escapeHtml((o.levels || []).join(', ') + more));
        } else if (o.kind === 'number') {
            row(`Range of ${o.name}`, `${escapeHtml(sharedModelNumber(o.min))} to ${escapeHtml(sharedModelNumber(o.max))}${escapeHtml(units)} in the model development file`);
        }
    });
    row('Model', `${escapeHtml(String(summary.estimator || summary.name || ''))}`);
    if (senderRow) first.push(line('Sender', sharedModelSenderHtml(summary, loaded)));
    const trained = [];
    if (summary.training_rows) trained.push(`${Number(summary.training_rows).toLocaleString()} training rows`);
    if (summary.file_name) trained.push(`file ${summary.file_name}`);
    if (summary.created_at) trained.push(String(summary.created_at).slice(0, 10));
    if (summary.digiterra) trained.push(`DiGiTerra ${summary.digiterra}`);
    if (trained.length) row('Trained', escapeHtml(trained.join(', ')));
    const scores = (summary.metrics || []).filter((m) => m && m.value !== null && m.value !== undefined && !/rows/i.test(m.label));
    if (scores.length) {
        // Without a verified sender, no check here covers the scores of the record.
        const state = summary.sender ? summary.sender.state : 'none';
        const verified = summary.origin === 'this' || state === 'trusted' || state === 'own';
        const claim = verified ? '' : ' <strong>These scores are only what the file claims, because the sender is not verified.</strong>';
        row('Scores of the run', escapeHtml(scores.map((m) => `${m.label} ${minusSign(m.value)}`).join('; ')) + claim);
    }
    const base = summary.baseline;
    if (base && base.metric) {
        row('Baseline', `${escapeHtml(String(base.description || 'The baseline'))} scores ${escapeHtml(minusSign(base.baseline_value))} ${escapeHtml(String(base.metric))} on the test set, and the model scores ${escapeHtml(minusSign(base.model_value))}.`);
    }
    if (summary.target_transform && summary.target_transform !== 'none') {
        row('Target scale', `The model was fitted to the ${escapeHtml(String(summary.target_transform))} of the target, but the predictions are in the units of the target.`);
    }
    const boxes = [];
    if (summary.note) {
        boxes.push(`<div class="shared-model-note"><strong>Note from the sender.</strong> ${escapeHtml(summary.note)}</div>`);
    }
    if (summary.forced || (summary.blocking || []).length) {
        boxes.push(`<div class="run-note-box shared-model-block"><strong>Trained past a blocking data check.</strong> ${escapeHtml((summary.blocking || []).join(' '))}</div>`);
    }
    const warned = summary.warning_rows || [];
    const noted = summary.note_rows || [];
    if (warned.length || noted.length) {
        boxes.push(findingsTable(warned, noted, (text) => columnNamesHtml(text, sharedModelNames(summary))));
    }
    if ((summary.package_drift || []).length) {
        boxes.push(`<div class="run-note-box shared-model-warn"><strong>Package versions differ from the run.</strong> ${escapeHtml(summary.package_drift.join(', '))}. Predictions can differ in the last digits.</div>`);
    }
    const inputs = summary.inputs || [];
    const fileColumns = Array.isArray(summary.file_columns) ? summary.file_columns.map(String) : [];
    const stated = inputs.some((i) => i.kind === 'number' || i.kind === 'category');
    const table = inputs.length ? `
        <details class="app-details shared-model-part"><summary>Columns that a prediction file needs (${fileColumns.length || inputs.length})</summary>
        ${fileColumns.length ? `<p class="field-note">${escapeHtml(fileColumns.join(', '))}. DiGiTerra computes the feature columns below from the earlier readings in the file.</p>
        <h4>Feature columns of the model (${inputs.length})</h4>` : ''}
        <div class="shared-model-columns" tabindex="0" role="region" aria-label="Columns that a prediction file needs">
        <table>
            <thead><tr><th scope="col">Column name</th><th scope="col">Kind</th><th scope="col">Values in the model development file</th></tr></thead>
            <tbody>${inputs.map(sharedModelColumnRow).join('')}</tbody>
        </table></div>
        <p class="field-note">${stated ? 'The column names must match, and other columns are ignored. A row outside these ranges is still predicted, but marked.' : 'The column names must match, and other columns are ignored. The version of DiGiTerra that wrote this file did not record the ranges.'}</p></details>` : '';
    const origin = summary.origin === 'other'
        ? `<p class="shared-model-origin">From another copy of DiGiTerra. This summary is only what the file states.${senderRow ? '' : ' DiGiTerra cannot confirm who wrote the file.'} Model types outside the allowed list are refused.</p>`
        : (summary.origin === 'this' && !(summary.members && summary.members.problem)
            ? `<p class="shared-model-origin">This copy of DiGiTerra wrote the file, and ${sharedModelScope(summary).are} unchanged.${sharedModelScope(summary).tail}</p>`
            : '');
    const title = loaded ? 'Model in use' : 'Summary of the file';
    return `
        <div class="shared-model-summary">
            <h4 class="shared-model-title">${title}</h4>
            ${boxes.join('')}
            <dl class="run-summary">${first.join('')}</dl>
            <details class="app-details shared-model-part"><summary>Model and scores</summary><dl class="run-summary">${rows.join('')}</dl></details>
            ${table}
            ${loaded ? '' : origin}
        </div>`;
}

(function wireSharedModel() {
    const panel = document.getElementById('sharedModelPanel');
    const details = document.getElementById('sharedModelDetails');
    const input = document.getElementById('bundleFile');
    const preview = document.getElementById('sharedModelPreview');
    const status = document.getElementById('importBundleStatus');
    const card = document.getElementById('loadedModelCard');
    const predictForm = document.getElementById('uploadPredictDf');
    const noModel = document.getElementById('noModelNote');
    const welcomeAction = document.getElementById('openSharedModelAction');
    const welcomeButton = document.getElementById('openSharedModelButton');
    if (!panel || !input) return;
    let allowed = false;
    // Set by the welcome button until the Inference view closes.
    let openRequested = false;

    const post = (url, extra) => {
        const body = new FormData();
        body.append('bundle', input.files[0]);
        Object.keys(extra || {}).forEach((k) => body.append(k, extra[k]));
        const headers = typeof csrfToken === 'function' ? { 'X-DiGiTerra-CSRF': csrfToken() } : {};
        return fetch(url, { method: 'POST', body, headers });
    };

    // The page shows the prediction upload when the session has a model, and the
    // model file panel alone when it has none.
    const showState = (state) => {
        const hasModel = !!(state && state.has_model);
        const loaded = !!(state && state.loaded);
        if (predictForm) predictForm.classList.toggle('hidden-no-model', !hasModel);
        if (noModel) noModel.classList.toggle('hidden', hasModel || allowed);
        if (card) {
            card.classList.toggle('hidden', !loaded);
            card.innerHTML = loaded ? sharedModelSummaryHtml(state.summary, true)
                + `<p class="shared-model-template"><a href="/model-template.csv?${fileQuery('', runsOfPage.model)}" download>`
                + 'Download a blank template (CSV)</a> with the column names of this model.</p>' : '';
        }
        // A model trained in this session needs no model file, so the part is not on the
        // page. The welcome button shows the part also with a trained model.
        panel.classList.toggle('hidden', !allowed || (hasModel && !loaded && !openRequested));
        if (details && !hasModel) details.open = true;
        document.body.classList.toggle('model-from-file', loaded);
        // The rail names the model in use.
        window.loadedSharedModel = loaded ? state.summary : null;
        if (typeof window.refreshWhatIf === 'function') window.refreshWhatIf();
        if (typeof narrativeSync === 'function') narrativeSync();
    };

    const refresh = () => fetch('/loaded-model')
        .then((r) => r.json())
        .then((state) => { pageUsesSessionModel(state); showState(state); })
        .catch(() => {});
    window.refreshSharedModelState = refresh;

    fetch('/import-bundle')
        .then((r) => r.json())
        .then((answer) => {
            allowed = !!(answer && answer.allowed);
            if (!allowed) return;
            if (welcomeAction) welcomeAction.classList.remove('hidden');
        })
        .catch(() => {})
        .finally(refresh);

    // The state is read again each time the Inference view opens, because a run on
    // the Modeling page gives the session a model.
    const host = document.getElementById('predictionDiv');
    if (host) {
        new MutationObserver(() => {
            if (host.classList.contains('hidden')) openRequested = false;
            else refresh();
        })
            .observe(host, { attributes: true, attributeFilter: ['class'] });
    }

    if (welcomeButton) {
        welcomeButton.addEventListener('click', () => {
            if (typeof showTab === 'function') showTab('historic');
            openRequested = true;
            panel.classList.remove('hidden');
            if (details) details.open = true;
            input.focus();
        });
    }

    // The summary of the chosen file, with the button that opens the model when
    // this copy opens such a file.
    const renderPreview = (data) => {
        const invalid = data.summary.sender && data.summary.sender.state === 'invalid';
        const changed = data.summary.origin === 'this_altered' || !!(data.summary.members && data.summary.members.problem);
        if (invalid || changed || (data.summary.origin === 'other' && !data.other_allowed)) {
            preview.innerHTML = sharedModelSummaryHtml(data.summary, false);
            status.textContent = invalid
                ? 'This file is not opened, because the sender signature does not match.'
                : (changed
                    ? 'This file is not opened, because the contents were changed after the file was written.'
                    : 'This file is not opened, because this installation accepts only model files with its own signing key.');
            return;
        }
        preview.innerHTML = sharedModelSummaryHtml(data.summary, false)
            + '<div class="shared-model-actions"><button type="button" class="success-button" id="openSharedModelConfirm">Open This Model</button></div>';
        const confirm = document.getElementById('openSharedModelConfirm');
        confirm.dataset.origin = data.summary.origin || '';
        confirm.focus();
    };

    const trustedDetails = document.getElementById('trustedSendersDetails');
    const trustedList = document.getElementById('trustedSendersList');
    const refreshTrusted = () => {
        if (!trustedList) return;
        fetch('/trusted-senders').then((r) => r.json()).then((answer) => {
            const senders = (answer && answer.senders) || [];
            trustedList.innerHTML = senders.length
                ? senders.map((entry) => `<li><strong>${escapeHtml(String(entry.name || 'No name'))}</strong>, code ${escapeHtml(String(entry.code))}, added ${escapeHtml(String(entry.added || '').slice(0, 10))} <button type="button" class="trusted-sender-remove" data-code="${escapeHtml(String(entry.code))}">Remove</button></li>`).join('')
                : '<li>The trusted list is empty.</li>';
        }).catch(() => {});
    };
    if (trustedDetails) trustedDetails.addEventListener('toggle', () => { if (trustedDetails.open) refreshTrusted(); });
    if (trustedList) {
        trustedList.addEventListener('click', async (event) => {
            const button = event.target.closest('.trusted-sender-remove');
            if (!button) return;
            const headers = { 'Content-Type': 'application/json' };
            if (typeof csrfToken === 'function') headers['X-DiGiTerra-CSRF'] = csrfToken();
            await fetch('/forget-sender', { method: 'POST', headers, body: JSON.stringify({ code: button.dataset.code }) }).catch(() => {});
            refreshTrusted();
        });
    }

    input.addEventListener('change', async () => {
        preview.innerHTML = '';
        status.textContent = '';
        if (!input.files || !input.files.length) return;
        status.textContent = 'Reading the file...';
        try {
            const response = await post('/inspect-bundle');
            const data = await response.json();
            if (!response.ok) {
                status.textContent = data.error || 'DiGiTerra cannot read the model file.';
                return;
            }
            status.textContent = '';
            renderPreview(data);
        } catch (err) {
            status.textContent = 'DiGiTerra cannot read the model file.';
        }
    });

    preview.addEventListener('click', async (event) => {
        const trustButton = event.target.closest('#trustSenderButton');
        if (trustButton && input.files && input.files.length) {
            trustButton.disabled = true;
            try {
                const nameField = document.getElementById('trustSenderName');
                const response = await post('/trust-sender', { name: nameField ? nameField.value : '' });
                const data = await response.json();
                if (!response.ok) {
                    status.textContent = data.error || 'DiGiTerra did not add the sender.';
                    trustButton.disabled = false;
                    return;
                }
                renderPreview(data);
                if (trustedDetails && trustedDetails.open) refreshTrusted();
            } catch (err) {
                status.textContent = 'DiGiTerra did not add the sender.';
                trustButton.disabled = false;
            }
            return;
        }
        const button = event.target.closest('#openSharedModelConfirm');
        if (!button || !input.files || !input.files.length) return;
        button.disabled = true;
        status.textContent = 'Loading the model...';
        try {
            const response = await post('/import-bundle', button.dataset.origin === 'other' ? { accept_other: '1' } : {});
            const data = await response.json();
            if (!response.ok) {
                status.textContent = data.error || 'DiGiTerra cannot load the model file.';
                button.disabled = false;
                return;
            }
            // The files of the earlier run are removed on the server, so its results go too.
            if (typeof clearModelResults === 'function') clearModelResults();
            runsOfPage.results = '';
            pageHasModel(data.run);
            if (typeof resetInferenceUI === 'function') resetInferenceUI();
            preview.innerHTML = '';
            input.value = '';
            status.textContent = '';
            if (details) details.open = false;
            showState({ has_model: true, loaded: true, summary: data.summary });
            const predictInput = document.getElementById('predictFile');
            if (predictInput) predictInput.focus();
        } catch (err) {
            status.textContent = 'DiGiTerra cannot load the model file.';
            button.disabled = false;
        }
    });
})();


/* Share This Model: the dialog lists the contents of the file, takes a note, and
   links to GET /export-bundle?share=1. */
(function wireShareModel() {
    const popup = document.getElementById('sharePopup');
    if (!popup) return;
    const link = document.getElementById('shareDownloadLink');
    const note = document.getElementById('shareNote');
    const plots = document.getElementById('sharePlots');
    const plotsLabel = document.getElementById('sharePlotsLabel');
    const warning = document.getElementById('shareRowsWarning');
    const reveals = document.getElementById('shareReveals');
    const senderName = document.getElementById('shareSender');
    const senderCode = document.getElementById('shareSenderCode');
    let opener = null;
    keepTabInside(popup);
    const setLink = () => {
        const query = new URLSearchParams({ share: '1' });
        if (runsOfPage.results) query.set('run', runsOfPage.results);
        if (note.value.trim()) query.set('note', note.value.trim());
        if (plots.checked) query.set('plots', '1');
        if (senderName && senderName.value.trim()) query.set('sender', senderName.value.trim());
        link.setAttribute('href', withApiRoot(`/export-bundle?${query.toString()}`));
    };
    const close = () => {
        popup.style.display = 'none';
        if (opener && document.contains(opener)) opener.focus();
    };
    if (senderName) {
        try { senderName.value = window.localStorage.getItem('digiterra-sender-name') || ''; } catch (e) { /* storage blocked */ }
        senderName.addEventListener('input', () => {
            try { window.localStorage.setItem('digiterra-sender-name', senderName.value.trim()); } catch (e) { /* storage blocked */ }
            setLink();
        });
    }
    note.addEventListener('input', setLink);
    plots.addEventListener('change', setLink);
    document.getElementById('shareCloseButton').addEventListener('click', close);
    let saving = false;
    link.addEventListener('click', async (event) => {
        const api = window.pywebview && window.pywebview.api;
        if (!api || !api.save_file) return;
        event.preventDefault();
        if (saving) return;
        saving = true;
        try {
            const answer = await saveMadeFile(link.getAttribute('href'), 'model_bundle.zip');
            if (answer && answer.saved) {
                close();
                showSaveNotice(answer.message || 'The model file was saved.', false);
            } else {
                showSaveAnswer(answer);
            }
        } catch (error) {
            console.error('Error saving the model file:', error);
            showSaveNotice('DiGiTerra could not save the file. Select another folder and save again.', true);
        } finally {
            saving = false;
        }
    });
    popup.addEventListener('click', (event) => { if (event.target === popup) close(); });
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && popup.style.display === 'flex') close();
    });
    document.addEventListener('click', async (event) => {
        const button = event.target.closest ? event.target.closest('.share-model-button') : null;
        if (!button) return;
        opener = button;
        warning.classList.add('hidden');
        warning.textContent = '';
        reveals.innerHTML = '';
        plots.checked = false;
        setLink();
        try {
            const response = await fetch('/share-info', { headers: runHeader(runsOfPage.results) });
            const info = await response.json();
            if (info.model_changed) {
                showSaveNotice(info.error, true);
                return;
            }
            if (response.ok) {
                if (senderCode) {
                    senderCode.textContent = info.sender_code
                        ? `Sender code of this copy: ${info.sender_code}, which the recipient also sees before opening the model.`
                        : 'The file will have no sender signature, because either the cryptography package is not installed or the sender key file cannot be written.';
                }
                const needs = info.needs || {};
                document.getElementById('shareNeeds').textContent = `The recipient needs DiGiTerra${needs.version ? ` ${needs.version} or later` : ''}`
                    + `${needs.addon ? ` with the ${needs.addon} library` : ''}. The steps, this code, and the columns for new rows are in model_card.html in the file.`.replace('this code, ', info.sender_code ? 'this code, ' : '');
                reveals.innerHTML = (info.reveals || []).map((line) => `<li>${escapeHtml(line)}</li>`).join('');
                plotsLabel.classList.toggle('hidden', !info.plots_available);
                const held = info.training_rows_in_model;
                if (held && held.rows) {
                    warning.textContent = `This model keeps ${Number(held.rows).toLocaleString()} rows of the training data, `
                        + 'so anyone who receives the file can read the feature values of those rows.';
                    warning.classList.remove('hidden');
                }
            }
        } catch (err) {
            // The dialog still opens; the file is written on the click of the link.
        }
        popup.style.display = 'flex';
        note.focus();
    });
})();


/* How many of the example rows came back as the species they were drawn from.

   penguins_new_key.csv holds one species per row_id, and predictions.csv keeps the
   order of the file it scored, so the two line up row for row. The count is a
   sanity check on the run rather than a score: the rows are synthetic. */
async function showExampleRowAgreement(preview) {
    try {
        const predictedKey = Object.keys(preview).find((k) => k.startsWith('Predicted_'))
        if (!predictedKey) return
        const predicted = preview[predictedKey]
        const response = await fetch(`${API_ROOT}/example-data/penguins_new_key.csv`)
        if (!response.ok) return
        const rows = (await response.text()).trim().split('\n').slice(1)
        const expected = rows.map((line) => line.split(',')[1].trim())
        if (!expected.length || expected.length !== predicted.length) return
        let agree = 0
        for (let i = 0; i < expected.length; i += 1) {
            if (String(predicted[i]).trim() === expected[i]) agree += 1
        }
        const host = inferenceNoteHost()
        if (!host) return
        const line = document.createElement('span')
        line.id = 'exampleRowAgreement'
        line.textContent = `The prediction matches the species used to generate the row in ${agree} of ${expected.length} rows.`
        host.appendChild(line)
    } catch (err) {
        console.error('Could not compare the example rows with the key:', err)
    }
}


/* The run notes on the Inference page are one paragraph; each helper adds a sentence. */
function inferenceNoteHost() {
    return document.getElementById('inferenceNoteLine')
}

/** One line when values below a detection limit were replaced in the new rows. */
function showDetectionLimitLine(note) {
    if (!note) return
    const host = inferenceNoteHost()
    if (!host) return
    const line = document.createElement('span')
    line.id = 'detectionLimitSummary'
    line.innerHTML = columnNamesHtml(note)
    host.appendChild(line)
}

/** One line when the past-value columns of the model were made from the rows of the file. */
function showPastValuesLine(note) {
    if (!note) return
    const host = inferenceNoteHost()
    if (!host) return
    const line = document.createElement('span')
    line.id = 'pastValuesSummary'
    line.innerHTML = columnNamesHtml(note)
    host.appendChild(line)
}

/** One line when outlier capping of the training run limited values in the new rows. */
function showCappingLine(note) {
    if (!note) return
    const host = inferenceNoteHost()
    if (!host) return
    const line = document.createElement('span')
    line.id = 'outlierCappingSummary'
    line.innerHTML = columnNamesHtml(note)
    host.appendChild(line)
}

/** One line for each note on how the predictions of this request were made. */
function showPredictionNotes(notes) {
    const host = inferenceNoteHost()
    if (!host || !Array.isArray(notes)) return
    notes.forEach((note) => {
        const line = document.createElement('span')
        line.className = 'prediction-note'
        line.innerHTML = columnNamesHtml(note)
        host.appendChild(line)
    })
}

/* How much to trust a single prediction, as a part of a sentence: the interval's half-width for a
   regression run, or the least confident prediction for a classifier. */
function uncertaintyWords(summary) {
    if (!summary) return ''
    if (summary.kind === 'interval' && summary.half_width !== null && summary.half_width !== undefined) {
        const units = summary.units ? ` ${summary.units}` : ''
        return `the ${summary.coverage}% prediction interval is ±${summary.half_width.toPrecision(3)}${units}`
    } else if (summary.kind === 'interval_factor' && summary.factor) {
        return `the ${summary.coverage}% prediction interval is the prediction divided and multiplied by ${summary.factor.toPrecision(3)}`
    } else if (summary.kind === 'probability' && summary.lowest !== null && summary.lowest !== undefined) {
        return `the lowest class probability is ${summary.lowest.toFixed(3)}`
    }
    return ''
}

/* The first sentence: the rows, how many of them rest on data the model has seen, and the uncertainty.
   A model answers for any row whose columns parse, and nothing else on the page separates a
   prediction on familiar data from one on a row nothing like it. */
function showPredictedRowsSentence(applicability, uncertainty) {
    const line = document.getElementById('predictedRows')
    if (!line) return
    const known = applicability && applicability.rows ? applicability : null
    const words = uncertaintyWords(uncertainty)
    if (known && (known.novel > 0 || known.out_of_range > 0)) {
        // Rows the model has not seen the like of are a true warning.
        const parts = []
        if (known.novel > 0) parts.push(`${known.novel} ${known.novel === 1 ? 'is' : 'are'} unlike the model development data`)
        if (known.out_of_range > 0) {
            parts.push(`${known.out_of_range} ${known.out_of_range === 1 ? 'has' : 'have'} a value outside the range of the model development data`)
        }
        const file = line.querySelector('strong')
        line.replaceChildren(`Warning: Of the ${known.rows} predicted ${known.rows === 1 ? 'row' : 'rows'} of `, file,
            `, ${parts.join(', and ')}.${words ? ` ${words[0].toUpperCase()}${words.slice(1)}.` : ''}`)
        inferenceNoteHost().classList.add('run-note-warn')
        return
    }
    const parts = [known ? 'all values are within the range of the model development data' : '', words].filter(Boolean)
    if (parts.length === 0) return
    const last = line.lastChild
    last.textContent = last.textContent.replace(/\.$/, '')
    line.append(`${parts.length === 2 ? `, ${parts[0]}` : ''}, and ${parts[parts.length - 1]}.`)
}


/* The check against measured values. A file that carries the target column (or the
   target name with _measured, _true or _actual) is scored against it here; a file
   without one is scored blind, and one line says which column would make the check.
   Both are ordinary uses: the person decides whether the answers travel with the
   rows. */
function showCheckBlock(check) {
    const host = document.querySelector('.inference-summary-section')
    if (!host || !check) return
    const block = document.createElement('div')
    block.id = 'inferenceCheck'
    block.className = 'inference-check'
    const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]))
    if (!check.found) {
        const names = (check.accepted || []).slice(0, 2).map((n) => `<code>${esc(n)}</code>`).join(' or ')
        const notes = inferenceNoteHost()
        if (!notes) return
        const span = document.createElement('span')
        span.id = 'inferenceCheck'
        span.innerHTML = `The file has no measured values, and a column named ${names} is needed to score the predictions.`
        notes.appendChild(span)
        return
    }
    // The note that says there are no true labels no longer applies.
    const note = document.querySelector('.inference-classification-note')
    if (note) note.remove()
    const dropped = check.dropped ? ` ${check.dropped} row${check.dropped === 1 ? '' : 's'} without both values left out.` : ''
    let body = ''
    if (check.error) {
        body = `<p class="field-note">${esc(check.error)}</p>`
    } else if (check.kind === 'regression') {
        const f = (v, d = 3) => (v === null || v === undefined ? 'n/a' : minusSign(Number(v).toFixed(d)))
        body = `<table class="inference-check-table"><tbody>
            <tr><th>n</th><td>${check.n}</td></tr>
            <tr><th>R&sup2;</th><td>${f(check.r2)}</td></tr>
            <tr><th>RMSE</th><td>${f(check.rmse)}</td></tr>
            <tr><th>MAE</th><td>${f(check.mae)}</td></tr>
            <tr><th>Mean bias (predicted − measured)</th><td>${f(check.bias)}</td></tr>
        </tbody></table>`
    } else {
        const labels = check.labels || []
        const rows = (check.confusion || []).map((row, i) => `<tr><th>${esc(labels[i])}</th>${row.map((v, j) => `<td class="num${i === j ? ' diag' : ''}">${v}</td>`).join('')}</tr>`).join('')
        body = `<p>Accuracy ${(check.accuracy * 100).toFixed(1)}%, macro F1 ${Number(check.macro_f1).toFixed(3)} on ${check.n} rows.</p>
            <table class="inference-check-table confusion"><thead><tr><th>measured \\ predicted</th>${labels.map((l) => `<th>${esc(l)}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table>`
    }
    block.innerHTML = `<h3>Check against measured values</h3><p class="field-note">Column <code>${esc(check.column)}</code>.${dropped}</p>${body}`
    host.appendChild(block)
}
