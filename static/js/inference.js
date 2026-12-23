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
            body: formData,
        });
        let data = await response.json();
        if (response.ok === true) {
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
                const cacheQuery = '?v=' + encodeURIComponent(trainingVizVersion) + '&t=' + Date.now();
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
                inferenceVizUrl = withApiRoot('/user-visualizations/' + inferenceViz) + '?v=' + encodeURIComponent(inferenceVizVersion) + '&t=' + Date.now();
            }
            const modelType = data.model_type || 'regression';
            const modelTypeLabel = modelType === 'classification' ? 'Classification' : modelType === 'cluster' ? 'Clustering' : 'Regression';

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
                                    <tr>${numericKeys.map(k => `<td>${row[k] != null ? (typeof row[k] === 'number' ? (k === 'n' ? String(Math.round(row[k])) : Number(row[k]).toFixed(3)) : escapeHtml(String(row[k]))) : ''}</td>`).join('')}</tr>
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
                            <tr>${numericKeys.map(k => `<td>${row[k] != null ? (typeof row[k] === 'number' ? (k === 'n' ? String(Math.round(row[k])) : Number(row[k]).toFixed(3)) : escapeHtml(String(row[k]))) : ''}</td>`).join('')}</tr>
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
            const versioned = (name, version) => withApiRoot('/user-visualizations/' + name) + '?v=' + encodeURIComponent(version || Date.now());
            const mapUrl = data.map_visualization ? versioned(data.map_visualization, data.map_visualization_version) : '';
            const spreadUrl = data.spread_visualization ? versioned(data.spread_visualization, data.spread_visualization_version) : '';
            const perfUrl = trainingViz ? (trainingPerfUrl || trainingVizUrl) : '';
            const graphicChoices = [
                mapUrl ? { key: 'map', label: 'Feature space', url: mapUrl, alt: 'New rows on the first two principal components of the training features', note: data.model_type === 'cluster'
                    ? 'Training rows are gray and new rows are outlined. New rows outside the training points are extrapolations.'
                    : 'Training rows are colored by the target and new rows are outlined. New rows outside the training points are extrapolations.' } : null,
                inferenceVizUrl ? { key: 'measured', label: 'Predicted and measured values', url: inferenceVizUrl, alt: 'Predicted and measured values for the training, test, and new rows', note: 'New rows with a measured value in the file are drawn at that value with the 90% interval. The right panel shows every new row.' } : null,
                spreadUrl ? { key: 'spread', label: 'Feature spread', url: spreadUrl, alt: 'Feature spread of training rows and new rows', note: 'Each feature in the training rows (filled) and the new rows (hatched).' } : null,
                perfUrl ? { key: 'performance', label: 'Model performance', url: perfUrl, alt: 'Training performance', note: 'Training and test performance of the model.' } : null,
            ].filter(Boolean);
            const graphicHtml = graphicChoices.length ? `
                <label for="inferenceGraphicSelect" class="sr-only">Graphic</label>
                <select id="inferenceGraphicSelect">
                    ${graphicChoices.map(g => `<option value="${g.key}">${escapeHtml(g.label)}</option>`).join('')}
                </select>
                <img id="inferenceGraphic" src="${graphicChoices[0].url}" alt="${escapeHtml(graphicChoices[0].alt)}" class="inference-model-graphic-img">
                <p class="field-note" id="inferenceGraphicNote">${escapeHtml(graphicChoices[0].note)}</p>
            ` : '<p class="field-note">No graphic for this run.</p>';
            const rowCount = summary.length && summary[0].n != null ? summary[0].n : null;

            // The file of this response. A later prediction of the session writes another file.
            const predictionFile = /^predictions_[0-9a-f]{16}\.csv$/.test(data.results_file || '') ? data.results_file : 'predictions.csv';
            predictionResults.innerHTML = `
                <div class="model-card inference-card">
                    <h2>Inference Results</h2>
                    <div class="run-notes" id="inferenceNotes">
                        <p class="run-note field-note" id="inferenceNoteLine"><span>${rowCount != null ? `${rowCount} rows` : 'Rows'} of <strong>${escapeHtml(data.filename || 'file')}</strong> predicted (${escapeHtml(modelTypeLabel.toLowerCase())}).</span></p>
                    </div>
                    <div class="inference-actions">
                        <a href="${withApiRoot('/download/' + predictionFile)}?download_name=${encodeURIComponent(predictionDownloadName)}" onclick="return downloadFile('${predictionFile}', '${predictionDownloadName}')">
                            <button type="button" class="predictionresultButton export-button">Predictions CSV</button>
                        </a>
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
            showApplicabilityLine(data.applicability_summary)
            showUncertaintyLine(data.uncertainty_summary)
            showDetectionLimitLine(data.detection_limits_note)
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
            // Sanitize error message to prevent XSS
            const safeError = escapeHtml(String(data.error || 'Unknown error'));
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
                    <p style="color: #856404; margin-bottom: 16px; font-size: 1.05em;">Setting up automated model selection and optimization. This may take several hours for large datasets.</p>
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

        const submitter = e.submitter;
        const submitButton = (submitter && submitter.tagName === 'BUTTON' && submitter.getAttribute('type') === 'submit')
            ? submitter
            : form.querySelector('button[type="submit"]');
        if (submitButton) {
            submitButton.disabled = true;
            submitButton.textContent = 'Running...';
        }

        const submitEvent = new Event('submit', { bubbles: true, cancelable: true });
        processForm.dispatchEvent(submitEvent);

        setTimeout(() => {
            if (submitButton) {
                submitButton.disabled = false;
                submitButton.textContent = 'Run Model with Advanced Options';
            }
        }, 1000);
    });
}
wireAdvancedOptimizationFormSubmit(document.getElementById('advancedOptimizationForm'));
wireAdvancedOptimizationFormSubmit(document.getElementById('advancedOptimizationLegacyForm'));


// Bundle import is available where the server allows it (desktop builds). The
// form stays hidden until GET /import-bundle says the route accepts uploads.
(function wireBundleImport() {
    const form = document.getElementById('importBundleForm');
    if (!form) return;
    fetch('/import-bundle')
        .then(r => r.json())
        .then(answer => { if (answer && answer.allowed) form.classList.remove('hidden'); })
        .catch(() => {});
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const status = document.getElementById('importBundleStatus');
        status.textContent = 'Loading bundle...';
        try {
            const response = await fetch('/import-bundle', { method: 'POST', body: new FormData(form) });
            const data = await response.json();
            if (!response.ok) {
                status.textContent = data.error || 'DiGiTerra cannot load the bundle.';
                return;
            }
            // The files of the earlier run are removed on the server, so its results go too.
            if (typeof clearModelResults === 'function') clearModelResults();
            const model = data.model || {};
            const features = Array.isArray(model.features) ? model.features.join(', ') : '';
            status.textContent = `Loaded ${model.name || 'model'} (${model.problem_type || ''}) trained ${data.created_at || ''}. Features: ${features}. ${data.note || ''}`;
        } catch (err) {
            status.textContent = 'DiGiTerra cannot load the bundle.';
        }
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
        line.textContent = `${agree} of ${expected.length} rows match the species each row was drawn from.`
        host.appendChild(line)
    } catch (err) {
        console.error('Could not compare the example rows with the key:', err)
    }
}


/* The run notes on the Inference page are one paragraph; each helper adds a sentence. */
function inferenceNoteHost() {
    return document.getElementById('inferenceNoteLine')
}

/* One line saying how many of these predictions rest on data the model has seen.
   A model answers for any row whose columns parse, and nothing else on the page
   separates a prediction on familiar data from one on a row nothing like it. */
function showApplicabilityLine(summary) {
    if (!summary || !summary.rows) return
    const host = inferenceNoteHost()
    if (!host) return
    const line = document.createElement('span')
    line.id = 'applicabilitySummary'
    const outOfRange = summary.out_of_range === 1
        ? '1 row of the inference file has a value outside the range of the model development data.'
        : `${summary.out_of_range} rows of the inference file have a value outside the range of the model development data.`
    const unlike = summary.novel === 1
        ? '1 row of the inference file is unlike the model development data.'
        : `${summary.novel} of ${summary.rows} rows of the inference file are unlike the model development data.`
    if (summary.novel === 0 && summary.out_of_range === 0) {
        line.textContent = 'All values in the inference file are within the range of the model development data.'
    } else if (summary.novel === 0) {
        line.textContent = outOfRange
    } else if (summary.out_of_range === 0) {
        line.textContent = unlike
    } else {
        line.textContent = `${unlike} ${outOfRange}`
    }
    // Rows the model has not seen the like of are a true warning: the note says so first.
    if (summary.novel > 0 || summary.out_of_range > 0) {
        line.textContent = `Warning: ${line.textContent}`
        host.classList.add('run-note-warn')
        host.insertBefore(line, host.firstChild)
        return
    }
    host.appendChild(line)
}


/* One line on how much to trust a single prediction: the interval's half-width for a
   regression run, or the least confident prediction for a classifier. */
/** One line when values below a detection limit were replaced in the new rows. */
function showDetectionLimitLine(note) {
    if (!note) return
    const host = inferenceNoteHost()
    if (!host) return
    const line = document.createElement('span')
    line.id = 'detectionLimitSummary'
    line.textContent = String(note)
    host.appendChild(line)
}

/** One line when outlier capping of the training run limited values in the new rows. */
function showCappingLine(note) {
    if (!note) return
    const host = inferenceNoteHost()
    if (!host) return
    const line = document.createElement('span')
    line.id = 'outlierCappingSummary'
    line.textContent = String(note)
    host.appendChild(line)
}

/** One line for each note on how the predictions of this request were made. */
function showPredictionNotes(notes) {
    const host = inferenceNoteHost()
    if (!host || !Array.isArray(notes)) return
    notes.forEach((note) => {
        const line = document.createElement('span')
        line.className = 'prediction-note'
        line.textContent = String(note)
        host.appendChild(line)
    })
}

function showUncertaintyLine(summary) {
    if (!summary) return
    const host = inferenceNoteHost()
    if (!host) return
    let text = ''
    if (summary.kind === 'interval' && summary.half_width !== null && summary.half_width !== undefined) {
        const units = summary.units ? ` ${summary.units}` : ''
        text = `The ${summary.coverage}% prediction interval is ±${summary.half_width.toPrecision(3)}${units}.`
    } else if (summary.kind === 'interval_factor' && summary.factor) {
        text = `The ${summary.coverage}% prediction interval is the prediction divided and multiplied by ${summary.factor.toPrecision(3)}.`
    } else if (summary.kind === 'probability' && summary.lowest !== null && summary.lowest !== undefined) {
        text = `Lowest class probability among predictions is ${summary.lowest.toFixed(3)}.`
    }
    if (!text) return
    const line = document.createElement('span')
    line.id = 'uncertaintySummary'
    line.textContent = text
    host.appendChild(line)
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
        span.innerHTML = `No measured values in the file. To score predictions against measured values, the file needs a column named ${names}.`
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
        const f = (v, d = 3) => (v === null || v === undefined ? 'n/a' : Number(v).toFixed(d))
        body = `<table class="inference-check-table"><tbody>
            <tr><th>n</th><td>${check.n}</td></tr>
            <tr><th>R&sup2;</th><td>${f(check.r2)}</td></tr>
            <tr><th>RMSE</th><td>${f(check.rmse)}</td></tr>
            <tr><th>MAE</th><td>${f(check.mae)}</td></tr>
            <tr><th>Mean bias (predicted minus measured)</th><td>${f(check.bias)}</td></tr>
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
