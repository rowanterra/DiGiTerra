/**
 * Upload and Data Exploration (correlation matrices, pairplot). Depends on core.js (refs, helpers).
 */
// Shared across the split files (they run in one script scope).
let corrColsIndices = 'all';

/* The fields that hold column letters, on every page of the app. */
const COLUMN_LETTER_FIELDS = [
    'indicators', 'predictors', 'corrCols', 'transformerColumn', 'specificVariableSelect',
    'groupSplitColumn', 'scoreByColumn', 'advancedSplitColumn',
    'pastTimeColumn', 'pastSiteColumn', 'pastColumns',
];

function forgetColumnLetters() {
    COLUMN_LETTER_FIELDS.forEach((id) => {
        const field = document.getElementById(id);
        if (!field || !field.value) return;
        field.value = '';
        field.dispatchEvent(new Event('change', { bubbles: true }));
    });
}

/**
 * Put a table that the server read on the page: the file name, the shape, the column
 * names and the notes. An upload and a join both end here.
 */
function applyUploadedTable(data, fileName) {
    uploadedFileName = fileName;
    // The shape the server measured, kept for the Data panel of the modeling page.
    uploadedShape = { rows: data.rows || null, columns: data.numcols || null };
    // The rail names the column behind a letter, so it needs the header row.
    window.uploadedColumnNames = Array.isArray(data.columns) ? data.columns : null;
    // Each upload has a number. Model Preprocessing sets its defaults again for a new
    // upload, so a corrected file with the same column names does not keep the settings
    // of the earlier file.
    window.uploadSerial = (window.uploadSerial || 0) + 1;
    // Model Preprocessing repeats this note, because the page leaves Upload after the file is read.
    window.uploadDetectionLimitNote = data.detection_limits_note || '';
    // Cells such as <0.5 wait for a rule chosen on Model Preprocessing.
    window.uploadDetectionLimitCount = Number(data.detection_limit_count) || 0;
    // A new file starts with no rule chosen.
    if (window.resetDetectionLimitRule) window.resetDetectionLimitRule();

    // show the divs for preprocessing and selecting targets, indicators, output type, etc
    let columnDiv = document.getElementById('columnsection');
    columnDiv.classList.remove('hidden');

    columnSelection.dataset.ready = 'false';
    columnSelection.style.display = 'none';
    setActiveTab('processing');
    // Anything that has to run once the columns are on the page listens for this.
    document.dispatchEvent(new CustomEvent('digiterra:upload-complete', { detail: { ok: true, joined: uploadedJoinedFiles.length > 0 } }));

    // getting names of the first and last columns and their letter index
    indicatorsSelect.innerHTML = '';
    predictorsSelect.innerHTML = '';
    let lastColVal = getColumnLetter(data.numcols - 1)
    const columnList = document.getElementById('columnList');
    const uploadHeader = document.getElementById('uploadHeader');
    if (uploadHeader) {
        uploadHeader.textContent = 'Data Exploration';
        // Make the upload-card look like section-header (skinnier white block)
        const uploadCard = uploadHeader.closest('.upload-card');
        if (uploadCard) {
            uploadCard.classList.add('section-header');
            // Hide the upload form when showing Data Exploration
            const uploadForm = uploadCard.querySelector('#uploadForm');
            if (uploadForm) {
                uploadForm.style.display = 'none';
            }
        }
    }
    const shortFileName = data.filename.length > 20
        ? `${data.filename.slice(0, 20)}…`
        : data.filename
    let warningsHtml = '';
    if (data.warnings && data.warnings.length > 0) {
        warningsHtml = `
            <div class="upload-warning" style="background-color: #fff3cd; border: 1px solid #ffc107; border-radius: 4px; padding: 12px; margin-top: 12px; margin-bottom: 12px;">
                <strong style="color: #856404;">Warning:</strong>
                <ul style="margin: 8px 0 0 0; padding-left: 20px; color: #856404;">
                    ${data.warnings.map(w => `<li>${columnNamesHtml(w)}</li>`).join('')}
                </ul>
            </div>
        `;
    }
    
    columnList.innerHTML = `
        <table class="column-summary-table">
            <tbody>
                <tr>
                    <th>File name</th>
                    <td>${escapeHtml(shortFileName)}</td>
                </tr>
                <tr>
                    <th>Total columns</th>
                    <td>${data.numcols}</td>
                </tr>
                <tr>
                    <th>First column</th>
                    <td>A: ${escapeHtml(data.firstcol)}</td>
                </tr>
                <tr>
                    <th>Last column</th>
                    <td>${escapeHtml(lastColVal)}: ${escapeHtml(data.lastcol)}</td>
                </tr>
                ${data.rows ? `<tr><th>Total rows</th><td>${data.rows.toLocaleString()}</td></tr>` : ''}
                ${data.total_cells ? `<tr><th>Total cells</th><td>${data.total_cells.toLocaleString()}</td></tr>` : ''}
            </tbody>
        </table>
        ${data.detection_limits_note ? `<p class="upload-detection-note">${columnNamesHtml(data.detection_limits_note)}</p>` : ''}
        ${warningsHtml}
    `

    // The card of #columnList is not drawn, so the notes of the upload have a block of their own.
    const uploadNotes = document.getElementById('uploadNotes');
    if (uploadNotes) {
        const notes = [];
        if (data.detection_limits_note) notes.push(String(data.detection_limits_note));
        (Array.isArray(data.warnings) ? data.warnings : []).forEach((w) => {
            const text = String(w || '').trim();
            if (text && !notes.includes(text)) notes.push(text);
        });
        uploadNotes.innerHTML = notes.map((n) => `<p class="run-note run-note-warn">${columnNamesHtml(n)}</p>`).join('');
        uploadNotes.classList.toggle('hidden', notes.length === 0);
    }

    let redobutton = document.getElementById("redobutton")
    redobutton.classList.remove("hidden")

    //hide upload form/button
    let uploadForm = document.getElementById("uploadForm")
    uploadForm.classList.add("hidden")
    if (typeof narrativeSync === 'function') narrativeSync();
}

uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const formData = new FormData(uploadForm);
    
    // Validate file is selected
    const fileInput = document.getElementById('file');
    if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
        alert('No file is selected.');
        return;
    }
    
    // Validate file extension
    const fileName = fileInput.files[0].name.toLowerCase();
    const accepted = ['.csv', '.tsv', '.txt', '.xlsx', '.xlsm', '.parquet'];
    if (!accepted.some(ext => fileName.endsWith(ext))) {
        alert('Accepted file types are .csv, .tsv, .txt, .xlsx, .xlsm, and .parquet.');
        return;
    }
    
    try {
        // goes to /upload route that gets column names
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData,
            
        });
        
        // Check response status before parsing JSON
        if (!response.ok) {
            let errorMessage = 'Upload failed. ';
            try {
                const errorData = await response.json();
                errorMessage += errorData.error || `Server returned ${response.status}`;
            } catch (parseError) {
                errorMessage += `Server returned ${response.status} ${response.statusText}`;
            }
            alert(errorMessage);
            console.error('Upload error:', errorMessage, response.status);
            return;
        }
        
        const data = await response.json();

        // A new file has no join.
        uploadedJoinedFiles = [];
        // A new file has no past-value columns.
        resetPastValues();
        // A column letter of the earlier file names another column in a file with other columns.
        if (window.uploadedColumnNames && JSON.stringify(window.uploadedColumnNames) !== JSON.stringify(data.columns)) {
            forgetColumnLetters();
        }
        applyUploadedTable(data, formData.get('file').name);

    } catch (error) {
        console.error('Upload error:', error);
        alert('The upload failed. Open the browser console for the details.');
    }
    
});

/// Past values of a column as new columns, for a forecast.
// The 0-based position of the time column while the table has past-value columns. Simple
// and AutoML runs then hold out the latest rows instead of random rows.
window.pastValuesTimeColumn = null;

function resetPastValues() {
    window.pastValuesTimeColumn = null;
    const result = document.getElementById('pastValuesResult');
    const error = document.getElementById('pastValuesError');
    const remove = document.getElementById('pastValuesRemove');
    if (result) result.textContent = '';
    if (error) error.textContent = '';
    if (remove) remove.classList.add('hidden');
}

/** The page state that follows the columns of the table, after columns are added or removed. */
function applyTableColumns(data) {
    uploadedShape = { rows: data.rows || null, columns: data.numcols || null };
    window.uploadedColumnNames = Array.isArray(data.columns) ? data.columns : null;
    // Model Preprocessing sets its defaults again, because the column letters changed.
    window.uploadSerial = (window.uploadSerial || 0) + 1;
    if (typeof narrativeRefreshData === 'function') narrativeRefreshData();
    document.dispatchEvent(new CustomEvent('digiterra:columns-changed'));
}

async function sendPastValues(body) {
    const error = document.getElementById('pastValuesError');
    const result = document.getElementById('pastValuesResult');
    const remove = document.getElementById('pastValuesRemove');
    error.textContent = '';
    let data;
    try {
        const response = await fetch('/past-values', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        data = await response.json();
        if (!response.ok) {
            error.textContent = data.error || `The server returned ${response.status}.`;
            return;
        }
    } catch (e) {
        console.error('Past values error:', e);
        error.textContent = 'The request failed. Check that DiGiTerra is running, then try again.';
        return;
    }
    applyTableColumns(data);
    result.textContent = '';
    if (!data.past_values) {
        window.pastValuesTimeColumn = null;
        remove.classList.add('hidden');
        result.textContent = 'The past-value columns were removed.';
        return;
    }
    window.pastValuesTimeColumn = body.timeColumn;
    document.getElementById('advancedToolsDetails').open = true;
    remove.classList.remove('hidden');
    const added = data.past_values.new_columns || [];
    const first = data.numcols - added.length;
    const note = document.createElement('p');
    note.innerHTML = columnNamesHtml(data.past_values_note || '');
    const where = document.createElement('p');
    where.textContent = `The new columns are ${getColumnLetter(first)} to ${getColumnLetter(data.numcols - 1)}. `
        + 'Simple and AutoML runs now test on the latest rows in time.';
    const list = document.createElement('ul');
    added.forEach((name, i) => {
        const item = document.createElement('li');
        item.textContent = `${getColumnLetter(first + i)}: ${name}`;
        list.appendChild(item);
    });
    result.append(note, where, list);
}

const pastValuesForm = document.getElementById('pastValuesForm');
if (pastValuesForm) {
    pastValuesForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const error = document.getElementById('pastValuesError');
        const letter = (id) => document.getElementById(id).value.toUpperCase().replace(/\s/g, '');
        const time = letter('pastTimeColumn');
        const site = letter('pastSiteColumn');
        const columns = letter('pastColumns');
        if (!/^[A-Z]+$/.test(time)) {
            error.textContent = 'Enter the letter of the time column, such as A.';
            return;
        }
        if (site && !/^[A-Z]+$/.test(site)) {
            error.textContent = 'Enter one letter for the site column, such as B, or leave the field blank.';
            return;
        }
        const indices = getColumnIndices(columns);
        if (!indices.length) {
            error.textContent = 'Enter the letters of the columns for past values, such as C-E.';
            return;
        }
        await sendPastValues({
            timeColumn: columnToIndex(time),
            siteColumn: site ? columnToIndex(site) : '',
            columns: indices,
            stepsBack: document.getElementById('pastStepsBack').value,
            meanOver: document.getElementById('pastMeanOver').value,
        });
    });
    document.getElementById('pastValuesRemove').addEventListener('click', () => sendPastValues({ remove: true }));
}

/// Section 2: Correlation Matrices
corrForm.addEventListener('submit', async(e) => {
    e.preventDefault();
    let corrCols = document.getElementById('corrCols').value
    if (corrCols == ''){
        corrColsIndices = 'all'
    }
    else {
        corrColsIndices = getColumnIndices(corrCols.toUpperCase().replace(/\s/g, ""));
    }

    const requestData = {
        filename: uploadedFileName,
        colsIgnore: corrColsIndices,
        dropMissing: document.getElementById('exploreDropMissing').value,
        imputeStrategy: document.getElementById('exploreImputeStrategy').value,
        dropZero: document.getElementById('exploreDrop0').value,
        zeroHandle: document.getElementById('exploreZeroHandle')?.value || 'drop',
    };

    try {
        // sends to correlation matrices route to get the pdf and excel file generated
        const response = await fetch('/correlationMatrices', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(requestData),
        });
        let data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || 'The upload failed.');
        }

        keepFileMarks(data);

        // show div to tell user they can download resutls
        let dataExploration = document.getElementById('dataExploration')
        const timestamp = formatDateTimeForFilename()
        const pdfDownloadName = `dataexploration_graphics_${timestamp}.pdf`
        const xlsxDownloadName = `dataexploration_stats_${timestamp}.xlsx`
        const pdfHref = `${withApiRoot('/download/correlation_matrices.pdf')}?download_name=${encodeURIComponent(pdfDownloadName)}${fileQuery('correlation_matrices.pdf')}`
        const xlsxHref = `${withApiRoot('/download/correlation_matrices.xlsx')}?download_name=${encodeURIComponent(xlsxDownloadName)}${fileQuery('correlation_matrices.xlsx')}`
        dataExploration.innerHTML = `
            <a href="${pdfHref}" onclick="return downloadFile('correlation_matrices.pdf', '${pdfDownloadName}')">
                <button type="button" class="export-button">Graphics PDF</button>
            </a>
            <a href="${xlsxHref}" onclick="return downloadFile('correlation_matrices.xlsx', '${xlsxDownloadName}')">
                <button type="button" class="export-button">Stats XLSX</button>
            </a>
        `

        const explorationOutput = document.getElementById('explorationOutput')
        const statsRows = data.descriptive_stats || []
        let statsTableHtml = '<p>No descriptive stats available.</p>'
        if (statsRows.length) {
            const headers = [
                { key: "column", label: "column" },
                { key: "n", label: "n" },
                { key: "min", label: "min" },
                { key: "max", label: "max" },
                { key: "mean", label: "mean" },
                { key: "std", label: "std" },
                { key: "25", label: "25%" },
                { key: "50", label: "50%" },
                { key: "75", label: "75%" },
                { key: "100", label: "100%" },
            ]
            statsTableHtml = `
                <div class="model-stats-table-wrapper">
                    <table class="stats-table model-stats-table explore-stats-table">
                        <thead>
                            <tr>${headers.map((header) => `<th>${header.label}</th>`).join('')}</tr>
                        </thead>
                        <tbody>
                            ${statsRows.map((row) => `
                                <tr>
                                    ${headers.map((header) => `<td>${escapeHtml(formatStatCell(header.key, row[header.key]))}</td>`).join('')}
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
            `
        }

        const correlationImages = data.correlation_images || {}
        const numericColumns = data.numeric_columns || []
        const pairplotImage = data.pairplot_image || ''
        const withCacheBust = (url) => url ? `${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}${fileQuery(url.split('/').pop())}` : ''
        const correlationOptions = [
            { key: "pearson", label: "Pearson" },
            { key: "spearman", label: "Spearman" },
            { key: "kendall", label: "Kendall" },
        ].filter((option) => correlationImages[option.key])
        const initialKey = correlationOptions[0]?.key
        const initialSrc = initialKey ? correlationImages[initialKey] : data.correlation_image
        const pairplotOptions = numericColumns
            .map((column) => `<option value="${escapeHtml(column)}">${escapeHtml(column)}</option>`)
            .join('')

        explorationOutput.innerHTML = `
            <div class="exploration-graphic-row">
                <div class="exploration-graphic">
                    <div class="matrix-heading">
                        <h3>Correlation Matrix</h3>
                        <span class="matrix-control"><label for="correlationMatrixSelect">Matrix type</label>
                        <select id="correlationMatrixSelect">
                            ${correlationOptions
                                .map((option) => `<option value="${option.key}">${option.label}</option>`)
                                .join('')}
                        </select></span>
                    </div>
                    <img id="correlationMatrixImage" src="${withCacheBust(initialSrc)}" alt="Correlation matrix heatmap">
                </div>
                <div class="exploration-graphic pairplot-graphic">
                    <div class="matrix-heading">
                        <h3>Pairplot</h3>
                        <span class="matrix-control"><label for="pairplotXSelect">X</label>
                        <select id="pairplotXSelect">
                            ${pairplotOptions}
                        </select></span>
                        <span class="matrix-control"><label for="pairplotYSelect">Y</label>
                        <select id="pairplotYSelect">
                            ${pairplotOptions}
                        </select></span>
                    </div>
                    <div id="pairplotError" class="hidden"></div>
                    <img id="pairplotImage" src="${withCacheBust(pairplotImage)}" alt="Pairplot preview">
                </div>
            </div>
            ${sampleMapPanelHtml()}
            <div class="exploration-table">
                <h3 style="display: inline-block; margin-right: 12px; margin-bottom: 8px;">Descriptive Statistics</h3>
                ${statsRows.length > 5 ? '<span style="color: #666; font-size: 0.9rem; font-weight: normal;">Scroll to see more rows</span>' : ''}
                ${statsTableHtml}
            </div>
        `

        const matrixSelect = document.getElementById('correlationMatrixSelect')
        const matrixImage = document.getElementById('correlationMatrixImage')
        if (matrixSelect && matrixImage) {
            matrixSelect.addEventListener('change', (event) => {
                const selectedKey = event.target.value
                matrixImage.src = withCacheBust(correlationImages[selectedKey])
            })
        }

        initSampleMap(requestData)

        const pairplotXSelect = document.getElementById('pairplotXSelect')
        const pairplotYSelect = document.getElementById('pairplotYSelect')
        const pairplotImageEl = document.getElementById('pairplotImage')
        // Pairplot messages go to the box inside the pairplot panel. The page-wide
        // #errorDiv sits in the Modeling form, where a pairplot message appeared
        // after the user had left Data Exploration.
        const pairplotErrorEl = document.getElementById('pairplotError')
        if (pairplotXSelect && pairplotYSelect && pairplotImageEl && numericColumns.length >= 2) {
            // Set initial values without triggering change events
            pairplotXSelect.value = numericColumns[0]
            pairplotYSelect.value = numericColumns[1]
            
            // Ends a request and, when X or Y changed while it ran, draws the latest pair.
            const finishPairplot = () => {
                pairplotImageEl.dataset.updating = 'false';
                if (pairplotImageEl.dataset.pending === 'true') {
                    pairplotImageEl.dataset.pending = 'false';
                    updatePairplot();
                }
            };

            const updatePairplot = async () => {
                // Validate that both selects have values
                if (!pairplotXSelect.value || !pairplotYSelect.value) {
                    console.warn('Pairplot: Both X and Y must be selected');
                    return;
                }
                
                // One request at a time. A change made while one is running is not
                // dropped: the plot is redrawn once more for the latest X and Y when
                // the running request ends, so the image matches the selects.
                if (pairplotImageEl.dataset.updating === 'true') {
                    pairplotImageEl.dataset.pending = 'true';
                    return;
                }
                pairplotImageEl.dataset.updating = 'true';
                pairplotImageEl.dataset.pending = 'false';
                const requestId = String(Number(pairplotImageEl.dataset.request || 0) + 1);
                pairplotImageEl.dataset.request = requestId;
                if (pairplotErrorEl) {
                    pairplotErrorEl.innerHTML = '';
                    hideElement(pairplotErrorEl);
                }
                
                // Add a slight opacity change to show it's updating
                pairplotImageEl.style.opacity = '0.6';
                
                try {
                    // Get colsIgnore from the correlation form (same as used for correlation matrices)
                    let corrCols = document.getElementById('corrCols')?.value || '';
                    let colsIgnore = 'all';
                    if (corrCols.trim() !== '') {
                        colsIgnore = getColumnIndices(corrCols.toUpperCase().replace(/\s/g, ""));
                    }
                    
                    const response = await fetch('/pairplot', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            x: pairplotXSelect.value,
                            y: pairplotYSelect.value,
                            colsIgnore: colsIgnore,
                            dropMissing: document.getElementById('exploreDropMissing')?.value || 'none',
                            imputeStrategy: document.getElementById('exploreImputeStrategy')?.value || 'none',
                            dropZero: document.getElementById('exploreDrop0')?.value || 'none',
                            zeroHandle: document.getElementById('exploreZeroHandle')?.value || 'drop',
                        }),
                    });
                    
                    if (!response.ok) {
                        const errorData = await response.json().catch(() => ({ error: 'Unknown error' }));
                        console.error('Pairplot update failed:', errorData.error || response.statusText);
                        showError(pairplotErrorEl, `Pairplot update failed: ${errorData.error || response.statusText}`);
                        pairplotImageEl.style.opacity = '1';
                        finishPairplot();
                        return;
                    }
                    
                    const pairplotData = await response.json();
                    if (pairplotData.pairplot_image) {
                        // More aggressive cache busting with timestamp and random number
                        const timestamp = Date.now();
                        const random = Math.random().toString(36).substring(7);
                        const newSrc = `${pairplotData.pairplot_image}${pairplotData.pairplot_image.includes('?') ? '&' : '?'}_=${timestamp}&r=${random}`;
                        
                        console.log('Pairplot updating:', {
                            x: pairplotXSelect.value,
                            y: pairplotYSelect.value,
                            imageUrl: pairplotData.pairplot_image,
                            newSrc: newSrc
                        });
                        
                        // Store current reference
                        const currentImg = pairplotImageEl;
                        const _oldSrc = currentImg.src;
                        
                        // Clear the src completely and wait a frame
                        currentImg.src = '';
                        currentImg.style.display = 'none';
                        
                        // Use multiple frames to ensure browser processes the change
                        requestAnimationFrame(() => {
                            requestAnimationFrame(() => {
                                // Set the new src
                                currentImg.src = newSrc;
                                currentImg.style.display = '';
                                
                                // Wait for image to actually load
                                const imgLoadHandler = () => {
                                    currentImg.style.opacity = '1';
                                    finishPairplot();
                                    currentImg.removeEventListener('load', imgLoadHandler);
                                    currentImg.removeEventListener('error', imgErrorHandler);
                                };
                                
                                const imgErrorHandler = () => {
                                    console.error('Pairplot: Failed to load image');
                                    showError(pairplotErrorEl, 'The pairplot image did not load.');
                                    currentImg.style.opacity = '1';
                                    currentImg.style.display = '';
                                    finishPairplot();
                                    currentImg.removeEventListener('load', imgLoadHandler);
                                    currentImg.removeEventListener('error', imgErrorHandler);
                                };
                                
                                // Add one-time event listeners
                                currentImg.addEventListener('load', imgLoadHandler, { once: true });
                                currentImg.addEventListener('error', imgErrorHandler, { once: true });
                                
                                // Fallback timeout in case events don't fire
                                setTimeout(() => {
                                    if (currentImg.dataset.updating === 'true' && currentImg.dataset.request === requestId) {
                                        currentImg.style.opacity = '1';
                                        currentImg.style.display = '';
                                        finishPairplot();
                                    }
                                }, 5000);
                            });
                        });
                    } else {
                        console.warn('Pairplot: No image returned from server');
                        showError(pairplotErrorEl, 'The server returned no pairplot image.');
                        pairplotImageEl.style.opacity = '1';
                        finishPairplot();
                    }
                } catch (error) {
                    console.error('Pairplot update error:', error);
                    showError(pairplotErrorEl, `Pairplot update failed: ${error.message || 'request error'}`);
                    pairplotImageEl.style.opacity = '1';
                    finishPairplot();
                }
            };
            
            // Attach event listeners
            pairplotXSelect.addEventListener('change', updatePairplot);
            pairplotYSelect.addEventListener('change', updatePairplot);
        }
    }
    catch (error) {
        showError(document.getElementById('explorationErrorDiv') || errorDiv, error.message || 'The request failed. Open the browser console for the details.');
    }

});



/* Descriptive statistics are rounded to the decimal places set on the Modeling page
   (3 when that field is empty). The column name and the count are not rounded. */
function formatStatCell(key, value) {
    if (value === null || value === undefined || value === '') return '';
    if (key === 'column') return String(value);
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    if (key === 'n') return String(Math.round(number));
    const field = document.getElementById('sigfig');
    const places = field && field.value !== '' ? Math.max(0, Math.min(10, parseInt(field.value, 10) || 0)) : 3;
    return number.toFixed(places);
}
