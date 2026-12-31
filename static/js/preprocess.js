/**
 * Preprocess tab: handlePreprocessFormSubmit, preprocess-form and exploration UI. Depends on core.js.
 */
// Shared across the split files (they run in one script scope).
let stratifyColumnNumber = '';

/** Open the panel of a field and mark the field that the message is about. */
function pointToPreprocessField(field) {
    if (!field) return;
    const panel = field.closest('.preprocess-panel');
    if (panel) {
        panel.classList.remove('hidden');
        syncPreprocessLinks();
    }
    field.setAttribute('aria-invalid', 'true');
    manageFocus(field);
}

async function handlePreprocessFormSubmit(e) {
    if (!e.target || e.target.id !== 'preprocessform') return;
    const stratErrorDiv = document.getElementById('stratErrorDiv');
    const specificVariableSelect = document.getElementById('specificVariableSelect');
    const stratifyColumn = specificVariableSelect ? specificVariableSelect.value : '';
    const quantileBinsEl = document.getElementById('quantileBins');
    const quantileBins = quantileBinsEl ? quantileBinsEl.value : '';
    const binsEl = document.getElementById('bins');
    const bins = binsEl ? binsEl.value : '';
    const binsLabelEl = document.getElementById('binsLabel');
    const binsLabel = binsLabelEl ? binsLabelEl.value : '';
    const quantilesEl = document.getElementById('quantiles');
    const quantiles = quantilesEl ? quantilesEl.value : '';
    const indicators = indicatorsSelect ? indicatorsSelect.value : '';
    const predictors = predictorsSelect ? predictorsSelect.value : '';
    const outputType1El = document.getElementById('outputType1');
    let outputType = outputType1El ? outputType1El.value : ''

    //Error checking for if using stratify or quantiles/bins
    if ((quantileBins =='quantiles' || quantileBins =='Bins') && stratifyColumn.trim()==""){
        e.preventDefault();
        showError(stratErrorDiv, 'Enter the column to stratify by. Quantiles and bins both need one.', false);
        // Set aria-invalid on the stratify field
        const stratifyInput = document.getElementById('specificVariableSelect');
        pointToPreprocessField(stratifyInput);
    }

    else if (quantileBins =='quantiles' && quantiles==''){
        e.preventDefault();
        showError(stratErrorDiv, 'Enter the number of quantiles.', false);
        const quantilesInput = document.getElementById('quantiles');
        pointToPreprocessField(quantilesInput);
    }

    else if (quantileBins =='Bins' && (bins=='' || binsLabel=='')){
        e.preventDefault();
        showError(stratErrorDiv, 'Enter the bin thresholds and the bin labels.', false);
        const binsInput = document.getElementById('bins');
        const binsLabelInput = document.getElementById('binsLabel');
        pointToPreprocessField(binsInput && !binsInput.value ? binsInput : binsLabelInput);
    }

    // A stratify column with neither bins nor quantiles is the categorical case: the
    // split holds the proportions of the column's own values. Only a continuous
    // column needs to be cut into groups first. The server decides whether the
    // column can carry a split and says so if it cannot.
    else if (!predictors && outputType!=='Cluster'){
        e.preventDefault();
        showError(stratErrorDiv, 'Enter a target column. Classification and regression both need one.', false);
        const predictorsInput = document.getElementById('predictors');
        pointToPreprocessField(predictorsInput);
    }
    else if (stratifyColumn.trim() !== '' && (quantileBins === 'quantiles' || quantileBins === 'Bins') && predictors.trim() !== '' && outputType !== 'Cluster' && outputType !== 'Classifier') {
        const pCols = getColumnIndices(predictors.toUpperCase().replace(/\s/g, ''));
        const stratNum = columnToIndex(stratifyColumn.trim().toUpperCase());
        if (pCols.indexOf(stratNum) !== -1) {
            e.preventDefault();
            showError(stratErrorDiv, 'Stratifying by the target column leaks target information into the train/test split, so a different column to stratify by is required.', false);
            const stratifyInput = document.getElementById('specificVariableSelect');
            pointToPreprocessField(stratifyInput);
        }
    }

    // If required variables are filled in, send to route and only switch to Modeling on success
    if (!e.defaultPrevented) {
        e.preventDefault(); // prevent native form submit now that we're handling it
        if (typeof window.commitDataCleaningFormToHiddenSelects === 'function') {
            window.commitDataCleaningFormToHiddenSelects();
        }
        // Clear any previous aria-invalid attributes since validation passed
        const formFields = [
            'specificVariableSelect', 'quantiles', 'bins', 'binsLabel', 
            'quantileBins', 'predictors', 'modelingType'
        ];
        formFields.forEach(fieldId => {
            const field = document.getElementById(fieldId);
            if (field) {
                field.removeAttribute('aria-invalid');
            }
        });

        stratErrorDiv.innerHTML = '';
        const badSpec = [indicators, predictors].find(v => v && !isValidColumnSpec(v));
        if (badSpec !== undefined) {
            const target = stratErrorDiv || errorDiv;
            if (target) showError(target, `Column letters are written like A-D or A-D,F,H. "${badSpec}" is not a valid column selection.`, false);
            return;
        }
        const predictorCols = getColumnIndices((predictors || '').toUpperCase().replace(/\s/g, ''));
        await sheetReady();
        const indicatorCols = featureIndices(indicators);
        if (indicators && !indicatorCols.length) {
            showError(stratErrorDiv, NO_FEATURES_LEFT, false);
            return;
        }
        stratifyColumnNumber = columnToIndex((stratifyColumn || '').toUpperCase());

        const requestData = {
            filename: uploadedFileName,
            indicators: indicatorCols,
            predictors: predictorCols,
            stratify: stratifyColumnNumber,
            outputType: outputType || ''
        };
        if (window.uploadDetectionLimitCount > 0) {
            const rule = document.getElementById('preprocessDetectionLimitRule')?.value || '';
            if (!rule) {
                // The message goes beside the select, which the page scrolls to.
                const ruleSelect = document.getElementById('preprocessDetectionLimitRule');
                const ruleError = document.getElementById('preprocessDetectionLimitError');
                const message = 'Select a rule for values below a detection limit.';
                // The line is redrawn when a column field changes, so the message is
                // kept and written again by detectionLimitLine().
                pendingDetectionLimitError = message;
                if (ruleError) ruleError.textContent = message;
                else if (stratErrorDiv || errorDiv) showError(stratErrorDiv || errorDiv, message, false);
                if (ruleSelect) {
                    ruleSelect.setAttribute('aria-invalid', 'true');
                    ruleSelect.scrollIntoView({ block: 'center' });
                    ruleSelect.focus();
                }
                return;
            }
            requestData.detectionLimitRule = rule;
        }

        try {
            const response = await fetch('/preprocess', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(requestData),
            });
            const data = await response.json();

            if (!response.ok) {
                if (stratErrorDiv) showError(stratErrorDiv, data.error || 'DiGiTerra cannot preprocess the selected columns. Check the column letters, then try again.', false);
                else if (errorDiv) showError(errorDiv, data.error || 'DiGiTerra cannot preprocess the file.', false);
                return;
            }

            if (requestData.detectionLimitRule) window.showColumnsWithLimits(null, requestData.detectionLimitRule);

            // Success: now switch UI to Modeling
            const columnDiv = document.getElementById('columnsection');
            const fileuploaddiv = document.getElementById('fileuploaddiv');
            const userInputSection = document.getElementById('userInputSection');
            const columnSelection = document.getElementById('columnSelection');
            if (columnDiv) columnDiv.classList.add('hidden');
            if (fileuploaddiv) fileuploaddiv.classList.add('hidden');
            if (userInputSection) userInputSection.classList.add('hidden');
            if (columnSelection) {
                columnSelection.dataset.ready = 'true';
                columnSelection.style.display = 'block';
            }
            if (typeof showTab === 'function') showTab('modeling');

            const preds = data.predictors;
            let predictorsColNameString = Array.isArray(preds) ? preds.join(',').substring(0, 10) : (preds || '').substring(0, 10);
            if (predictorsColNameString.length >= 10) {
                predictorsColNameString += '...';
            }

            const IndicatorsPredictorsSection = document.getElementById('modelingHeaderActions');
            const outputTypeLabel = outputType === 'Numeric' ? 'Regression' : outputType;

            if (!IndicatorsPredictorsSection) {
                if (errorDiv) showError(errorDiv, 'DiGiTerra cannot find the modeling header section. Reload the page.');
                return;
            }

            // Displaying what was selected to user
            if (outputType === 'Cluster') {
                const noteText = `<em>Columns ${escapeHtml(columnLettersFromIndices(indicatorCols))} are selected as features for ${escapeHtml(outputTypeLabel)} based modeling.</em>`;
                const simpleNote = document.getElementById('simpleModelingSelectionNote');
                const advancedNote = document.getElementById('advancedModelingSelectionNote');
                const automlNote = document.getElementById('automlModelingSelectionNote');
                if (simpleNote) simpleNote.innerHTML = noteText;
                if (advancedNote) advancedNote.innerHTML = noteText;
                if (automlNote) automlNote.innerHTML = noteText;
                IndicatorsPredictorsSection.innerHTML = `
                <div class='columnOutputSection' style="display: flex; gap: 12px; align-items: center;">
                    <button class="success-button" onclick="predictionPage()">Continue to Inference on New Data</button>
                </div>`;
            }
            else {
                const noteText = `<em>Columns ${escapeHtml(columnLettersFromIndices(indicatorCols))} are selected as features to predict column(s) ${escapeHtml((predictors || '').toUpperCase())} (${escapeHtml(predictorsColNameString)}) by ${escapeHtml(outputTypeLabel)} based modeling.</em>`;
                const simpleNote = document.getElementById('simpleModelingSelectionNote');
                const advancedNote = document.getElementById('advancedModelingSelectionNote');
                const automlNote = document.getElementById('automlModelingSelectionNote');
                if (simpleNote) simpleNote.innerHTML = noteText;
                if (advancedNote) advancedNote.innerHTML = noteText;
                if (automlNote) automlNote.innerHTML = noteText;
                IndicatorsPredictorsSection.innerHTML = `
                <div class='columnOutputSection' style="display: flex; gap: 12px; align-items: center;">
                    <button class="success-button" onclick="predictionPage()">Continue to Inference on New Data</button>
                </div>`;
            }
        } catch (error) {
            console.error('Preprocess submit error:', error);
            const msg = error && error.message ? error.message : 'The request failed. Open the browser console for the details.';
            if (stratErrorDiv) showError(stratErrorDiv, msg, false);
            else if (errorDiv) showError(errorDiv, msg, false);
        }
    }
}

// Expose globally so inline onclick on the button can call it
window.handlePreprocessFormSubmit = handlePreprocessFormSubmit;

// Attach using delegation (capturing phase so we run before any other handler)
document.addEventListener('submit', handlePreprocessFormSubmit, true);

/// Section 4: displaying and hidding divs based on user selection

    function refreshMissingActionUi(missingColSelection) {
        const imputeStrat = document.getElementById('imputeStrategy');
        if (imputeStrat) {
            imputeStrat.disabled = missingColSelection === 'none';
        }
    }

    function syncMissingCheckboxesFromSelect() {
        const sel = document.getElementById('dropMissing');
        const im = document.getElementById('missScopeInd');
        const tgt = document.getElementById('missScopeTgt');
        const all = document.getElementById('missScopeAll');
        if (!sel || !im || !tgt || !all) return;
        const v = sel.value;
        all.checked = v === 'all';
        im.checked = v === 'indicator' || v === 'indicatorAndTarget';
        tgt.checked = v === 'target' || v === 'indicatorAndTarget';
    }

    function syncMissingSelectFromCheckboxes() {
        const sel = document.getElementById('dropMissing');
        const im = document.getElementById('missScopeInd');
        const tgt = document.getElementById('missScopeTgt');
        const all = document.getElementById('missScopeAll');
        if (!sel || !im || !tgt || !all) return;
        let v = 'none';
        if (all.checked) v = 'all';
        else if (im.checked && tgt.checked) v = 'indicatorAndTarget';
        else if (im.checked) v = 'indicator';
        else if (tgt.checked) v = 'target';
        const prev = sel.value;
        sel.value = v;
        if (prev !== v) {
            sel.dispatchEvent(new Event('change', { bubbles: true }));
        } else {
            refreshMissingActionUi(v);
        }
    }

    function syncZeroCheckboxesFromSelect() {
        const sel = document.getElementById('drop0');
        const im = document.getElementById('zeroScopeInd');
        const tgt = document.getElementById('zeroScopeTgt');
        const all = document.getElementById('zeroScopeAll');
        if (!sel || !im || !tgt || !all) return;
        const v = sel.value;
        all.checked = v === 'all';
        im.checked = v === 'indicator' || v === 'indicatorAndTarget';
        tgt.checked = v === 'target' || v === 'indicatorAndTarget';
    }

    function syncZeroSelectFromCheckboxes() {
        const sel = document.getElementById('drop0');
        const zh = document.getElementById('zeroHandle');
        const im = document.getElementById('zeroScopeInd');
        const tgt = document.getElementById('zeroScopeTgt');
        const all = document.getElementById('zeroScopeAll');
        if (!sel || !im || !tgt || !all) return;
        if (zh && zh.value === 'none') {
            sel.value = 'none';
            return;
        }
        let v = 'none';
        if (all.checked) v = 'all';
        else if (im.checked && tgt.checked) v = 'indicatorAndTarget';
        else if (im.checked) v = 'indicator';
        else if (tgt.checked) v = 'target';
        if (zh && zh.value !== 'none' && v === 'none') {
            if (im && !im.disabled) im.checked = true;
            v = 'indicator';
        }
        sel.value = v;
    }

    function setZeroScopeInputsDisabled(disabled) {
        ['zeroScopeInd', 'zeroScopeTgt', 'zeroScopeAll'].forEach((id) => {
            const el = document.getElementById(id);
            if (el) el.disabled = disabled;
        });
    }

    function refreshZeroHandleUi() {
        const zh = document.getElementById('zeroHandle');
        const drop0 = document.getElementById('drop0');
        if (!zh || !drop0) return;
        // The columns are asked for only when an action is chosen.
        document.getElementById('zeroScopeInd')?.closest('.cleaning-scope-checkboxes')?.classList.toggle('hidden', zh.value === 'none');
        if (zh.value === 'none') {
            setZeroScopeInputsDisabled(true);
            drop0.value = 'none';
            syncZeroCheckboxesFromSelect();
        } else {
            setZeroScopeInputsDisabled(false);
            if (drop0.value === 'none') {
                drop0.value = 'indicator';
                syncZeroCheckboxesFromSelect();
            }
            syncZeroSelectFromCheckboxes();
        }
    }

    function updateDataCleaningScopeForOutputType(outputType) {
        const missTgt = document.getElementById('missScopeTgt');
        const zeroTgt = document.getElementById('zeroScopeTgt');
        const missLbl = document.getElementById('missScopeTgtLabel');
        const zeroLbl = document.getElementById('zeroScopeTgtLabel');
        const isCluster = outputType === 'Cluster';
        if (missTgt) {
            if (isCluster) missTgt.checked = false;
            missTgt.disabled = isCluster;
        }
        if (zeroTgt) {
            if (isCluster) zeroTgt.checked = false;
            zeroTgt.disabled = isCluster;
        }
        if (missLbl) missLbl.style.opacity = isCluster ? '0.5' : '';
        if (zeroLbl) zeroLbl.style.opacity = isCluster ? '0.5' : '';
        syncMissingSelectFromCheckboxes();
        syncZeroSelectFromCheckboxes();
    }
    window.updateDataCleaningScopeForOutputType = updateDataCleaningScopeForOutputType;

    window.commitDataCleaningFormToHiddenSelects = function commitDataCleaningFormToHiddenSelects() {
        syncMissingSelectFromCheckboxes();
        syncZeroSelectFromCheckboxes();
    };

    function initDataCleaningScopeUi() {
        const dm = document.getElementById('dropMissing');
        if (!dm) return;
        syncMissingCheckboxesFromSelect();
        syncZeroCheckboxesFromSelect();
        refreshZeroHandleUi();
        refreshMissingActionUi(dm.value);
        const out = document.getElementById('outputType1');
        if (out && out.value) updateDataCleaningScopeForOutputType(out.value);
    }

    // Handling displaying the 'how to replace missing values' user input
    const dropMissingEl = document.getElementById('dropMissing');
    if (dropMissingEl) {
        dropMissingEl.addEventListener('change', function () {
            refreshMissingActionUi(this.value);
        });
    }

    const missScopeInd = document.getElementById('missScopeInd');
    const missScopeTgt = document.getElementById('missScopeTgt');
    const missScopeAll = document.getElementById('missScopeAll');
    if (missScopeAll) {
        missScopeAll.addEventListener('change', () => {
            if (missScopeAll.checked) {
                if (missScopeInd) missScopeInd.checked = false;
                if (missScopeTgt) missScopeTgt.checked = false;
            }
            syncMissingSelectFromCheckboxes();
        });
    }
    if (missScopeInd) {
        missScopeInd.addEventListener('change', () => {
            if (missScopeInd.checked && missScopeAll) missScopeAll.checked = false;
            syncMissingSelectFromCheckboxes();
        });
    }
    if (missScopeTgt) {
        missScopeTgt.addEventListener('change', () => {
            if (missScopeTgt.checked && missScopeAll) missScopeAll.checked = false;
            syncMissingSelectFromCheckboxes();
        });
    }

    const zeroScopeInd = document.getElementById('zeroScopeInd');
    const zeroScopeTgt = document.getElementById('zeroScopeTgt');
    const zeroScopeAll = document.getElementById('zeroScopeAll');
    if (zeroScopeAll) {
        zeroScopeAll.addEventListener('change', () => {
            if (zeroScopeAll.checked) {
                if (zeroScopeInd) zeroScopeInd.checked = false;
                if (zeroScopeTgt) zeroScopeTgt.checked = false;
            }
            syncZeroSelectFromCheckboxes();
        });
    }
    if (zeroScopeInd) {
        zeroScopeInd.addEventListener('change', () => {
            if (zeroScopeInd.checked && zeroScopeAll) zeroScopeAll.checked = false;
            syncZeroSelectFromCheckboxes();
        });
    }
    if (zeroScopeTgt) {
        zeroScopeTgt.addEventListener('change', () => {
            if (zeroScopeTgt.checked && zeroScopeAll) zeroScopeAll.checked = false;
            syncZeroSelectFromCheckboxes();
        });
    }

    const zeroHandleEl = document.getElementById('zeroHandle');
    if (zeroHandleEl) {
        zeroHandleEl.addEventListener('change', refreshZeroHandleUi);
    }

    initDataCleaningScopeUi();

    // The columns are asked for only when an action is chosen.
    function refreshExploreCleaningUi() {
        [['exploreImputeStrategy', 'exploreMissingColumnsDiv'], ['exploreZeroHandle', 'exploreZeroColumnsDiv']].forEach(([action, columns]) => {
            document.getElementById(columns)?.classList.toggle('hidden', document.getElementById(action)?.value === 'keep');
        });
    }

    ['exploreImputeStrategy', 'exploreZeroHandle'].forEach((id) => {
        document.getElementById(id)?.addEventListener('change', refreshExploreCleaningUi);
    });
    refreshExploreCleaningUi();

    // Handling displaying the stratifying options of bins or quantiles
    document.getElementById('scalingYesNo').addEventListener('change', function() {
        let scalingAnswer = this.value;
        let scalingYes = document.getElementById('scalingYes');
        if (scalingAnswer === 'Yes'){
            scalingYes.classList.remove('hidden')
        }
        else{
            scalingYes.classList.add('hidden');
            const stratifyColumnInput = document.getElementById('specificVariableSelect');
            const quantileBinsSelect = document.getElementById('quantileBins');
            const quantileInput = document.getElementById('quantileInput');
            const binInput = document.getElementById('binInput');
            const quantilesField = document.getElementById('quantiles');
            const binsField = document.getElementById('bins');
            const binsLabelField = document.getElementById('binsLabel');
            if (stratifyColumnInput) {
                stratifyColumnInput.value = '';
            }
            if (quantileBinsSelect) {
                quantileBinsSelect.value = 'None'; // Reset to "Neither" option
            }
            if (quantileInput) {
                quantileInput.classList.add('hidden');
            }
            if (binInput) {
                binInput.classList.add('hidden');
            }
            if (quantilesField) {
                quantilesField.value = '';
            }
            if (binsField) {
                binsField.value = '';
            }
            if (binsLabelField) {
                binsLabelField.value = '';
            }
        }
    });

    // Handle displaying the transformer user input for transformer columns
    document.getElementById('useTransformer').addEventListener('change', function(){
        let transformerAnswer = this.value;
        let transformerYes = document.getElementById('transformerYes');
        if (transformerAnswer === 'Yes'){
            transformerYes.classList.remove('hidden')
        }
        else{
            transformerYes.classList.add('hidden');
        }
    });

    // Auto-detect NaN or zeros in indicator/target columns (Data Cleaning)
    const autoDetectNanZerosBtn = document.getElementById('autoDetectNanZeros');
    const dataCleaningMissingWrapper = document.getElementById('dataCleaningMissingWrapper');
    const dataCleaningZerosWrapper = document.getElementById('dataCleaningZerosWrapper');
    const dataCleaningAutodetectMessage = document.getElementById('dataCleaningAutodetectMessage');
    const dropMissingSelect = document.getElementById('dropMissing');
    const drop0Select = document.getElementById('drop0');
    if (autoDetectNanZerosBtn && dataCleaningAutodetectMessage) {
        autoDetectNanZerosBtn.addEventListener('click', async function() {
            const outputTypeEl = document.getElementById('outputType1');
            const isCluster = outputTypeEl && outputTypeEl.value === 'Cluster';
            if (!indicatorsSelect || !indicatorsSelect.value.trim()) {
                alert('Enter the feature columns first, for example A-D.');
                return;
            }
            if (!isCluster && (!predictorsSelect || !predictorsSelect.value.trim())) {
                alert('Enter the feature columns and the target column first, for example A-D and E.');
                return;
            }
            const indicatorIndices = featureIndices(indicatorsSelect.value);
            const predictorIndices = isCluster || !predictorsSelect
                ? []
                : getColumnIndices(predictorsSelect.value.toUpperCase().replace(/\s/g, ""));
            if (indicatorIndices.length === 0) {
                alert('DiGiTerra cannot read the feature columns. Use the form "A-D" or "A,B,C".');
                return;
            }
            if (!isCluster && predictorIndices.length === 0) {
                alert('DiGiTerra cannot read the target columns. Use the form "A-D" or "A,B,C".');
                return;
            }
            try {
                autoDetectNanZerosBtn.disabled = true;
                autoDetectNanZerosBtn.textContent = 'Detecting…';
                const response = await fetch('/auto-detect-nan-zeros', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ indicators: indicatorIndices, predictors: predictorIndices })
                });
                const data = await response.json();
                if (!response.ok) {
                    dataCleaningAutodetectMessage.textContent = data.error || 'Autodetect failed.';
                    if (dataCleaningMissingWrapper) dataCleaningMissingWrapper.classList.remove('autodetect-greyed');
                    if (dataCleaningZerosWrapper) dataCleaningZerosWrapper.classList.remove('autodetect-greyed');
                    if (dropMissingSelect) dropMissingSelect.disabled = false;
                    if (drop0Select) drop0Select.disabled = false;
                    return;
                }
                dataCleaningAutodetectMessage.textContent = data.message || '';
                // Grey out only the option(s) not needed: missing vs zeros independently
                if (dataCleaningMissingWrapper) {
                    if (data.needs_missing_handling) {
                        dataCleaningMissingWrapper.classList.remove('autodetect-greyed');
                        if (dropMissingSelect) dropMissingSelect.disabled = false;
                    } else {
                        dataCleaningMissingWrapper.classList.add('autodetect-greyed');
                        if (dropMissingSelect) { dropMissingSelect.value = 'none'; dropMissingSelect.disabled = true; }
                        document.getElementById('imputeDiv').classList.add('hidden');
                    }
                }
                if (dataCleaningZerosWrapper) {
                    if (data.needs_zero_handling) {
                        dataCleaningZerosWrapper.classList.remove('autodetect-greyed');
                        if (drop0Select) drop0Select.disabled = false;
                    } else {
                        dataCleaningZerosWrapper.classList.add('autodetect-greyed');
                        if (drop0Select) { drop0Select.value = 'none'; drop0Select.disabled = true; }
                    }
                }
            } catch (err) {
                console.error(err);
                dataCleaningAutodetectMessage.textContent = 'Autodetect failed. Open the browser console for the details.';
                if (dataCleaningMissingWrapper) dataCleaningMissingWrapper.classList.remove('autodetect-greyed');
                if (dataCleaningZerosWrapper) dataCleaningZerosWrapper.classList.remove('autodetect-greyed');
                if (dropMissingSelect) dropMissingSelect.disabled = false;
                if (drop0Select) drop0Select.disabled = false;
            } finally {
                autoDetectNanZerosBtn.disabled = false;
                autoDetectNanZerosBtn.textContent = 'Run autodetect';
            }
        });
    }

    // Auto-detect categorical columns for transformers
    const transformerOptionWrapper = document.getElementById('transformerOptionWrapper');
    const transformerAutodetectMessage = document.getElementById('transformerAutodetectMessage');
    const useTransformerSelect = document.getElementById('useTransformer');
    const transformerYesDiv = document.getElementById('transformerYes');

    function applyTransformerAutodetectResult(data, responseOk) {
        if (transformerAutodetectMessage) transformerAutodetectMessage.textContent = data.message || data.error || '';
        if (!responseOk || !data.transformer_indices) return;
        if (data.transformer_indices.length === 0) {
            transformerOptionWrapper.classList.add('autodetect-greyed');
            if (useTransformerSelect) { useTransformerSelect.value = 'No'; useTransformerSelect.disabled = true; }
            if (transformerYesDiv) transformerYesDiv.classList.add('hidden');
            const transformerColumnInput = document.getElementById('transformerColumn');
            if (transformerColumnInput) transformerColumnInput.value = '';
        } else {
            transformerOptionWrapper.classList.remove('autodetect-greyed');
            if (useTransformerSelect) { useTransformerSelect.disabled = false; useTransformerSelect.value = 'Yes'; }
            if (transformerYesDiv) transformerYesDiv.classList.remove('hidden');
            const transformerColumnInput = document.getElementById('transformerColumn');
            if (transformerColumnInput) {
                const letters = data.transformer_indices.map(idx => getColumnLetter(idx));
                const sorted = data.transformer_indices.slice().sort((a, b) => a - b);
                const isConsecutive = sorted.every((val, i, arr) => i === 0 || val === arr[i - 1] + 1);
                if (letters.length === 1) transformerColumnInput.value = letters[0];
                else if (isConsecutive) transformerColumnInput.value = `${getColumnLetter(sorted[0])}-${getColumnLetter(sorted[sorted.length - 1])}`;
                else transformerColumnInput.value = letters.join(', ');
            }
        }
    }

    const autoDetectTransformersTopBtn = document.getElementById('autoDetectTransformersTop');
    if (autoDetectTransformersTopBtn) {
        autoDetectTransformersTopBtn.addEventListener('click', async function() {
            if (!indicatorsSelect || !indicatorsSelect.value.trim()) {
                alert('Enter the feature columns first, for example A-D.');
                return;
            }
            const indicatorIndices = featureIndices(indicatorsSelect.value);
            if (indicatorIndices.length === 0) {
                alert('DiGiTerra cannot read the feature columns. Use the form "A-D" or "A,B,C".');
                return;
            }
            try {
                autoDetectTransformersTopBtn.disabled = true;
                autoDetectTransformersTopBtn.textContent = 'Detecting...';
                const response = await fetch('/auto-detect-transformers', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ indicators: indicatorIndices })
                });
                const data = await response.json();
                applyTransformerAutodetectResult(data, response.ok);
                if (response.ok && data.transformer_indices && data.transformer_indices.length > 0) {
                    if (transformerAutodetectMessage) transformerAutodetectMessage.textContent = data.message || '';
                }
            } catch (err) {
                console.error(err);
                if (transformerAutodetectMessage) transformerAutodetectMessage.textContent = 'Autodetect failed.';
                transformerOptionWrapper.classList.remove('autodetect-greyed');
                if (useTransformerSelect) useTransformerSelect.disabled = false;
            } finally {
                autoDetectTransformersTopBtn.disabled = false;
                autoDetectTransformersTopBtn.textContent = 'Run autodetect';
            }
        });
    }

    const autoDetectTransformersBtn = document.getElementById('autoDetectTransformers');
    if (autoDetectTransformersBtn) {
        autoDetectTransformersBtn.addEventListener('click', async function() {
            const indicatorsInput = document.getElementById('indicators');
            if (!indicatorsInput || !indicatorsInput.value.trim()) {
                alert('Enter the feature columns first, for example A-D.');
                return;
            }
            const indicatorIndices = featureIndices(indicatorsInput.value);
            if (indicatorIndices.length === 0) {
                alert('DiGiTerra cannot read the feature columns. Use the form "A-D" or "A,B,C".');
                return;
            }
            try {
                autoDetectTransformersBtn.disabled = true;
                autoDetectTransformersBtn.textContent = 'Detecting...';
                const response = await fetch('/auto-detect-transformers', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ indicators: indicatorIndices })
                });
                const data = await response.json();
                applyTransformerAutodetectResult(data, response.ok);
                if (response.ok && data.transformer_indices && data.transformer_indices.length > 0) {
                    if (transformerAutodetectMessage) transformerAutodetectMessage.textContent = data.message || '';
                } else {
                    const message = data.message || data.error || 'No categorical columns detected.';
                    if (data.transformer_indices && data.transformer_indices.length === 0 && transformerAutodetectMessage) {
                        transformerAutodetectMessage.textContent = message;
                    }
                }
            } catch (error) {
                console.error('Error auto-detecting transformers:', error);
                if (transformerAutodetectMessage) transformerAutodetectMessage.textContent = 'DiGiTerra cannot detect the categorical columns.';
                transformerOptionWrapper.classList.remove('autodetect-greyed');
                if (useTransformerSelect) useTransformerSelect.disabled = false;
            } finally {
                autoDetectTransformersBtn.disabled = false;
                autoDetectTransformersBtn.textContent = 'Auto-detect';
            }
        });
    }

    // Handle displaying quantile and bins 
    document.getElementById('quantileBins').addEventListener('change', function() {
        let quantileBins = this.value;
        let quantileInput = document.getElementById("quantileInput");
        let binInput = document.getElementById("binInput");

        if (quantileBins=='None'){
            quantileInput.classList.add('hidden');
            binInput.classList.add('hidden');
        }
        else if (quantileBins=='quantiles'){
            quantileInput.classList.remove('hidden');
            binInput.classList.add('hidden');
        }
        else if (quantileBins=='Bins'){
            quantileInput.classList.add('hidden');
            binInput.classList.remove('hidden');
        }
    });


    // Handle displaying units if user selects yes
    document.getElementById('unitToggle').addEventListener('change', function() {
        let units = document.getElementById('units')
        let unitName = document.getElementById('unitName');
        if (this.checked) {
            units.classList.remove("hidden");
        } 
        else {
            units.classList.add("hidden");
            unitName.value=''
        }
    });

    // Advanced unit toggle handler
    const advancedUnitToggle = document.getElementById('advancedUnitToggle');
    if (advancedUnitToggle) {
        advancedUnitToggle.addEventListener('change', function() {
            let advancedUnits = document.getElementById('advancedUnits')
            let advancedUnitName = document.getElementById('advancedUnitName');
            if (advancedUnitName && advancedUnits) {
                if (this.checked) {
                    advancedUnits.classList.remove("hidden");
                } 
                else {
                    advancedUnits.classList.add("hidden");
                    advancedUnitName.value=''
                }
            }
        });
    }

    // AutoML unit toggle handler
    const automlUnitToggle = document.getElementById('automlUnitToggle');
    if (automlUnitToggle) {
        automlUnitToggle.addEventListener('change', function() {
            let automlUnits = document.getElementById('automlUnits')
            let automlUnitName = document.getElementById('automlUnitName');
            if (automlUnitName && automlUnits) {
                if (this.checked) {
                    automlUnits.classList.remove("hidden");
                } 
                else {
                    automlUnits.classList.add("hidden");
                    automlUnitName.value=''
                }
            }
        });
    }

/* The panel with the settings of each model, on the Simple and on the Advanced form. A
   model without a panel has no settings on the Simple form. The Advanced form draws the
   settings of the models that are not listed here from the estimator (modeling.js). */
const SIMPLE_SETTINGS = {
    Ridge: 'ridgeFields', Lasso: 'lassoFields', Logistic: 'logisticFields', Polynomial: 'polynomialFields',
    ElasticNet: 'elasticNetFields', SVM: 'SVMFields', RF: 'RFFields', Perceptron: 'PerceptronFields',
    MLP: 'MLPFields', 'K-Nearest': 'K-NearestFields', gradient_boosting: 'GradientBoostingFields',
    Logistic_classifier: 'Logistic_classifierFields', MLP_classifier: 'MLP_classifierFields',
    RF_classifier: 'RF_classifierFields', SVC_classifier: 'SVC_classifierFields',
    agglo: 'AgglomerativeFields', gmm: 'GaussianFields', kmeans: 'KmeansFields',
};
const ADVANCED_SETTINGS = {
    Linear: 'advancedLinearFields', Ridge: 'advancedRidgeFields', Lasso: 'advancedLassoFields',
    Logistic: 'advancedLogisticFields', Polynomial: 'advancedPolynomialFields',
    ElasticNet: 'advancedElasticNetFields', SVM: 'advancedSVMFields', RF: 'advancedRFFields',
    Perceptron: 'advancedPerceptronFields', MLP: 'advancedMLPFields', 'K-Nearest': 'advancedK-NearestFields',
    gradient_boosting: 'advancedGradientBoostingFields', agglo: 'advancedAgglomerativeFields',
    gmm: 'advancedGaussianFields', kmeans: 'advancedKmeansFields',
    affinity_propagation: 'advancedAffinityPropagationFields', bisecting_kmeans: 'advancedBisectingKmeansFields',
    hdbscan: 'advancedHDBSCANFields', meanshift: 'advancedMeanshiftFields',
    minibatch_kmeans: 'advancedMinibatchKmeansFields', optics: 'advancedOPTICSFields',
};
/* The panels of the other models carry the name of the model. */
[
    'AdaBoost', 'Bagging', 'DecisionTree', 'SGD', 'HistGradientBoosting', 'Huber', 'Quantile', 'LinearSVR', 'NuSVR',
    'PassiveAggressive', 'RANSAC', 'TheilSen', 'RadiusNeighbors', 'OMP', 'LARS', 'LARSCV', 'LassoCV', 'ElasticNetCV',
    'RidgeCV', 'Logistic_classifier', 'MLP_classifier', 'RF_classifier', 'SVC_classifier', 'AdaBoost_classifier',
    'Bagging_classifier', 'DecisionTree_classifier', 'GradientBoosting_classifier', 'HistGradientBoosting_classifier',
    'KNeighbors_classifier', 'LDA_classifier', 'LinearSVC_classifier', 'NuSVC_classifier',
    'PassiveAggressive_classifier', 'QDA_classifier', 'Ridge_classifier', 'BernoulliNB_classifier',
    'CategoricalNB_classifier', 'ComplementNB_classifier', 'MultinomialNB_classifier',
].forEach((model) => { ADVANCED_SETTINGS[model] = `advanced${model}Fields`; });

const MODELS_WITH_SETTINGS = {
    Numeric: ['simpleNModels', 'advancedNModels'],
    Classifier: ['simpleClassModels', 'advancedClassModels'],
    Cluster: ['simpleClModels', 'advancedClModels'],
};

/* Each form shows the panel of its own selected model, for the task that is chosen. */
function showModelSettings() {
    const task = (document.getElementById('outputType1') || {}).value;
    const selects = MODELS_WITH_SETTINGS[task] || [];
    [SIMPLE_SETTINGS, ADVANCED_SETTINGS].forEach((panels, form) => {
        const model = (document.getElementById(selects[form]) || {}).value;
        Object.entries(panels).forEach(([name, id]) => {
            const panel = document.getElementById(id);
            if (panel) panel.classList.toggle('hidden', name !== model);
        });
    });
}

/* The degree belongs to the poly kernel, and gamma to the poly, rbf and sigmoid kernels. */
const KERNEL_FIELDS = [
    { kernel: 'kernel', degree: 'polykernelFields', gamma: 'svmGamma' },
    { kernel: 'Class_kernel', degree: 'Class_polykernelFields', gamma: 'SVCGammaContainer' },
    { kernel: 'advancedKernel', degree: 'advancedPolykernelFields', gamma: 'advancedSvmGamma' },
    { kernel: 'advancedClass_kernel', degree: 'advancedClass_polykernelFields', gamma: 'advancedSVCGammaContainer' },
];
KERNEL_FIELDS.forEach((field) => {
    const select = document.getElementById(field.kernel);
    if (!select) return;
    select.addEventListener('change', () => {
        document.getElementById(field.degree).classList.toggle('hidden', select.value !== 'poly');
        document.getElementById(field.gamma).classList.toggle('hidden', !['poly', 'rbf', 'sigmoid'].includes(select.value));
    });
});
Object.values(MODELS_WITH_SETTINGS).flat().concat('outputType1').forEach((id) => {
    const select = document.getElementById(id);
    if (select) select.addEventListener('change', showModelSettings);
});

    // Handle displaying the hyperparameters for specific models
    const outputType1Element = document.getElementById("outputType1");
    if (outputType1Element) {
        outputType1Element.addEventListener("change", function() {
            let outputType = this.value;
            
            updateOutputTypeDisplay(outputType);
            updateAutomlSettingsDisplay();
            // Update multi-output model availability when output type changes
            if (outputType === 'Numeric') {
                updateMultiOutputModelAvailability();
            }
        });
    }
    
    // Add listener for scaler changes to update AutoML display
    const scalerElement = getCachedElement('scaler');
    if (scalerElement) {
        scalerElement.addEventListener("change", function() {
            updateAutomlSettingsDisplay();
        });
    }

    // Function to update multi-output model availability based on target count
    function updateMultiOutputModelAvailability() {
        const predictorsInput = document.getElementById('predictors');
        if (!predictorsInput) return;
        
        const predictors = predictorsInput.value.trim();
        const predictorCols = predictors ? getColumnIndices(predictors.toUpperCase().replace(/\s/g, "")) : [];
        const isMultiOutput = predictorCols.length > 1;
        
        // Get all regression model dropdowns
        const modelSelects = [
            document.getElementById('simpleNModels'),
            document.getElementById('advancedNModels'),
            document.getElementById('automlNModels'),
            document.getElementById('headerNModels')
        ].filter(el => el !== null);
        
        modelSelects.forEach(select => {
            if (!select) return;
            
            // Find all options with data-requires-multi-output attribute
            Array.from(select.options).forEach(option => {
                if (option.hasAttribute('data-requires-multi-output')) {
                    if (isMultiOutput) {
                        // Enable for multi-output
                        option.disabled = false;
                        option.style.color = '';
                        option.style.opacity = '';
                    } else {
                        // Disable for single-output
                        option.disabled = true;
                        option.style.color = '#999';
                        option.style.opacity = '0.6';
                        
                        // If this option is currently selected, clear it
                        if (select.value === option.value) {
                            select.value = '';
                        }
                    }
                }
            });
        });
        showModelSettings();
    }
    
    // Listen for changes to predictors input
    const predictorsInput = document.getElementById('predictors');
    if (predictorsInput) {
        predictorsInput.addEventListener('input', updateMultiOutputModelAvailability);
        predictorsInput.addEventListener('change', updateMultiOutputModelAvailability);
        // Initial check
        updateMultiOutputModelAvailability();
    }

    // Displays or hides non required Ridge hyperparamters

    // Outlier Handling toggle (works for both old and new locations)
    const outlierMethod = document.getElementById('outlierMethod');
    const outlierActionDiv = document.getElementById('outlierActionDiv');
    if (outlierMethod && outlierActionDiv) {
        outlierMethod.addEventListener('change', function() {
            if (this.value !== 'none') {
                outlierActionDiv.classList.remove('hidden');
            } else {
                outlierActionDiv.classList.add('hidden');
            }
        });
    }

    // Hyperparameter Search toggle (works for both old and new locations)
    const hyperparameterSearch = document.getElementById('hyperparameterSearch');
    const hyperparameterSearchParams = document.getElementById('hyperparameterSearchParams');
    if (hyperparameterSearch && hyperparameterSearchParams) {
        hyperparameterSearch.addEventListener('change', function() {
            if (this.value !== 'none') {
                hyperparameterSearchParams.classList.remove('hidden');
            } else {
                hyperparameterSearchParams.classList.add('hidden');
            }
        });
    }

    document.getElementById('nonreqRidgeSlider').addEventListener('change', function() {
        let nonreqRidgeParams = document.getElementById('nonreqRidgeParams');
        if (this.checked) {
            nonreqRidgeParams.classList.remove("hidden");
        } 
        else{
            nonreqRidgeParams.classList.add("hidden");
            //reset all the values
        }
    });

    // Displays or hides non required Lasso hyperparamters
    document.getElementById('nonreqLassoSlider').addEventListener('change', function() {
        let nonreqLassoParams = document.getElementById('nonreqLassoParams');
        if (this.checked) {
            nonreqLassoParams.classList.remove("hidden");
        } 
        else{
            nonreqLassoParams.classList.add("hidden");
        }
    });

    // Displays or hides non required Logistic hyperparamters
    document.getElementById('nonreqLogisticSlider').addEventListener('change', function() {
        let nonreqLogisticParams = document.getElementById('nonreqLogisticParams');
        if (this.checked) {
            nonreqLogisticParams.classList.remove("hidden");
        } 
        else{
            nonreqLogisticParams.classList.add("hidden");
        }
    });

    // Displays or hides non required SVM hyperparamters
    document.getElementById('nonreqSVMSlider').addEventListener('change', function() {
        let nonreqSVMParams = document.getElementById('nonreqSVMParams');
        if (this.checked) {
            nonreqSVMParams.classList.remove("hidden");
        } 
        else{
            nonreqSVMParams.classList.add("hidden");
        }
    });

    // Displays or hides non required RF hyperparamters
    document.getElementById('nonreqRFSlider').addEventListener('change', function() {
        let nonreqRFParams = document.getElementById('nonreqRFParams');
        if (this.checked) {
            nonreqRFParams.classList.remove("hidden");
        } 
        else{
            nonreqRFParams.classList.add("hidden");
        }
    });

    // Displays or hides non required Perceptron hyperparamters
    document.getElementById('nonreqPerceptronSlider').addEventListener('change', function() {
        let nonreqPerceptronParams = document.getElementById('nonreqPerceptronParams');
        if (this.checked) {
            nonreqPerceptronParams.classList.remove("hidden");
        } 
        else{
            nonreqPerceptronParams.classList.add("hidden");
        }
    });

    // Displays or hides non required MLP hyperparamters
    document.getElementById('nonreqMLPSlider').addEventListener('change', function() {
        let nonreqMLPParams = document.getElementById('nonreqMLPParams');
        if (this.checked) {
            nonreqMLPParams.classList.remove("hidden");
        } 
        else{
            nonreqMLPParams.classList.add("hidden");
        }
    });

    // Displays or hides non required KNearest hyperparamters
    document.getElementById('nonreqKNearestSlider').addEventListener('change', function() {
        let nonreqKNearestParams = document.getElementById('nonreqKNearestParams');
        if (this.checked) {
            nonreqKNearestParams.classList.remove("hidden");
        } 
        else{
            nonreqKNearestParams.classList.add("hidden");
        }
    });

    // Displays or hides non required GB hyperparamters
    document.getElementById('nonreqGBSlider').addEventListener('change', function() {
        let nonreqGBParams = document.getElementById('nonreqGBParams');
        if (this.checked) {
            nonreqGBParams.classList.remove("hidden");
        } 
        else{
            nonreqGBParams.classList.add("hidden");
        }
    });

    // Displays or hides non required Logistic Classifier hyperparamters
    document.getElementById('nonreqLogisticClassifierSlider').addEventListener('change', function() {
        let nonreqLogisticClassifierParams = document.getElementById('nonreqLogisticClassifierParams');
        if (this.checked) {
            nonreqLogisticClassifierParams.classList.remove("hidden");
        } 
        else{
            nonreqLogisticClassifierParams.classList.add("hidden");
        }
    });

    // Displays or hides non required MLP Classifier hyperparamters
    document.getElementById('nonreqMLPClassifierSlider').addEventListener('change', function() {
        let nonreqMLPClassifierParams = document.getElementById('nonreqMLPClassifierParams');
        if (this.checked) {
            nonreqMLPClassifierParams.classList.remove("hidden");
        } 
        else{
            nonreqMLPClassifierParams.classList.add("hidden");
        }
    });

    // Displays or hides non required RF Classifier hyperparamters
    document.getElementById('nonreqRFClassifierSlider').addEventListener('change', function() {
        let nonreqRFClassifierParams = document.getElementById('nonreqRFClassifierParams');
        if (this.checked) {
            nonreqRFClassifierParams.classList.remove("hidden");
        } 
        else{
            nonreqRFClassifierParams.classList.add("hidden");
        }
    });

    // Displays or hides non required SVC hyperparamters
    document.getElementById('nonreqSVCClassifierSlider').addEventListener('change', function() {
        let nonreqSVCClassifierParams = document.getElementById('nonreqSVCClassifierParams');
        if (this.checked) {
            nonreqSVCClassifierParams.classList.remove("hidden");
        } 
        else{
            nonreqSVCClassifierParams.classList.add("hidden");
        }
    });

    // Displays or hides non required Agglo hyperparamters
    document.getElementById('nonreqAgglomerativeSlider').addEventListener('change', function() {
        let nonreqAgglomerativeParams = document.getElementById('nonreqAgglomerativeParams');
        if (this.checked) {
            nonreqAgglomerativeParams.classList.remove("hidden");
        } 
        else{
            nonreqAgglomerativeParams.classList.add("hidden");
        }
    });

    // Displays or hides non required Gaussian hyperparamters
    document.getElementById('nonreqGaussianSlider').addEventListener('change', function() {
        let nonreqGaussianParams = document.getElementById('nonreqGaussianParams');
        if (this.checked) {
            nonreqGaussianParams.classList.remove("hidden");
        } 
        else{
            nonreqGaussianParams.classList.add("hidden");
        }
    });

    // Displays or hides non required KMeans hyperparamters
    document.getElementById('nonreqKmeansSlider').addEventListener('change', function() {
        let nonreqKmeansParams = document.getElementById('nonreqKmeansParams');
        if (this.checked) {
            nonreqKmeansParams.classList.remove("hidden");
        } 
        else{
            nonreqKmeansParams.classList.add("hidden");
        }
    });
    
    // Advanced Optimization page event listeners (duplicate of above but for advanced IDs)
    // Helper function to set up advanced slider listeners
    function setupAdvancedSlider(sliderId, paramsId) {
        const slider = document.getElementById(sliderId);
        if (slider) {
            slider.addEventListener('change', function() {
                const params = document.getElementById(paramsId);
                if (params) {
                    if (this.checked) {
                        params.classList.remove("hidden");
                    } else {
                        params.classList.add("hidden");
                    }
                }
            });
        }
    }
    
    // Set up all advanced slider listeners
    setupAdvancedSlider('advancedNonreqRidgeSlider', 'advancedNonreqRidgeParams');
    setupAdvancedSlider('advancedNonreqLassoSlider', 'advancedNonreqLassoParams');
    setupAdvancedSlider('advancedNonreqLogisticSlider', 'advancedNonreqLogisticParams');
    setupAdvancedSlider('advancedNonreqSVMSlider', 'advancedNonreqSVMParams');
    setupAdvancedSlider('advancedNonreqRFSlider', 'advancedNonreqRFParams');
    setupAdvancedSlider('advancedNonreqPerceptronSlider', 'advancedNonreqPerceptronParams');
    setupAdvancedSlider('advancedNonreqMLPSlider', 'advancedNonreqMLPParams');
    setupAdvancedSlider('advancedNonreqKNearestSlider', 'advancedNonreqKNearestParams');
    setupAdvancedSlider('advancedNonreqGBSlider', 'advancedNonreqGBParams');
    setupAdvancedSlider('advancedNonreqLogisticClassifierSlider', 'advancedNonreqLogisticClassifierParams');
    setupAdvancedSlider('advancedNonreqMLPClassifierSlider', 'advancedNonreqMLPClassifierParams');
    setupAdvancedSlider('advancedNonreqRFClassifierSlider', 'advancedNonreqRFClassifierParams');
    setupAdvancedSlider('advancedNonreqSVCClassifierSlider', 'advancedNonreqSVCClassifierParams');
    // Additional regression model sliders
    setupAdvancedSlider('advancedNonreqAdaBoostSlider', 'advancedNonreqAdaBoostParams');
    setupAdvancedSlider('advancedNonreqBaggingSlider', 'advancedNonreqBaggingParams');
    setupAdvancedSlider('advancedNonreqDecisionTreeSlider', 'advancedNonreqDecisionTreeParams');
    setupAdvancedSlider('advancedNonreqSGDSlider', 'advancedNonreqSGDParams');
    setupAdvancedSlider('advancedNonreqHistGBSlider', 'advancedNonreqHistGBParams');
    setupAdvancedSlider('advancedNonreqHuberSlider', 'advancedNonreqHuberParams');
    setupAdvancedSlider('advancedNonreqQuantileSlider', 'advancedNonreqQuantileParams');
    setupAdvancedSlider('advancedNonreqLinearSVRSlider', 'advancedNonreqLinearSVRParams');
    setupAdvancedSlider('advancedNonreqNuSVRSlider', 'advancedNonreqNuSVRParams');
    setupAdvancedSlider('advancedNonreqPassiveAggressiveSlider', 'advancedNonreqPassiveAggressiveParams');
    setupAdvancedSlider('advancedNonreqRANSACSlider', 'advancedNonreqRANSACParams');
    setupAdvancedSlider('advancedNonreqTheilSenSlider', 'advancedNonreqTheilSenParams');
    setupAdvancedSlider('advancedNonreqRadiusNeighborsSlider', 'advancedNonreqRadiusNeighborsParams');
    setupAdvancedSlider('advancedNonreqOMPSlider', 'advancedNonreqOMPParams');
    setupAdvancedSlider('advancedNonreqLARSSlider', 'advancedNonreqLARSParams');
    setupAdvancedSlider('advancedNonreqLARSCVSlider', 'advancedNonreqLARSCVParams');
    setupAdvancedSlider('advancedNonreqLassoCVSlider', 'advancedNonreqLassoCVParams');
    setupAdvancedSlider('advancedNonreqElasticNetCVSlider', 'advancedNonreqElasticNetCVParams');
    setupAdvancedSlider('advancedNonreqRidgeCVSlider', 'advancedNonreqRidgeCVParams');
    // Additional classification model sliders
    setupAdvancedSlider('advancedNonreqAdaBoostClassifierSlider', 'advancedNonreqAdaBoostClassifierParams');
    setupAdvancedSlider('advancedNonreqBaggingClassifierSlider', 'advancedNonreqBaggingClassifierParams');
    setupAdvancedSlider('advancedNonreqDecisionTreeClassifierSlider', 'advancedNonreqDecisionTreeClassifierParams');
    setupAdvancedSlider('advancedNonreqGradientBoostingClassifierSlider', 'advancedNonreqGradientBoostingClassifierParams');
    setupAdvancedSlider('advancedNonreqHistGradientBoostingClassifierSlider', 'advancedNonreqHistGradientBoostingClassifierParams');
    setupAdvancedSlider('advancedNonreqKNeighborsClassifierSlider', 'advancedNonreqKNeighborsClassifierParams');
    setupAdvancedSlider('advancedNonreqLDAClassifierSlider', 'advancedNonreqLDAClassifierParams');
    setupAdvancedSlider('advancedNonreqLinearSVCSlider', 'advancedNonreqLinearSVCParams');
    setupAdvancedSlider('advancedNonreqNuSVCSlider', 'advancedNonreqNuSVCParams');
    setupAdvancedSlider('advancedNonreqPassiveAggressiveClassifierSlider', 'advancedNonreqPassiveAggressiveClassifierParams');
    setupAdvancedSlider('advancedNonreqQDAClassifierSlider', 'advancedNonreqQDAClassifierParams');
    setupAdvancedSlider('advancedNonreqRidgeClassifierSlider', 'advancedNonreqRidgeClassifierParams');
    setupAdvancedSlider('advancedNonreqBernoulliNBSlider', 'advancedNonreqBernoulliNBParams');
    setupAdvancedSlider('advancedNonreqCategoricalNBSlider', 'advancedNonreqCategoricalNBParams');
    setupAdvancedSlider('advancedNonreqComplementNBSlider', 'advancedNonreqComplementNBParams');
    setupAdvancedSlider('advancedNonreqMultinomialNBSlider', 'advancedNonreqMultinomialNBParams');
    // Additional clustering model sliders
    setupAdvancedSlider('advancedNonreqAffinityPropagationSlider', 'advancedNonreqAffinityPropagationParams');
    setupAdvancedSlider('advancedNonreqBisectingKmeansSlider', 'advancedNonreqBisectingKmeansParams');
    setupAdvancedSlider('advancedNonreqHDBSCANSlider', 'advancedNonreqHDBSCANParams');
    setupAdvancedSlider('advancedNonreqMeanshiftSlider', 'advancedNonreqMeanshiftParams');
    setupAdvancedSlider('advancedNonreqMinibatchKmeansSlider', 'advancedNonreqMinibatchKmeansParams');
    setupAdvancedSlider('advancedNonreqOPTICSSlider', 'advancedNonreqOPTICSParams');
    setupAdvancedSlider('advancedNonreqAgglomerativeSlider', 'advancedNonreqAgglomerativeParams');
    setupAdvancedSlider('advancedNonreqGaussianSlider', 'advancedNonreqGaussianParams');
    setupAdvancedSlider('advancedNonreqKmeansSlider', 'advancedNonreqKmeansParams');
    


/* ==========================================================================
   Model Preprocessing as one column.

   The page asked a person to press two Detect buttons and then read a grid of
   controls for findings that had not been made yet. It now runs both detections
   itself, on arrival and whenever the columns change, and states what it found as
   a sentence with the action already chosen. The controls behind each sentence are
   the ones that were always there: they are moved, not rebuilt, so every id and
   every handler still works, and a "change" link reveals them.
   ========================================================================== */

/* The blocks each finding sentence reveals. Each set lives in its own panel under
   its sentence (review of 2026-09-27: the text-column controls opened inside the
   blanks panel). Blank and zero findings share the cleaning panel. */
const CLEANING_BLOCKS = ['dataCleaningMissingWrapper', 'dataCleaningZerosWrapper'];
const TRANSFORM_BLOCKS = ['transformerOptionWrapper', 'transformerYes'];
const FINDING_PANELS = { cleaning: CLEANING_BLOCKS, text: TRANSFORM_BLOCKS };

function preprocessColumnsChosen() {
    const indicators = (document.getElementById('indicators') || {}).value || '';
    const target = (document.getElementById('predictors') || {}).value || '';
    const isCluster = (document.getElementById('outputType1') || {}).value === 'Cluster';
    return Boolean(indicators.trim()) && (isCluster || Boolean(target.trim()));
}

/* The settings behind the sentences: each group is one sentence in the page's
   own words with a "change" link, and the controls open in a panel under it
   (review of 2026-09-27: one More settings disclosure opened everything at once
   and the transform controls appeared without a panel). */
const SETTING_GROUPS = [
    { key: 'stratify', heading: 'Stratify', ids: ['scalingQuestion', 'scalingYes'], text: () => {
        const yn = document.getElementById('scalingYesNo');
        const col = document.getElementById('specificVariableSelect');
        if (!yn) return '';
        if (yn.value !== 'Yes' && yn.value !== 'yes') return 'The split is not stratified.';
        const name = col && col.value ? (col.options && col.options[col.selectedIndex] ? col.options[col.selectedIndex].text : col.value) : '';
        return name ? `The training and test sets have about the same proportions of column ${name}.` : 'The split is stratified, so choose the column.';
    } },
    { key: 'scaler', ids: ['preprocessScaler'], text: () => {
        const e = document.getElementById('scaler');
        if (!e) return '';
        const label = (e.options && e.options[e.selectedIndex] ? e.options[e.selectedIndex].text : e.value) || 'None';
        const scaled = /^none$/i.test(e.value || label) ? 'Features are not scaled.' : `Features are scaled (${label}).`;
        const transform = document.getElementById('targetTransform');
        const isRegression = (document.getElementById('outputType1') || {}).value === 'Numeric';
        return transform && transform.value === 'log' && isRegression ? `${scaled} The model fits the base 10 logarithm of the target.` : scaled;
    } },
    { key: 'split', ids: ['preprocessSplit', 'preprocessSeed'], text: () => {
        const t = document.getElementById('trainSize');
        const seed = document.getElementById('seedValue');
        const train = t && t.value ? Math.round(Number(t.value) * 100) : 80;
        const seedText = seed && seed.value ? `Seed ${seed.value}.` : 'There is no seed, so the run uses a random one.';
        const group = ((document.getElementById('groupSplitColumn') || {}).value || '').trim().toUpperCase();
        const groupText = group ? ` All rows of one group in column ${group} stay on one side.` : '';
        const by = ((document.getElementById('scoreByColumn') || {}).value || '').trim().toUpperCase();
        const byText = by ? ` The results state the test scores of each value of column ${by}.` : '';
        const curveText = (document.getElementById('learningCurve') || {}).checked ? ' The run plots a learning curve.' : '';
        return `${train} percent of the rows train the model and ${100 - train} percent form the test set.${groupText}${byText}${curveText} ${seedText}`;
    } },
];

/** Build the findings block and the setting sentences, once. */
function buildPreprocessLayout() {
    const form = document.getElementById('preprocessform');
    if (!form || document.getElementById('preprocessFindings')) return;

    const findings = document.createElement('div');
    findings.id = 'preprocessFindings';
    findings.className = 'preprocess-findings';
    findings.innerHTML = '<p class="narrative-empty">Enter the feature and target columns.</p>';

    // The cleaning and transform controls wait in two panels, parked out of the
    // page until a finding sentence adopts one. The blocks themselves stay
    // visible inside their panel; the panel is what opens and closes.
    const parked = document.createElement('div');
    parked.id = 'preprocessControls';
    parked.className = 'preprocess-controls hidden';

    const firstCard = form.querySelector('.preprocess-card');
    if (firstCard) firstCard.insertAdjacentElement('afterend', findings);
    else form.insertBefore(findings, form.firstChild);
    findings.insertAdjacentElement('afterend', parked);

    const transformHead = (document.getElementById('transformerOptionWrapper') || {}).previousElementSibling;
    const makePanel = (key) => {
        const panel = document.createElement('div');
        panel.className = 'preprocess-panel hidden';
        panel.id = `preprocessPanel_${key}`;
        parked.appendChild(panel);
        return panel;
    };
    const cleaningPanel = makePanel('cleaning');
    const textPanel = makePanel('text');
    const move = (panel, id, show) => {
        const el = document.getElementById(id);
        if (el) {
            if (show) el.classList.remove('hidden');
            panel.appendChild(el);
        }
    };
    move(cleaningPanel, 'dataCleaningMissingWrapper', true);
    move(cleaningPanel, 'dataCleaningZerosWrapper', true);
    if (transformHead && transformHead.tagName === 'H3') {
        transformHead.classList.remove('hidden');
        textPanel.appendChild(transformHead);
    }
    move(textPanel, 'transformerOptionWrapper', true);
    move(textPanel, 'transformerYes', false);           // opens when "Yes" is chosen

    // One sentence and one panel per setting group, in the order of the run.
    const lines = document.createElement('div');
    lines.id = 'preprocessSettingLines';
    lines.className = 'preprocess-setting-lines';
    parked.insertAdjacentElement('afterend', lines);
    SETTING_GROUPS.forEach((group) => {
        const wrap = document.createElement('div');
        wrap.className = 'preprocess-setting-line';
        wrap.dataset.group = group.key;
        const line = document.createElement('p');
        line.className = 'preprocess-finding';
        const text = document.createElement('span');
        text.className = 'preprocess-setting-text';
        line.appendChild(text);
        line.appendChild(document.createTextNode(' '));
        const link = document.createElement('button');
        link.type = 'button';
        link.className = 'preprocess-change';
        link.textContent = 'change';
        line.appendChild(link);
        const panel = document.createElement('div');
        panel.className = 'preprocess-panel hidden';
        panel.id = `preprocessPanel_${group.key}`;
        if (group.heading) {
            const h = document.createElement('h3');
            h.className = 'preprocess-section-title';
            h.textContent = group.heading;
            panel.appendChild(h);
        }
        group.ids.forEach((id) => {
            const el = document.getElementById(id);
            if (el) panel.appendChild(el);
        });
        link.addEventListener('click', () => {
            panel.classList.toggle('hidden');
            syncPreprocessLinks();
        });
        wrap.appendChild(line);
        wrap.appendChild(panel);
        lines.appendChild(wrap);
    });
    // The two cards the blocks came from are empty now.
    form.querySelectorAll('.preprocess-card').forEach((card) => {
        if (card !== firstCard && !card.querySelector('input, select, textarea')) card.classList.add('hidden');
    });
    refreshPreprocessSettingLines();
    form.addEventListener('change', refreshPreprocessSettingLines);
    form.addEventListener('input', refreshPreprocessSettingLines);
}

/** Rewrite each setting sentence from its controls. */
function refreshPreprocessSettingLines() {
    SETTING_GROUPS.forEach((group) => {
        const el = document.querySelector(`.preprocess-setting-line[data-group="${group.key}"] .preprocess-setting-text`);
        if (el) el.textContent = group.text();
    });
}

/** The finding panel a block belongs to, if any. */
function findingPanelFor(id) {
    const el = document.getElementById(id);
    return el ? el.closest('.preprocess-panel') : null;
}

/* exported revealPreprocessBlocks */
/** Open the panel a sentence stands for (a setting panel too, from the rail). Called from narrative.js. */
function revealPreprocessBlocks(ids) {
    ids.forEach((id) => {
        const panel = findingPanelFor(id);
        if (panel) panel.classList.remove('hidden');
    });
    syncPreprocessLinks();
}

const PREPROCESS_PANEL_NAMES = { cleaning: 'blanks and zeros', text: 'category columns', stratify: 'stratify', scaler: 'scaling', split: 'split and seed' };

/** The words of the link, with the name of its panel and the open state for a screen reader. */
function writePreprocessLink(link, panel) {
    const closed = panel.classList.contains('hidden');
    const name = PREPROCESS_PANEL_NAMES[panel.id.replace('preprocessPanel_', '')] || '';
    link.textContent = closed ? 'expand ▸' : 'collapse ▾';
    link.setAttribute('aria-label', `${closed ? 'expand' : 'collapse'} ${name}`.trim());
    link.setAttribute('aria-expanded', String(!closed));
    link.setAttribute('aria-controls', panel.id);
}

/** Every change/done link reads the state of its panel. */
function syncPreprocessLinks() {
    document.querySelectorAll('#preprocessform .preprocess-change[data-panel]').forEach((link) => {
        const panel = document.getElementById(link.dataset.panel);
        if (panel) writePreprocessLink(link, panel);
    });
    document.querySelectorAll('#preprocessSettingLines .preprocess-setting-line').forEach((wrap) => {
        const panel = wrap.querySelector('.preprocess-panel');
        const link = wrap.querySelector('.preprocess-change');
        if (panel && link) writePreprocessLink(link, panel);
    });
}

/** A finding sentence; `panelKey` names the panel its change link toggles. */
/* Values such as <0.5 need a replacement rule before the run. The choice starts
   empty, so no rule is applied without a person picking one. */
/* Numbers such as -999 that often stand for a missing value. They stay numbers until a person selects blanks. */
let numberCodes = { serial: null, choice: 'number' };

function numberCodesChoice() {
    const serial = window.uploadSerial || 0;
    if (numberCodes.serial !== serial) numberCodes = { serial, choice: 'number' };
    return numberCodes.choice;
}

function numberCodesLine(note) {
    const line = document.createElement('div');
    line.className = 'preprocess-finding detection-limit-line';
    line.innerHTML = `<p class="line-of-its-own">${columnNamesHtml(note)}</p>
        <label for="preprocessNumberCodes">Codes for missing values</label>
        <select id="preprocessNumberCodes" name="numberCodes">
            <option value="number">Read as numbers</option>
            <option value="blank">Read as blanks</option>
        </select>`;
    const select = line.querySelector('select');
    select.value = numberCodesChoice();
    select.addEventListener('change', () => {
        numberCodes = { serial: window.uploadSerial || 0, choice: select.value };
        runPreprocessDetection();
    });
    return line;
}

let chosenDetectionLimitRule = '';
let pendingDetectionLimitError = '';
window.resetDetectionLimitRule = () => { chosenDetectionLimitRule = ''; pendingDetectionLimitError = ''; };
function detectionLimitLine() {
    // The findings are drawn again after a change on this page, such as another
    // scaler. The chosen rule is kept in chosenDetectionLimitRule across the redraw.
    const previous = document.getElementById('preprocessDetectionLimitRule');
    const keep = previous ? previous.value : chosenDetectionLimitRule;
    const line = document.createElement('div');
    line.className = 'preprocess-finding detection-limit-line';
    line.innerHTML = `<label for="preprocessDetectionLimitRule">Values below a detection limit</label>
        <select id="preprocessDetectionLimitRule" name="detectionLimitRule">
            <option value="" disabled>-- Select an option --</option>
            <option value="half">Replace with half the limit</option>
            <option value="limit">Replace with the limit</option>
            <option value="zero">Replace with 0</option>
            <option value="text">Do not replace</option>
        </select>
        <span id="preprocessDetectionLimitError" class="detection-limit-error error-message" role="alert"></span>`;
    const select = line.querySelector('select');
    select.setAttribute('aria-describedby', 'preprocessDetectionLimitError');
    select.value = keep;
    if (!select.value) select.selectedIndex = 0;
    if (select.value) pendingDetectionLimitError = '';
    if (pendingDetectionLimitError) {
        line.querySelector('#preprocessDetectionLimitError').textContent = pendingDetectionLimitError;
        select.setAttribute('aria-invalid', 'true');
    }
    select.addEventListener('change', () => {
        chosenDetectionLimitRule = select.value;
        pendingDetectionLimitError = '';
        line.querySelector('#preprocessDetectionLimitError').textContent = '';
        select.removeAttribute('aria-invalid');
    });
    return line;
}

/* html: text of the page, with columnListHtml or columnNamesHtml for the names of the file. */
function preprocessSentence(html, panelKey) {
    const line = document.createElement('p');
    line.className = 'preprocess-finding';
    line.innerHTML = `${html} `;
    const panel = panelKey ? document.getElementById(`preprocessPanel_${panelKey}`) : null;
    if (panel) {
        const link = document.createElement('button');
        link.type = 'button';
        link.className = 'preprocess-change';
        link.dataset.panel = panel.id;
        writePreprocessLink(link, panel);
        link.addEventListener('click', () => {
            panel.classList.toggle('hidden');
            syncPreprocessLinks();
        });
        line.appendChild(link);
    }
    return line;
}

/** Place a finding panel directly under the last sentence that opens it. */
function seatFindingPanel(host, key) {
    const panel = document.getElementById(`preprocessPanel_${key}`);
    if (!panel) return;
    const links = host.querySelectorAll(`.preprocess-change[data-panel="${panel.id}"]`);
    if (links.length) {
        links[links.length - 1].closest('.preprocess-finding').insertAdjacentElement('afterend', panel);
    } else {
        const parked = document.getElementById('preprocessControls');
        if (parked) parked.appendChild(panel);
        panel.classList.add('hidden');
    }
}

/** Move the finding panels out of the findings block before it is rewritten. */
function parkFindingPanels() {
    const parked = document.getElementById('preprocessControls');
    if (!parked) return;
    Object.keys(FINDING_PANELS).forEach((key) => {
        const panel = document.getElementById(`preprocessPanel_${key}`);
        if (panel) { panel.classList.add('hidden'); parked.appendChild(panel); }
    });
}

/** Run both detections and say what they found. */
async function runPreprocessDetection() {
    const host = document.getElementById('preprocessFindings');
    if (!host) return;
    if (!preprocessColumnsChosen()) {
        parkFindingPanels();
        host.innerHTML = '<p class="narrative-empty">Enter the feature and target columns.</p>';
        return;
    }
    const isCluster = (document.getElementById('outputType1') || {}).value === 'Cluster';
    await sheetReady();
    const typedFeatures = getColumnIndices(document.getElementById('indicators').value.toUpperCase().replace(/\s/g, ''));
    const indicators = typedFeatures.filter((i) => !isSkippedFeature(i));
    const target = isCluster ? [] : getColumnIndices(document.getElementById('predictors').value.toUpperCase().replace(/\s/g, ''));
    if (!indicators.length) {
        parkFindingPanels();
        host.innerHTML = typedFeatures.length ? `<p class="narrative-empty">${NO_FEATURES_LEFT}</p>`
            : '<p class="narrative-empty">DiGiTerra cannot read the feature columns. Use the form "A-D" or "A,B,C".</p>';
        return;
    }
    const body = JSON.stringify({ indicators: indicators, predictors: target, numberCodes: numberCodesChoice() });
    const post = (path) => fetch(`${API_ROOT}${path}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body,
    }).then(async (r) => {
        const answer = await r.json().catch(() => ({}));
        if (r.ok) return answer;
        refusals.add(answer.error || 'DiGiTerra cannot check the selected columns for blanks, zeros and text.');
        return null;
    }).catch(() => {
        refusals.add('DiGiTerra gives no answer. The selected columns are not checked for blanks, zeros and text.');
        return null;
    });

    const refusals = new Set();
    const answers = await Promise.all([post('/auto-detect-nan-zeros'), post('/auto-detect-transformers')]);
    // With one check refused the page states the refusal alone and sets no defaults, so the
    // next check that has an answer sets them.
    const [clean, text] = refusals.size ? [null, null] : answers;
    lastNumericColumns = clean && Array.isArray(clean.numeric_columns) ? clean.numeric_columns : [];
    // A panel opened while the detection ran (the rail's change button) stays open.
    const wasOpen = Object.keys(FINDING_PANELS).filter((key) => {
        const panel = document.getElementById(`preprocessPanel_${key}`);
        return panel && !panel.classList.contains('hidden');
    });
    parkFindingPanels();
    host.innerHTML = '';

    let found = false;
    if (window.uploadDetectionLimitNote) {
        // On this page the pointer to this page is dropped; the rule menu sits under the note.
        const note = String(window.uploadDetectionLimitNote).replace(/\s*Select the rule for these values on Model Preprocessing\.?\s*$/, '');
        host.appendChild(preprocessSentence(columnNamesHtml(note), null));
    }
    if (window.uploadDetectionLimitCount > 0) {
        found = true;
        host.appendChild(detectionLimitLine());
    }
    if (clean && clean.number_codes_note) {
        found = true;
        host.appendChild(numberCodesLine(clean.number_codes_note));
    }
    // The defaults are set when the upload, the columns or the task change. A person who
    // opens this page again finds the settings of the last visit. Before 2026-12-22 each
    // visit set the defaults again, and the next run dropped the rows with a blank.
    const defaultsKey = JSON.stringify([
        window.uploadSerial || 0, window.uploadedColumnNames || [], window.uploadDetectionLimitCount || 0, typedFeatures, target,
        (document.getElementById('outputType1') || {}).value || '', numberCodesChoice(),
    ]);
    const setDefaults = !refusals.size && defaultsKey !== lastPreprocessDefaultsKey;
    if (!refusals.size) lastPreprocessDefaultsKey = defaultsKey;
    refusals.forEach((message) => {
        const line = preprocessSentence(columnNamesHtml(message), null);
        line.classList.add('error-text');
        line.setAttribute('role', 'alert');
        host.appendChild(line);
    });
    const skipped = typedFeatures.filter(isSkippedFeature);
    if (skipped.length) {
        found = true;
        host.appendChild(skippedFeaturesLine(skipped));
    }
    if (clean && clean.blank_rows) {
        found = true;
        if (setDefaults) {
            // The sentence counts the rows with a blank in the selected columns, so the
            // default covers those columns. The box for all columns also removed rows
            // with a blank in a column that the model does not use.
            setPreprocessDefault('missScopeAll', false);
            setPreprocessDefault('missScopeInd', true);
            if (!isCluster) setPreprocessDefault('missScopeTgt', true);
            setPreprocessDefault('imputeStrategy', 'none');
        }
        const line = preprocessSentence('', 'cleaning');
        const words = document.createElement('span');
        words.id = 'blankRowsSentence';
        words.dataset.rows = String(clean.blank_rows);
        line.insertBefore(words, line.firstChild);
        host.appendChild(line);
        syncBlankRowsSentence();
    }
    if (clean && clean.zero_columns && clean.zero_columns.length) {
        found = true;
        const one = clean.zero_columns.length === 1;
        const sentence = `The ${one ? 'column' : 'columns'} ${columnListHtml(clean.zero_columns)} ${one ? 'contains' : 'contain'} a zero`;
        host.appendChild(preprocessSentence(`${sentence}, and DiGiTerra will keep the zeros.`, 'cleaning'));
    }
    if (text) {
        const names = window.uploadedColumnNames || [];
        categoryColumns = {
            serial: window.uploadSerial || 0,
            features: indicators,
            text: text.transformer_indices || [],
            codes: text.number_code_indices || [],
            nameOf: (index) => names[index] || indexToColumn(index),
        };
        if (setDefaults) {
            const encoded = indicators.filter((i) => encodedByDefault(i));
            setPreprocessDefault('useTransformer', encoded.length ? 'Yes' : 'No');
            setPreprocessDefault('transformerColumn', encoded.map(indexToColumn).join(', '));
        }
        const choices = categoryChoicesOfTheTable();
        categoryColumns.chosen = indicators.filter((i) => choices.get(i) === true
            && !categoryColumns.text.includes(i) && !categoryColumns.codes.includes(i));
        ['text', 'codes', 'chosen'].filter((kind) => categoryColumns[kind].length).forEach((kind) => {
            found = true;
            const line = preprocessSentence('', 'text');
            const words = document.createElement('span');
            words.dataset.categoryColumns = kind;
            line.insertBefore(words, line.firstChild);
            host.appendChild(line);
        });
        syncCategorySentences();
    }
    if (!found && !refusals.size) {
        host.appendChild(preprocessSentence('No blanks or zeros in the selected columns.', 'cleaning'));
    }
    // Each panel sits under the last sentence that opens it and starts closed; a
    // panel no sentence needs goes back to the parking block.
    Object.keys(FINDING_PANELS).forEach((key) => {
        const panel = document.getElementById(`preprocessPanel_${key}`);
        if (panel) panel.classList.toggle('hidden', !wasOpen.includes(key));
        seatFindingPanel(host, key);
    });
    syncPreprocessLinks();
    if (setDefaults) applyStratifyDefault();
    else updateQuantileBinVisibility();
}

let lastPreprocessDefaultsKey = null;

/* The feature columns of the last detection: the text columns, and the columns of whole
   numbers with few different values, which can be codes such as the number of a site. */
let categoryColumns = null;

/* What a person chose for a column against the default, for one uploaded table. The choice
   stays when the feature columns or the target change (2026-12-29). */
let categoryChoices = { serial: null, columns: new Map(), skipped: new Map() };

function categoryChoicesOfTheTable() {
    const serial = window.uploadSerial || 0;
    if (categoryChoices.serial !== serial) categoryChoices = { serial, columns: new Map(), skipped: new Map() };
    return categoryChoices.columns;
}

const NO_FEATURES_LEFT = 'The models skip each of the selected feature columns, because the columns have dates or text that differs in almost every row. The type of a column is on Upload and View File.';

/* The models leave out a feature with dates, or with text that differs in almost every row,
   until a person selects another type for the column on Upload and View File. */
function isSkippedFeature(index) {
    categoryChoicesOfTheTable();
    const chosen = categoryChoices.skipped.get(index);
    return chosen === undefined ? sheetSkipsByDefault(index) : chosen;
}

/** The columns that a person typed as features, without the ones that the models skip. */
function featureIndices(typed) {
    return getColumnIndices(String(typed || '').toUpperCase().replace(/\s/g, '')).filter((i) => !isSkippedFeature(i));
}

function skippedFeaturesLine(indices) {
    const names = window.uploadedColumnNames || [];
    const one = indices.length === 1;
    const labels = columnListHtml(indices.map((i) => names[i] || indexToColumn(i)));
    const line = preprocessSentence(`The models skip the ${one ? 'column' : 'columns'} ${labels}, because the type is Date or Text. `, null);
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'link-button';
    button.textContent = one ? 'Change the type' : 'Change the types';
    button.addEventListener('click', () => {
        showTab('upload');
        if (sheet && sheet.columns.length) pickSheetColumn(indices[0], true);
    });
    line.appendChild(button);
    return line;
}

/* Text is encoded and a number stays a number, unless a person chose otherwise. */
function encodedByDefault(index) {
    const chosen = categoryChoicesOfTheTable().get(index);
    return chosen === undefined ? categoryColumns.text.includes(index) : chosen;
}

function encodedColumnsNow() {
    if ((document.getElementById('useTransformer') || {}).value !== 'Yes') return [];
    const typed = (document.getElementById('transformerColumn') || {}).value || '';
    return getColumnIndices(typed.toUpperCase().replace(/\s/g, ''));
}

function keepCategoryChoice(event) {
    if (settingPreprocessDefault || !categoryColumns || categoryColumns.serial !== (window.uploadSerial || 0)) return;
    // Yes with an empty field takes the text columns, as the page did before the choice of No.
    const field = document.getElementById('transformerColumn');
    if (event && event.target.id === 'useTransformer' && event.target.value === 'Yes' && field && !field.value.trim()) {
        field.value = categoryColumns.features.filter((i) => categoryColumns.text.includes(i)).map(indexToColumn).join(', ');
    }
    const encoded = encodedColumnsNow();
    const choices = categoryChoicesOfTheTable();
    categoryColumns.features.forEach((index) => {
        const chosen = encoded.includes(index);
        if (chosen === categoryColumns.text.includes(index)) choices.delete(index);
        else choices.set(index, chosen);
    });
    // A skipped column that a person types here is a category, so the models use the column.
    const back = encoded.filter(isSkippedFeature);
    back.forEach((index) => categoryChoices.skipped.set(index, false));
    if (back.length) runPreprocessDetection();
    else syncCategorySentences();
}

/* The choice of the type menu on Upload and View File. It is the setting of this page, so
   the fields follow when the column is one of the features. */
/* eslint-disable-next-line no-unused-vars */
function chooseColumnType(index, encoded, skipped, isText) {
    const choices = categoryChoicesOfTheTable();
    if (encoded === isText) choices.delete(index);
    else choices.set(index, encoded);
    if (skipped === sheetSkipsByDefault(index)) categoryChoices.skipped.delete(index);
    else categoryChoices.skipped.set(index, skipped);
    if (!categoryColumns || categoryColumns.serial !== (window.uploadSerial || 0)) return;
    const typed = getColumnIndices(((document.getElementById('indicators') || {}).value || '').toUpperCase().replace(/\s/g, ''));
    if (!typed.includes(index)) return;
    const others = encodedColumnsNow().filter((i) => i !== index);
    const now = encoded && !skipped ? [...others, index].sort((a, b) => a - b) : others;
    setPreprocessDefault('useTransformer', now.length ? 'Yes' : 'No');
    setPreprocessDefault('transformerColumn', now.map(indexToColumn).join(', '));
}

/* The sentences on category columns state the settings that are selected now. */
function syncCategorySentences() {
    if (!categoryColumns) return;
    const encoded = encodedColumnsNow();
    const sentence = (indices, one, many) => {
        if (!indices.length) return '';
        const labels = columnListHtml(indices.map(categoryColumns.nameOf));
        return indices.length === 1 ? `The column ${labels} ${one}` : `The columns ${labels} ${many}`;
    };
    const words = {
        text: [
            ['is in text format and will be one-hot encoded.',
                'are in text format and will be one-hot encoded.'],
            ['is in text format and will not be one-hot encoded.',
                'are in text format and will not be one-hot encoded.'],
        ],
        codes: [
            ['has few different whole numbers and will be read as categories.',
                'have few different whole numbers and will be read as categories.'],
            ['has few different whole numbers and will be read as numeric.',
                'have few different whole numbers and will be read as numeric.'],
        ],
        chosen: [
            ['has the type Category and will be one-hot encoded.',
                'have the type Category and will be one-hot encoded.'],
            ['has numbers and will be read as numeric.',
                'have numbers and will be read as numeric.'],
        ],
    };
    document.querySelectorAll('[data-category-columns]').forEach((el) => {
        const kind = el.dataset.categoryColumns;
        const isEncoded = (index) => encoded.includes(index);
        const parts = [
            sentence(categoryColumns[kind].filter(isEncoded), ...words[kind][0]),
            sentence(categoryColumns[kind].filter((index) => !isEncoded(index)), ...words[kind][1]),
        ];
        el.innerHTML = `${parts.filter(Boolean).join(' ')} `;
    });
}

/* The sentence on rows with a blank states the setting that is selected now. */
function syncBlankRowsSentence() {
    const words = document.getElementById('blankRowsSentence');
    if (!words) return;
    const count = Number(words.dataset.rows);
    const rows = count === 1 ? '1 row has a blank' : `${count} rows have a blank`;
    const strategy = (document.getElementById('imputeStrategy') || {}).value || 'none';
    const actions = {
        none: count === 1 ? 'DiGiTerra will remove this row.' : 'DiGiTerra will remove these rows.',
        mean: 'DiGiTerra will fill each blank with the column mean.',
        median: 'DiGiTerra will fill each blank with the column median.',
    };
    const action = actions[strategy] || `DiGiTerra will fill each blank with ${strategy}.`;
    words.textContent = `${rows}, and ${action} `;
}

/* True while the page itself changes a setting. */
let settingPreprocessDefault = false;

function setPreprocessDefault(id, value) {
    const el = document.getElementById(id);
    if (!el) return;
    if (el.type === 'checkbox') el.checked = Boolean(value);
    else el.value = value;
    settingPreprocessDefault = true;
    try {
        el.dispatchEvent(new Event('change', { bubbles: true }));
    } finally {
        settingPreprocessDefault = false;
    }
}

function indexToColumn(index) {
    let n = Number(index) + 1;
    let out = '';
    while (n > 0) {
        const rem = (n - 1) % 26;
        out = String.fromCharCode(65 + rem) + out;
        n = Math.floor((n - 1) / 26);
    }
    return out;
}

/* Stratify defaults to Yes on the target for classification and No for regression.
   Quantiles and bins cut a continuous column into groups, so that control belongs to
   a numeric stratify column and is not drawn for a categorical one. */
let lastStratifyTarget = '';

function applyStratifyDefault() {
    const task = (document.getElementById('outputType1') || {}).value;
    const toggle = document.getElementById('scalingYesNo');
    const column = document.getElementById('specificVariableSelect');
    if (!toggle) return;
    if (task === 'Classifier') {
        setPreprocessDefault('scalingYesNo', 'Yes');
        const target = (document.getElementById('predictors') || {}).value || '';
        const letters = (text) => text.trim().toUpperCase();
        // The column of the target before this one follows the new target. Another column stays.
        if (column && (!column.value.trim() || letters(column.value) === letters(lastStratifyTarget))) {
            setPreprocessDefault('specificVariableSelect', target);
        }
        lastStratifyTarget = target;
    } else if (task === 'Numeric') {
        setPreprocessDefault('scalingYesNo', 'No');
    }
    updateQuantileBinVisibility();
}

/* The numeric columns of the loaded file, as the last detection reported them. The
   transformer list will not do: it names the text columns among the indicators and
   leaves the target out, so a text target would read as numeric. */
let lastNumericColumns = [];

function stratifyColumnIsNumeric() {
    const column = document.getElementById('specificVariableSelect');
    if (!column || !column.value.trim() || typeof columnToIndex !== 'function') return false;
    const first = column.value.trim().toUpperCase().match(/^[A-Z]+/);
    if (!first) return false;
    return lastNumericColumns.includes(columnToIndex(first[0]));
}

function updateQuantileBinVisibility() {
    const wrapper = document.getElementById('quantileBins');
    if (!wrapper) return;
    const row = wrapper.closest('.scaling-container') || wrapper.parentElement;
    const numeric = stratifyColumnIsNumeric();
    if (row) row.classList.toggle('hidden', !numeric);
    if (!numeric) setPreprocessDefault('quantileBins', 'None');
}

function initPreprocessPage() {
    const host = document.getElementById('userInputSection');
    if (!host) return;
    buildPreprocessLayout();
    let ran = false;
    const refresh = () => {
        if (host.classList.contains('hidden')) return;
        if (!ran) {
            ran = true;
            buildPreprocessLayout();
        }
        runPreprocessDetection();
    };
    refresh();
    new MutationObserver(refresh).observe(host, { attributes: true, attributeFilter: ['class'] });
    ['indicators', 'predictors', 'outputType1'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', runPreprocessDetection);
    });
    ['specificVariableSelect', 'scalingYesNo'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', updateQuantileBinVisibility);
    });
    const strategy = document.getElementById('imputeStrategy');
    if (strategy) strategy.addEventListener('change', syncBlankRowsSentence);
    ['useTransformer', 'transformerColumn'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', keepCategoryChoice);
    });
    // The reason for a refused step describes the settings before a change by hand.
    host.addEventListener('change', (event) => {
        const refusal = document.getElementById('stratErrorDiv');
        if (event.isTrusted && refusal) refusal.innerHTML = '';
    });
}

document.addEventListener('DOMContentLoaded', initPreprocessPage);

/* Column entry (2026-12-18). The feature and target columns can be typed as letters
   or picked from a list of the column names. The list writes letters into the two
   text boxes, so the rest of the page reads the same two values in both modes. */
function columnLettersFromIndices(indices) {
    const sorted = [...new Set(indices)].sort((a, b) => a - b);
    const parts = [];
    let start = null;
    let prev = null;
    sorted.forEach((i) => {
        if (start === null) { start = i; prev = i; return; }
        if (i === prev + 1) { prev = i; return; }
        parts.push(start === prev ? getColumnLetter(start) : `${getColumnLetter(start)}-${getColumnLetter(prev)}`);
        start = i; prev = i;
    });
    if (start !== null) parts.push(start === prev ? getColumnLetter(start) : `${getColumnLetter(start)}-${getColumnLetter(prev)}`);
    return parts.join(',');
}

function indicesFromBox(id) {
    const box = document.getElementById(id);
    const text = (box && box.value || '').toUpperCase().replace(/\s/g, '');
    return text && isValidColumnSpec(text) ? getColumnIndices(text) : [];
}

/* The lists of columns, one on Model Preprocessing and one on Data Exploration. A role is a
   column of tick boxes, whose letters go into its text box. */
const COLUMN_PICKERS = [
    {
        host: 'columnPicker',
        mode: 'columnEntryMode',
        roles: [
            { role: 'feature', box: 'indicators', head: 'Feature', use: 'as a feature' },
            { role: 'target', box: 'predictors', head: 'Target', use: 'as the target' },
        ],
        all: 'All other columns as features',
        none: 'Clear features',
    },
    {
        host: 'exploreColumnPicker',
        mode: 'exploreEntryMode',
        roles: [{ role: 'explore', box: 'corrCols', head: 'Explore', use: 'on this page' }],
        all: 'All columns',
        none: 'Clear',
        note: 'With no column selected, the page uses all of them.',
    },
];

function renderColumnPicker(picker) {
    const host = document.getElementById(picker.host);
    const names = window.uploadedColumnNames;
    if (!host) return;
    if (!Array.isArray(names) || !names.length) {
        host.innerHTML = '<p class="narrative-empty">Upload a file to list its columns.</p>';
        return;
    }
    const chosen = picker.roles.map((r) => new Set(indicesFromBox(r.box)));
    const isCluster = (document.getElementById('outputType1') || {}).value === 'Cluster';
    const rows = names.map((name, i) => {
        const letter = getColumnLetter(i);
        const safe = escapeHtml(String(name));
        const boxes = picker.roles.map((r, k) => `
            <td><input type="checkbox" data-role="${r.role}" data-index="${i}" aria-label="Use ${safe} ${r.use}" ${chosen[k].has(i) ? 'checked' : ''} ${isCluster && r.role === 'target' ? 'disabled' : ''}></td>`).join('');
        return `<tr>
            <td class="column-picker-letter">${letter}</td>
            <td class="column-picker-name">${safe}</td>${boxes}
        </tr>`;
    }).join('');
    const search = names.length > 10
        ? `<input type="search" class="column-picker-search" placeholder="Filter ${names.length} columns by name or letter" aria-label="Filter the column list">`
        : '';
    host.innerHTML = `${search}<div class="column-picker-scroll"><table class="column-picker-table">
        <thead><tr><th>Column</th><th>Name</th>${picker.roles.map((r) => `<th>${r.head}</th>`).join('')}</tr></thead>
        <tbody>${rows}</tbody></table></div>
        <p class="column-picker-count" aria-live="polite"></p>
        <p class="column-picker-actions"><button type="button" class="link-button" data-action="all">${picker.all}</button>
        <button type="button" class="link-button" data-action="none">${picker.none}</button></p>${picker.note ? `<p class="field-note">${picker.note}</p>` : ''}`;
}

function writeColumnPicker(picker) {
    const host = document.getElementById(picker.host);
    if (!host) return;
    picker.roles.forEach(({ role, box: id }) => {
        const ticked = [...host.querySelectorAll(`input[data-role="${role}"]:checked`)].map((b) => Number(b.dataset.index));
        const value = columnLettersFromIndices(ticked);
        const box = document.getElementById(id);
        if (!box || box.value === value) return;
        box.value = value;
        box.dispatchEvent(new Event('input', { bubbles: true }));
        box.dispatchEvent(new Event('change', { bubbles: true }));
    });
}

function initColumnPicker(picker) {
    const host = document.getElementById(picker.host);
    const radios = document.querySelectorAll(`input[name="${picker.mode}"]`);
    if (!host || !radios.length) return;
    const showList = () => {
        const list = document.querySelector(`input[name="${picker.mode}"][value="list"]`);
        const on = !!(list && list.checked);
        host.hidden = !on;
        picker.roles.forEach((r) => {
            const box = document.getElementById(r.box);
            if (box) box.readOnly = on;
        });
        if (on) renderColumnPicker(picker);
    };
    radios.forEach((r) => r.addEventListener('change', showList));
    host.addEventListener('change', (event) => {
        const box = event.target;
        if (!box.dataset || !box.dataset.role) return;
        // A column is a feature or the target, not both.
        if (box.checked) {
            host.querySelectorAll(`input[data-index="${box.dataset.index}"]`).forEach((b) => { if (b !== box) b.checked = false; });
        }
        writeColumnPicker(picker);
    });
    host.addEventListener('input', (event) => {
        if (!event.target.classList.contains('column-picker-search')) return;
        const term = event.target.value.trim().toLowerCase();
        let shown = 0;
        host.querySelectorAll('.column-picker-table tbody tr').forEach((row) => {
            const text = row.textContent.toLowerCase();
            const letter = row.querySelector('.column-picker-letter').textContent.toLowerCase();
            const match = !term || text.includes(term) || letter === term;
            row.hidden = !match;
            if (match) shown += 1;
        });
        const count = host.querySelector('.column-picker-count');
        if (count) count.textContent = term ? `${shown} of ${window.uploadedColumnNames.length} columns shown. Ticks on hidden columns are kept.` : '';
    });
    host.addEventListener('click', (event) => {
        const action = event.target.dataset && event.target.dataset.action;
        if (!action) return;
        host.querySelectorAll(`input[data-role="${picker.roles[0].role}"]`).forEach((b) => {
            const target = host.querySelector(`input[data-role="target"][data-index="${b.dataset.index}"]`);
            b.checked = action === 'all' && !(target && target.checked);
        });
        writeColumnPicker(picker);
    });
    document.addEventListener('digiterra:upload-complete', () => { if (!host.hidden) renderColumnPicker(picker); });
    document.addEventListener('digiterra:columns-changed', () => { if (!host.hidden) renderColumnPicker(picker); });
    const task = document.getElementById('outputType1');
    if (task) task.addEventListener('change', () => { if (!host.hidden) renderColumnPicker(picker); });
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => COLUMN_PICKERS.forEach(initColumnPicker));
else COLUMN_PICKERS.forEach(initColumnPicker);
