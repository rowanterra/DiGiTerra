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
        showError(stratErrorDiv, 'Enter a stratify variable. Quantiles and bins both need one.', false);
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
            showError(stratErrorDiv, 'Stratifying by the target column leaks target information into the train/test split, so a different stratify column is required.', false);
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
        const indicatorCols = getColumnIndices((indicators || '').toUpperCase().replace(/\s/g, ''));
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
                const noteText = `<em>Columns ${escapeHtml((indicators || '').toUpperCase())} are selected as features for ${escapeHtml(outputTypeLabel)} based modeling.</em>`;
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
                const noteText = `<em>Columns ${escapeHtml((indicators || '').toUpperCase())} are selected as features to predict column(s) ${escapeHtml((predictors || '').toUpperCase())} (${escapeHtml(predictorsColNameString)}) by ${escapeHtml(outputTypeLabel)} based modeling.</em>`;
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

    function refreshExploreCleaningUi() {
        const missSel = document.getElementById('exploreDropMissing');
        const imputeStrat = document.getElementById('exploreImputeStrategy');
        if (imputeStrat && missSel) {
            imputeStrat.disabled = missSel.value === 'none';
        }
        const z0 = document.getElementById('exploreDrop0');
        const zAct = document.getElementById('exploreZeroActionDiv');
        const zHandle = document.getElementById('exploreZeroHandle');
        if (zAct && z0) {
            if (z0.value === 'none') {
                zAct.classList.add('hidden');
                if (zHandle) zHandle.disabled = true;
            } else {
                zAct.classList.remove('hidden');
                if (zHandle) zHandle.disabled = false;
            }
        }
    }

    const exploreDropMissingEl = document.getElementById('exploreDropMissing');
    if (exploreDropMissingEl) {
        exploreDropMissingEl.addEventListener('change', refreshExploreCleaningUi);
    }
    const exploreDrop0El = document.getElementById('exploreDrop0');
    if (exploreDrop0El) {
        exploreDrop0El.addEventListener('change', refreshExploreCleaningUi);
    }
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
            const indicatorIndices = getColumnIndices(indicatorsSelect.value.toUpperCase().replace(/\s/g, ""));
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
            const indicatorIndices = getColumnIndices(indicatorsSelect.value.toUpperCase().replace(/\s/g, ""));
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
            const indicatorIndices = getColumnIndices(indicatorsInput.value.toUpperCase().replace(/\s/g, ""));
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

    // Helper function to show/hide both regular and advanced field containers
    function toggleFieldVisibility(regularId, advancedId, show) {
        const regularField = document.getElementById(regularId);
        const advancedField = document.getElementById(advancedId);
        if (regularField) {
            if (show) {
                regularField.classList.remove("hidden");
            } else {
                regularField.classList.add("hidden");
            }
        }
        if (advancedField) {
            if (show) {
                advancedField.classList.remove("hidden");
            } else {
                advancedField.classList.add("hidden");
            }
        }
    }

    // Handle displaying the hyperparameters for specific models
    const outputType1Element = document.getElementById("outputType1");
    if (outputType1Element) {
        outputType1Element.addEventListener("change", function() {
            let outputType = this.value;
            
            // Hide all fields initially (both regular and advanced)
            toggleFieldVisibility('ridgeFields', 'advancedRidgeFields', false); toggleFieldVisibility(null, 'advancedLinearFields', false);
            toggleFieldVisibility('lassoFields', 'advancedLassoFields', false);
            toggleFieldVisibility(null, 'advancedElasticNetFields', false);
            toggleFieldVisibility('logisticFields', 'advancedLogisticFields', false);
            toggleFieldVisibility('polynomialFields', null, false);
            toggleFieldVisibility('elasticNetFields', null, false);
            toggleFieldVisibility('SVMFields', 'advancedSVMFields', false);
            toggleFieldVisibility('RFFields', 'advancedRFFields', false);
            toggleFieldVisibility('PerceptronFields', 'advancedPerceptronFields', false);
            toggleFieldVisibility('MLPFields', 'advancedMLPFields', false);
            toggleFieldVisibility('K-NearestFields', 'advancedK-NearestFields', false);
            toggleFieldVisibility('GradientBoostingFields', 'advancedGradientBoostingFields', false);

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
    }
    
    // Listen for changes to predictors input
    const predictorsInput = document.getElementById('predictors');
    if (predictorsInput) {
        predictorsInput.addEventListener('input', updateMultiOutputModelAvailability);
        predictorsInput.addEventListener('change', updateMultiOutputModelAvailability);
        // Initial check
        updateMultiOutputModelAvailability();
    }

    // Displays the numeric models (Simple mode)
    const nModelsElement = document.getElementById("simpleNModels");
    if (nModelsElement) {
        nModelsElement.addEventListener("change", function() {
            let selectedModel = this.value;
            
            // Hide all fields (both regular and advanced)
            toggleFieldVisibility('AgglomerativeFields', 'advancedAgglomerativeFields', false);
            toggleFieldVisibility('GaussianFields', 'advancedGaussianFields', false);
            toggleFieldVisibility('KmeansFields', 'advancedKmeansFields', false);
            toggleFieldVisibility('Logistic_classifierFields', 'advancedLogistic_classifierFields', false);
            toggleFieldVisibility('MLP_classifierFields', 'advancedMLP_classifierFields', false);
            toggleFieldVisibility('RF_classifierFields', 'advancedRF_classifierFields', false);
            toggleFieldVisibility('SVC_classifierFields', 'advancedSVC_classifierFields', false);
            toggleFieldVisibility('ridgeFields', 'advancedRidgeFields', false); toggleFieldVisibility(null, 'advancedLinearFields', false);
            toggleFieldVisibility('lassoFields', 'advancedLassoFields', false);
            toggleFieldVisibility(null, 'advancedElasticNetFields', false);
            toggleFieldVisibility('logisticFields', 'advancedLogisticFields', false);
            toggleFieldVisibility('polynomialFields', null, false);
            toggleFieldVisibility('elasticNetFields', null, false);
            toggleFieldVisibility('SVMFields', 'advancedSVMFields', false);
            toggleFieldVisibility('RFFields', 'advancedRFFields', false);
            toggleFieldVisibility('PerceptronFields', 'advancedPerceptronFields', false);
            toggleFieldVisibility('MLPFields', 'advancedMLPFields', false);
            toggleFieldVisibility('K-NearestFields', 'advancedK-NearestFields', false);
            toggleFieldVisibility('GradientBoostingFields', 'advancedGradientBoostingFields', false);

            // Show fields based on selection (both regular and advanced)
            if (selectedModel === "TerraFORMER") {
                //terraformerFields.classList.remove("hidden");
            } else if (selectedModel === "Ridge") {
                toggleFieldVisibility('ridgeFields', null, true);
            } else if (selectedModel === "Lasso") {
                toggleFieldVisibility('lassoFields', null, true);
            } else if (selectedModel === "Logistic"){
                toggleFieldVisibility('logisticFields', null, true);
            } else if (selectedModel === "Polynomial") {
                toggleFieldVisibility('polynomialFields', null, true);
            } else if (selectedModel === "ElasticNet") {
                toggleFieldVisibility('elasticNetFields', null, true);
            } else if (selectedModel === "SVM") {
                toggleFieldVisibility('SVMFields', null, true);
            } else if (selectedModel === "RF") {
                toggleFieldVisibility('RFFields', null, true);
            } else if (selectedModel === "Perceptron") {
                toggleFieldVisibility('PerceptronFields', null, true);
            } else if (selectedModel === "MLP") {
                toggleFieldVisibility('MLPFields', null, true);
            } else if (selectedModel === "K-Nearest") {
                toggleFieldVisibility('K-NearestFields', null, true);
            } else if (selectedModel === "gradient_boosting") {
                toggleFieldVisibility('GradientBoostingFields', null, true);
            }
        });
    }

    // Displays the cluster models
    const clModelsElement = document.getElementById("simpleClModels");
    if (clModelsElement) {
        clModelsElement.addEventListener("change", function() {
        let selectedModel = this.value;
        
        // Hide all fields (both regular and advanced)
        toggleFieldVisibility('AgglomerativeFields', 'advancedAgglomerativeFields', false);
        toggleFieldVisibility('GaussianFields', 'advancedGaussianFields', false);
        toggleFieldVisibility('KmeansFields', 'advancedKmeansFields', false);
        toggleFieldVisibility('Logistic_classifierFields', 'advancedLogistic_classifierFields', false);
        toggleFieldVisibility('MLP_classifierFields', 'advancedMLP_classifierFields', false);
        toggleFieldVisibility('RF_classifierFields', 'advancedRF_classifierFields', false);
        toggleFieldVisibility('SVC_classifierFields', 'advancedSVC_classifierFields', false);
        toggleFieldVisibility('ridgeFields', 'advancedRidgeFields', false); toggleFieldVisibility(null, 'advancedLinearFields', false);
        toggleFieldVisibility('lassoFields', 'advancedLassoFields', false);
        toggleFieldVisibility(null, 'advancedElasticNetFields', false);
        toggleFieldVisibility('logisticFields', 'advancedLogisticFields', false);
        toggleFieldVisibility('polynomialFields', null, false);
        toggleFieldVisibility('elasticNetFields', null, false);
        toggleFieldVisibility('SVMFields', 'advancedSVMFields', false);
        toggleFieldVisibility('RFFields', 'advancedRFFields', false);
        toggleFieldVisibility('PerceptronFields', 'advancedPerceptronFields', false);
        toggleFieldVisibility('MLPFields', 'advancedMLPFields', false);
        toggleFieldVisibility('K-NearestFields', 'advancedK-NearestFields', false);
        toggleFieldVisibility('GradientBoostingFields', 'advancedGradientBoostingFields', false);
        // Additional clustering models
        toggleFieldVisibility(null, 'advancedAffinityPropagationFields', false);
        toggleFieldVisibility(null, 'advancedBisectingKmeansFields', false);
        toggleFieldVisibility(null, 'advancedHDBSCANFields', false);
        toggleFieldVisibility(null, 'advancedMeanshiftFields', false);
        toggleFieldVisibility(null, 'advancedMinibatchKmeansFields', false);
        toggleFieldVisibility(null, 'advancedOPTICSFields', false);

        // Show fields based on selection (both regular and advanced)
        if (selectedModel === 'agglo'){
            toggleFieldVisibility('AgglomerativeFields', null, true);
        }
        else if (selectedModel === 'gmm'){
            toggleFieldVisibility('GaussianFields', null, true);
        }
        else if (selectedModel === 'kmeans'){
            toggleFieldVisibility('KmeansFields', null, true);
        }
        else if (selectedModel === 'dbscan'){
            // DBSCAN fields already handled elsewhere
        }
        else if (selectedModel === 'birch'){
            // BIRCH fields already handled elsewhere
        }
        else if (selectedModel === 'spectral'){
            // Spectral fields already handled elsewhere
        }
        else if (selectedModel === 'affinity_propagation'){
            toggleFieldVisibility(null, null, true);
        }
        else if (selectedModel === 'bisecting_kmeans'){
            toggleFieldVisibility(null, null, true);
        }
        else if (selectedModel === 'hdbscan'){
            toggleFieldVisibility(null, null, true);
        }
        else if (selectedModel === 'meanshift'){
            toggleFieldVisibility(null, null, true);
        }
        else if (selectedModel === 'minibatch_kmeans'){
            toggleFieldVisibility(null, null, true);
        }
        else if (selectedModel === 'optics'){
            toggleFieldVisibility(null, null, true);
        }
        });
    }

    // Displays the classification models
    const classModelsElement = document.getElementById("simpleClassModels");
    if (classModelsElement) {
        classModelsElement.addEventListener("change", function() {
            let selectedModel = this.value;
            
            // Hide all fields (both regular and advanced)
            toggleFieldVisibility('AgglomerativeFields', 'advancedAgglomerativeFields', false);
            toggleFieldVisibility('GaussianFields', 'advancedGaussianFields', false);
            toggleFieldVisibility('KmeansFields', 'advancedKmeansFields', false);
            toggleFieldVisibility('Logistic_classifierFields', 'advancedLogistic_classifierFields', false);
            toggleFieldVisibility('MLP_classifierFields', 'advancedMLP_classifierFields', false);
            toggleFieldVisibility('RF_classifierFields', 'advancedRF_classifierFields', false);
            toggleFieldVisibility('SVC_classifierFields', 'advancedSVC_classifierFields', false);
            toggleFieldVisibility('ridgeFields', 'advancedRidgeFields', false); toggleFieldVisibility(null, 'advancedLinearFields', false);
            toggleFieldVisibility('lassoFields', 'advancedLassoFields', false);
            toggleFieldVisibility(null, 'advancedElasticNetFields', false);
            toggleFieldVisibility('logisticFields', 'advancedLogisticFields', false);
            toggleFieldVisibility('polynomialFields', null, false);
            toggleFieldVisibility('elasticNetFields', null, false);
            toggleFieldVisibility('SVMFields', 'advancedSVMFields', false);
            toggleFieldVisibility('RFFields', 'advancedRFFields', false);
            toggleFieldVisibility('PerceptronFields', 'advancedPerceptronFields', false);
            toggleFieldVisibility('MLPFields', 'advancedMLPFields', false);
            toggleFieldVisibility('K-NearestFields', 'advancedK-NearestFields', false);
            toggleFieldVisibility('GradientBoostingFields', 'advancedGradientBoostingFields', false);

            // Show fields based on selection (both regular and advanced)
            if (selectedModel === 'Logistic_classifier'){
                toggleFieldVisibility('Logistic_classifierFields', null, true);
            }
            else if (selectedModel === 'MLP_classifier'){
                toggleFieldVisibility('MLP_classifierFields', null, true);
            }
            else if (selectedModel === 'RF_classifier'){
                toggleFieldVisibility('RF_classifierFields', null, true);
            }
            else if (selectedModel === 'SVC_classifier'){
                toggleFieldVisibility('SVC_classifierFields', null, true);
            }
        });
    }

    // Displays the SVM hyperparamters based on selected kernal
    document.getElementById("kernel").addEventListener("change", function() {
        let kernel = this.value;
        let polykernelFields = document.getElementById("polykernelFields");
        let svmGamma = document.getElementById("svmGamma");

        if (kernel==='poly'){
            svmGamma.classList.remove('hidden');
            polykernelFields.classList.remove('hidden');
        }

        else if (kernel==='rbf'){
            polykernelFields.classList.add('hidden');
            svmGamma.classList.remove('hidden');
        }
        else {
            svmGamma.classList.add('hidden');
            polykernelFields.classList.add('hidden');
        }

    });

    // Displays the SVM classification hyperparamters based on selected kernal
    document.getElementById("Class_kernel").addEventListener("change", function() {
        let kernel = this.value;
        let class_polykernelFields = document.getElementById("Class_polykernelFields");
        let svcGamma = document.getElementById("SVCGammaContainer");

        if (kernel==='poly'){
            svcGamma.classList.remove('hidden');
            class_polykernelFields.classList.remove('hidden');
        }

        else if (kernel==='rbf'){
            class_polykernelFields.classList.add('hidden');
            svcGamma.classList.remove('hidden');
        }
        else {
            svcGamma.classList.add('hidden');
            class_polykernelFields.classList.add('hidden');
        }

    });

    // Displays or hides non required Ridge hyperparamters
    // Feature Selection toggle (works for both old and new locations)
    const featureSelectionMethod = document.getElementById('featureSelectionMethod');
    const featureSelectionParams = document.getElementById('featureSelectionParams');
    if (featureSelectionMethod && featureSelectionParams) {
        featureSelectionMethod.addEventListener('change', function() {
            if (this.value !== 'none') {
                featureSelectionParams.classList.remove('hidden');
            } else {
                featureSelectionParams.classList.add('hidden');
            }
        });
    }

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
    
    // Advanced SVM kernel change handler
    const advancedKernel = document.getElementById('advancedKernel');
    if (advancedKernel) {
        advancedKernel.addEventListener('change', function() {
            const polyFields = document.getElementById('advancedPolykernelFields');
            const gammaDiv = document.getElementById('advancedSvmGamma');
            if (this.value === 'poly') {
                if (polyFields) polyFields.classList.remove('hidden');
                if (gammaDiv) gammaDiv.classList.remove('hidden');
            } else {
                if (polyFields) polyFields.classList.add('hidden');
                if (this.value === 'rbf' || this.value === 'sigmoid') {
                    if (gammaDiv) gammaDiv.classList.remove('hidden');
                } else {
                    if (gammaDiv) gammaDiv.classList.add('hidden');
                }
            }
        });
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
    
    // Advanced model selectors - show/hide hyperparameter fields
    const advancedNModelsElement = document.getElementById("advancedNModels");
    if (advancedNModelsElement) {
        advancedNModelsElement.addEventListener("change", function() {
            let selectedModel = this.value;
            
            // Hide all fields (both regular and advanced)
            toggleFieldVisibility('ridgeFields', 'advancedRidgeFields', false); toggleFieldVisibility(null, 'advancedLinearFields', false);
            toggleFieldVisibility('lassoFields', 'advancedLassoFields', false);
            toggleFieldVisibility(null, 'advancedElasticNetFields', false);
            toggleFieldVisibility('logisticFields', 'advancedLogisticFields', false);
            toggleFieldVisibility('polynomialFields', null, false);
            toggleFieldVisibility('elasticNetFields', null, false);
            toggleFieldVisibility('SVMFields', 'advancedSVMFields', false);
            toggleFieldVisibility('RFFields', 'advancedRFFields', false);
            toggleFieldVisibility('PerceptronFields', 'advancedPerceptronFields', false);
            toggleFieldVisibility('MLPFields', 'advancedMLPFields', false);
            toggleFieldVisibility('K-NearestFields', 'advancedK-NearestFields', false);
            toggleFieldVisibility('GradientBoostingFields', 'advancedGradientBoostingFields', false);
            // Additional regression models
            toggleFieldVisibility(null, 'advancedAdaBoostFields', false);
            toggleFieldVisibility(null, 'advancedBaggingFields', false);
            toggleFieldVisibility(null, 'advancedDecisionTreeFields', false);
            toggleFieldVisibility(null, 'advancedSGDFields', false);
            toggleFieldVisibility(null, 'advancedHistGradientBoostingFields', false);
            toggleFieldVisibility(null, 'advancedHuberFields', false);
            toggleFieldVisibility(null, 'advancedQuantileFields', false);
            toggleFieldVisibility(null, 'advancedLinearSVRFields', false);
            toggleFieldVisibility(null, 'advancedNuSVRFields', false);
            toggleFieldVisibility(null, 'advancedPassiveAggressiveFields', false);
            toggleFieldVisibility(null, 'advancedRANSACFields', false);
            toggleFieldVisibility(null, 'advancedTheilSenFields', false);
            toggleFieldVisibility(null, 'advancedRadiusNeighborsFields', false);
            toggleFieldVisibility(null, 'advancedOMPFields', false);
            toggleFieldVisibility(null, 'advancedLARSFields', false);
            toggleFieldVisibility(null, 'advancedLARSCVFields', false);
            toggleFieldVisibility(null, 'advancedLassoCVFields', false);
            toggleFieldVisibility(null, 'advancedElasticNetCVFields', false);
            toggleFieldVisibility(null, 'advancedRidgeCVFields', false);

            // Show fields based on selection (both regular and advanced)
            if (selectedModel === "Linear") {
                toggleFieldVisibility(null, 'advancedLinearFields', true);
            } else if (selectedModel === "Ridge") {
                toggleFieldVisibility(null, 'advancedRidgeFields', true);
            } else if (selectedModel === "Lasso") {
                toggleFieldVisibility(null, 'advancedLassoFields', true);
            } else if (selectedModel === "Logistic"){
                toggleFieldVisibility(null, 'advancedLogisticFields', true);
            } else if (selectedModel === "Polynomial") {
                toggleFieldVisibility(null, null, true);
            } else if (selectedModel === "ElasticNet") {
                toggleFieldVisibility(null, 'advancedElasticNetFields', true);
            } else if (selectedModel === "SVM") {
                toggleFieldVisibility(null, 'advancedSVMFields', true);
            } else if (selectedModel === "RF") {
                toggleFieldVisibility(null, 'advancedRFFields', true);
            } else if (selectedModel === "Perceptron") {
                toggleFieldVisibility(null, 'advancedPerceptronFields', true);
            } else if (selectedModel === "MLP") {
                toggleFieldVisibility(null, 'advancedMLPFields', true);
            } else if (selectedModel === "K-Nearest") {
                toggleFieldVisibility(null, 'advancedK-NearestFields', true);
            } else if (selectedModel === "gradient_boosting") {
                toggleFieldVisibility(null, 'advancedGradientBoostingFields', true);
            } else if (selectedModel === "AdaBoost") {
                toggleFieldVisibility(null, 'advancedAdaBoostFields', true);
            } else if (selectedModel === "Bagging") {
                toggleFieldVisibility(null, 'advancedBaggingFields', true);
            } else if (selectedModel === "DecisionTree") {
                toggleFieldVisibility(null, 'advancedDecisionTreeFields', true);
            } else if (selectedModel === "SGD") {
                toggleFieldVisibility(null, 'advancedSGDFields', true);
            } else if (selectedModel === "HistGradientBoosting") {
                toggleFieldVisibility(null, 'advancedHistGradientBoostingFields', true);
            } else if (selectedModel === "Huber") {
                toggleFieldVisibility(null, 'advancedHuberFields', true);
            } else if (selectedModel === "Quantile") {
                toggleFieldVisibility(null, 'advancedQuantileFields', true);
            } else if (selectedModel === "LinearSVR") {
                toggleFieldVisibility(null, 'advancedLinearSVRFields', true);
            } else if (selectedModel === "NuSVR") {
                toggleFieldVisibility(null, 'advancedNuSVRFields', true);
            } else if (selectedModel === "PassiveAggressive") {
                toggleFieldVisibility(null, 'advancedPassiveAggressiveFields', true);
            } else if (selectedModel === "RANSAC") {
                toggleFieldVisibility(null, 'advancedRANSACFields', true);
            } else if (selectedModel === "TheilSen") {
                toggleFieldVisibility(null, 'advancedTheilSenFields', true);
            } else if (selectedModel === "RadiusNeighbors") {
                toggleFieldVisibility(null, 'advancedRadiusNeighborsFields', true);
            } else if (selectedModel === "OMP") {
                toggleFieldVisibility(null, 'advancedOMPFields', true);
            } else if (selectedModel === "LARS") {
                toggleFieldVisibility(null, 'advancedLARSFields', true);
            } else if (selectedModel === "LARSCV") {
                toggleFieldVisibility(null, 'advancedLARSCVFields', true);
            } else if (selectedModel === "LassoCV") {
                toggleFieldVisibility(null, 'advancedLassoCVFields', true);
            } else if (selectedModel === "ElasticNetCV") {
                toggleFieldVisibility(null, 'advancedElasticNetCVFields', true);
            } else if (selectedModel === "RidgeCV") {
                toggleFieldVisibility(null, 'advancedRidgeCVFields', true);
            }
        });
    }
    
    const advancedClModelsElement = document.getElementById("advancedClModels");
    if (advancedClModelsElement) {
        advancedClModelsElement.addEventListener("change", function() {
            let selectedModel = this.value;
            
            // Hide all fields (both regular and advanced)
            toggleFieldVisibility('AgglomerativeFields', 'advancedAgglomerativeFields', false);
            toggleFieldVisibility('GaussianFields', 'advancedGaussianFields', false);
            toggleFieldVisibility('KmeansFields', 'advancedKmeansFields', false);
            toggleFieldVisibility('Logistic_classifierFields', 'advancedLogistic_classifierFields', false);
            toggleFieldVisibility('MLP_classifierFields', 'advancedMLP_classifierFields', false);
            toggleFieldVisibility('RF_classifierFields', 'advancedRF_classifierFields', false);
            toggleFieldVisibility('SVC_classifierFields', 'advancedSVC_classifierFields', false);
            toggleFieldVisibility('ridgeFields', 'advancedRidgeFields', false); toggleFieldVisibility(null, 'advancedLinearFields', false);
            toggleFieldVisibility('lassoFields', 'advancedLassoFields', false);
            toggleFieldVisibility(null, 'advancedElasticNetFields', false);
            toggleFieldVisibility('logisticFields', 'advancedLogisticFields', false);
            toggleFieldVisibility('polynomialFields', null, false);
            toggleFieldVisibility('elasticNetFields', null, false);
            toggleFieldVisibility('SVMFields', 'advancedSVMFields', false);
            toggleFieldVisibility('RFFields', 'advancedRFFields', false);
            toggleFieldVisibility('PerceptronFields', 'advancedPerceptronFields', false);
            toggleFieldVisibility('MLPFields', 'advancedMLPFields', false);
            toggleFieldVisibility('K-NearestFields', 'advancedK-NearestFields', false);
            toggleFieldVisibility('GradientBoostingFields', 'advancedGradientBoostingFields', false);
            // Additional clustering models
            toggleFieldVisibility(null, 'advancedAffinityPropagationFields', false);
            toggleFieldVisibility(null, 'advancedBisectingKmeansFields', false);
            toggleFieldVisibility(null, 'advancedHDBSCANFields', false);
            toggleFieldVisibility(null, 'advancedMeanshiftFields', false);
            toggleFieldVisibility(null, 'advancedMinibatchKmeansFields', false);
            toggleFieldVisibility(null, 'advancedOPTICSFields', false);

            // Show fields based on selection (both regular and advanced)
            if (selectedModel === 'agglo'){
                toggleFieldVisibility(null, 'advancedAgglomerativeFields', true);
            }
            else if (selectedModel === 'gmm'){
                toggleFieldVisibility(null, 'advancedGaussianFields', true);
            }
            else if (selectedModel === 'kmeans'){
                toggleFieldVisibility(null, 'advancedKmeansFields', true);
            }
            else if (selectedModel === 'dbscan'){
                // DBSCAN fields already handled elsewhere
            }
            else if (selectedModel === 'birch'){
                // BIRCH fields already handled elsewhere
            }
            else if (selectedModel === 'spectral'){
                // Spectral fields already handled elsewhere
            }
            else if (selectedModel === 'affinity_propagation'){
                toggleFieldVisibility(null, 'advancedAffinityPropagationFields', true);
            }
            else if (selectedModel === 'bisecting_kmeans'){
                toggleFieldVisibility(null, 'advancedBisectingKmeansFields', true);
            }
            else if (selectedModel === 'hdbscan'){
                toggleFieldVisibility(null, 'advancedHDBSCANFields', true);
            }
            else if (selectedModel === 'meanshift'){
                toggleFieldVisibility(null, 'advancedMeanshiftFields', true);
            }
            else if (selectedModel === 'minibatch_kmeans'){
                toggleFieldVisibility(null, 'advancedMinibatchKmeansFields', true);
            }
            else if (selectedModel === 'optics'){
                toggleFieldVisibility(null, 'advancedOPTICSFields', true);
            }
        });
    }
    
    const advancedClassModelsElement = document.getElementById("advancedClassModels");
    if (advancedClassModelsElement) {
        advancedClassModelsElement.addEventListener("change", function() {
            let selectedModel = this.value;
            
            // Hide all fields (both regular and advanced)
            toggleFieldVisibility('AgglomerativeFields', 'advancedAgglomerativeFields', false);
            toggleFieldVisibility('GaussianFields', 'advancedGaussianFields', false);
            toggleFieldVisibility('KmeansFields', 'advancedKmeansFields', false);
            toggleFieldVisibility('Logistic_classifierFields', 'advancedLogistic_classifierFields', false);
            toggleFieldVisibility('MLP_classifierFields', 'advancedMLP_classifierFields', false);
            toggleFieldVisibility('RF_classifierFields', 'advancedRF_classifierFields', false);
            toggleFieldVisibility('SVC_classifierFields', 'advancedSVC_classifierFields', false);
            toggleFieldVisibility('ridgeFields', 'advancedRidgeFields', false); toggleFieldVisibility(null, 'advancedLinearFields', false);
            toggleFieldVisibility('lassoFields', 'advancedLassoFields', false);
            toggleFieldVisibility(null, 'advancedElasticNetFields', false);
            toggleFieldVisibility('logisticFields', 'advancedLogisticFields', false);
            toggleFieldVisibility('polynomialFields', null, false);
            toggleFieldVisibility('elasticNetFields', null, false);
            toggleFieldVisibility('SVMFields', 'advancedSVMFields', false);
            toggleFieldVisibility('RFFields', 'advancedRFFields', false);
            toggleFieldVisibility('PerceptronFields', 'advancedPerceptronFields', false);
            toggleFieldVisibility('MLPFields', 'advancedMLPFields', false);
            toggleFieldVisibility('K-NearestFields', 'advancedK-NearestFields', false);
            toggleFieldVisibility('GradientBoostingFields', 'advancedGradientBoostingFields', false);

            // Show fields based on selection (both regular and advanced)
            if (selectedModel === 'Logistic_classifier'){
                toggleFieldVisibility(null, 'advancedLogistic_classifierFields', true);
            }
            else if (selectedModel === 'MLP_classifier'){
                toggleFieldVisibility(null, 'advancedMLP_classifierFields', true);
            }
            else if (selectedModel === 'RF_classifier'){
                toggleFieldVisibility(null, 'advancedRF_classifierFields', true);
            }
            else if (selectedModel === 'SVC_classifier'){
                toggleFieldVisibility(null, 'advancedSVC_classifierFields', true);
            }
        });
    }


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
const CLEANING_BLOCKS = ['dataCleaningMissingWrapper', 'imputeDiv', 'dataCleaningZerosWrapper'];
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
        return name ? `The split keeps the mix of column ${name} the same in both halves.` : 'The split is stratified. Choose the column.';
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
        const seedText = seed && seed.value ? `Seed ${seed.value}.` : 'No seed is set. One is drawn for the run.';
        const group = ((document.getElementById('groupSplitColumn') || {}).value || '').trim().toUpperCase();
        const groupText = group ? ` All rows of one group in column ${group} stay on one side.` : '';
        const by = ((document.getElementById('scoreByColumn') || {}).value || '').trim().toUpperCase();
        const byText = by ? ` The results state the test scores of each value of column ${by}.` : '';
        const curveText = (document.getElementById('learningCurve') || {}).checked ? ' The run draws a learning curve.' : '';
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
    move(cleaningPanel, 'imputeDiv', false);           // its own handler shows it for a fill
    move(cleaningPanel, 'dataCleaningZerosWrapper', true);
    if (transformHead && transformHead.tagName === 'H3') {
        transformHead.classList.remove('hidden');
        textPanel.appendChild(transformHead);
    }
    move(textPanel, 'transformerOptionWrapper', true);
    move(textPanel, 'transformerYes', false);           // opens when "Yes" is chosen
    // A stray "Or" preceded a hidden autodetect button; it is not drawn.
    const optionWrap = document.getElementById('transformerOptionWrapper');
    if (optionWrap) {
        const walker = document.createTreeWalker(optionWrap, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
            if (node.textContent.trim().toLowerCase() === 'or') node.textContent = '';
        }
    }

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

/** Every change/done link reads the state of its panel. */
function syncPreprocessLinks() {
    document.querySelectorAll('#preprocessform .preprocess-change[data-panel]').forEach((link) => {
        const panel = document.getElementById(link.dataset.panel);
        if (panel) link.textContent = panel.classList.contains('hidden') ? 'expand ▸' : 'collapse ▾';
    });
    document.querySelectorAll('#preprocessSettingLines .preprocess-setting-line').forEach((wrap) => {
        const panel = wrap.querySelector('.preprocess-panel');
        const link = wrap.querySelector('.preprocess-change');
        if (panel && link) link.textContent = panel.classList.contains('hidden') ? 'expand ▸' : 'collapse ▾';
    });
}

/** A finding sentence; `panelKey` names the panel its change link toggles. */
/* Values such as <0.5 need a replacement rule before the run. The choice starts
   empty, so no rule is applied without a person picking one. */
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
        link.textContent = panel.classList.contains('hidden') ? 'expand ▸' : 'collapse ▾';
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
    const indicators = getColumnIndices(document.getElementById('indicators').value.toUpperCase().replace(/\s/g, ''));
    const target = isCluster ? [] : getColumnIndices(document.getElementById('predictors').value.toUpperCase().replace(/\s/g, ''));
    if (!indicators.length) {
        parkFindingPanels();
        host.innerHTML = '<p class="narrative-empty">DiGiTerra cannot read the feature columns. Use the form "A-D" or "A,B,C".</p>';
        return;
    }
    const body = JSON.stringify({ indicators: indicators, predictors: target });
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
    // The defaults are set when the upload, the columns or the task change. A person who
    // opens this page again finds the settings of the last visit. Before 2026-12-22 each
    // visit set the defaults again, and the next run dropped the rows with a blank.
    const defaultsKey = JSON.stringify([
        window.uploadSerial || 0, window.uploadedColumnNames || [], window.uploadDetectionLimitCount || 0, indicators, target,
        (document.getElementById('outputType1') || {}).value || '',
    ]);
    const setDefaults = !refusals.size && defaultsKey !== lastPreprocessDefaultsKey;
    if (!refusals.size) lastPreprocessDefaultsKey = defaultsKey;
    refusals.forEach((message) => {
        const line = preprocessSentence(columnNamesHtml(message), null);
        line.classList.add('error-text');
        line.setAttribute('role', 'alert');
        host.appendChild(line);
    });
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
        const sentence = `The ${one ? 'column' : 'columns'} ${columnListHtml(clean.zero_columns)} ${one ? 'contains' : 'contain'} a zero.`;
        host.appendChild(preprocessSentence(`${sentence} DiGiTerra will keep the zeros.`, 'cleaning'));
    }
    if (text && Array.isArray(text.transformer_indices) && text.transformer_indices.length) {
        found = true;
        const names = window.uploadedColumnNames || [];
        const codes = text.number_code_indices || [];
        const columnsAre = (indices) => {
            const one = indices.length === 1;
            const labels = columnListHtml(indices.map((i) => names[i] || indexToColumn(i)));
            return { subject: `The ${one ? 'column' : 'columns'} ${labels}`, one };
        };
        const inText = text.transformer_indices.filter((i) => !codes.includes(i));
        if (inText.length) {
            const { subject, one } = columnsAre(inText);
            host.appendChild(preprocessSentence(
                `${subject} ${one ? 'is' : 'are'} in text format. DiGiTerra will one-hot encode the ${one ? 'column' : 'columns'}.`, 'text'));
        }
        if (codes.length) {
            const { subject, one } = columnsAre(codes);
            host.appendChild(preprocessSentence(
                `${subject} ${one ? 'has' : 'have'} few different whole numbers. DiGiTerra will read the numbers as categories.`, 'text'));
        }
        if (setDefaults) {
            setPreprocessDefault('useTransformer', 'Yes');
            setPreprocessDefault('transformerColumn', text.transformer_indices.map(indexToColumn).join(', '));
        }
    }
    if (setDefaults && text && !(text.transformer_indices || []).length) {
        // The category columns of an earlier file or of earlier features do not stay in the field.
        setPreprocessDefault('useTransformer', 'No');
        setPreprocessDefault('transformerColumn', '');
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

/* The sentence on rows with a blank states the setting that is selected now. */
function syncBlankRowsSentence() {
    const words = document.getElementById('blankRowsSentence');
    if (!words) return;
    const count = Number(words.dataset.rows);
    const rows = count === 1 ? '1 row has a blank.' : `${count} rows have a blank.`;
    const strategy = (document.getElementById('imputeStrategy') || {}).value || 'none';
    const actions = {
        none: count === 1 ? 'DiGiTerra will remove the row.' : 'DiGiTerra will remove the rows.',
        mean: 'DiGiTerra will fill each blank with the column mean.',
        median: 'DiGiTerra will fill each blank with the column median.',
    };
    const action = actions[strategy] || `DiGiTerra will fill each blank with ${strategy}.`;
    words.textContent = `${rows} ${action} `;
}

function setPreprocessDefault(id, value) {
    const el = document.getElementById(id);
    if (!el) return;
    if (el.type === 'checkbox') el.checked = Boolean(value);
    else el.value = value;
    el.dispatchEvent(new Event('change', { bubbles: true }));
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
function applyStratifyDefault() {
    const task = (document.getElementById('outputType1') || {}).value;
    const toggle = document.getElementById('scalingYesNo');
    const column = document.getElementById('specificVariableSelect');
    if (!toggle) return;
    if (task === 'Classifier') {
        setPreprocessDefault('scalingYesNo', 'Yes');
        if (column && !column.value.trim()) {
            setPreprocessDefault('specificVariableSelect', (document.getElementById('predictors') || {}).value || '');
        }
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

function renderColumnPicker() {
    const host = document.getElementById('columnPicker');
    const names = window.uploadedColumnNames;
    if (!host) return;
    if (!Array.isArray(names) || !names.length) {
        host.innerHTML = '<p class="narrative-empty">Upload a file to list its columns.</p>';
        return;
    }
    const features = new Set(indicesFromBox('indicators'));
    const targets = new Set(indicesFromBox('predictors'));
    const isCluster = (document.getElementById('outputType1') || {}).value === 'Cluster';
    const rows = names.map((name, i) => {
        const letter = getColumnLetter(i);
        const safe = escapeHtml(String(name));
        return `<tr>
            <td class="column-picker-letter">${letter}</td>
            <td class="column-picker-name">${safe}</td>
            <td><input type="checkbox" data-role="feature" data-index="${i}" aria-label="Use ${safe} as a feature" ${features.has(i) ? 'checked' : ''}></td>
            <td><input type="checkbox" data-role="target" data-index="${i}" aria-label="Use ${safe} as the target" ${targets.has(i) ? 'checked' : ''} ${isCluster ? 'disabled' : ''}></td>
        </tr>`;
    }).join('');
    const search = names.length > 10
        ? `<input type="search" class="column-picker-search" placeholder="Filter ${names.length} columns by name or letter" aria-label="Filter the column list">`
        : '';
    host.innerHTML = `${search}<div class="column-picker-scroll"><table class="column-picker-table">
        <thead><tr><th>Column</th><th>Name</th><th>Feature</th><th>Target</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
        <p class="column-picker-count" aria-live="polite"></p>
        <p class="column-picker-actions"><button type="button" class="link-button" data-action="all">All other columns as features</button>
        <button type="button" class="link-button" data-action="none">Clear features</button></p>`;
}

function writeColumnPicker() {
    const host = document.getElementById('columnPicker');
    if (!host) return;
    const pick = (role) => [...host.querySelectorAll(`input[data-role="${role}"]:checked`)].map((b) => Number(b.dataset.index));
    const set = (id, value) => {
        const box = document.getElementById(id);
        if (!box || box.value === value) return;
        box.value = value;
        box.dispatchEvent(new Event('input', { bubbles: true }));
        box.dispatchEvent(new Event('change', { bubbles: true }));
    };
    set('indicators', columnLettersFromIndices(pick('feature')));
    set('predictors', columnLettersFromIndices(pick('target')));
}

function initColumnPicker() {
    const host = document.getElementById('columnPicker');
    const radios = document.querySelectorAll('input[name="columnEntryMode"]');
    if (!host || !radios.length) return;
    const showList = () => {
        const list = document.querySelector('input[name="columnEntryMode"][value="list"]');
        const on = !!(list && list.checked);
        host.hidden = !on;
        ['indicators', 'predictors'].forEach((id) => {
            const box = document.getElementById(id);
            if (box) box.readOnly = on;
        });
        if (on) renderColumnPicker();
    };
    radios.forEach((r) => r.addEventListener('change', showList));
    host.addEventListener('change', (event) => {
        const box = event.target;
        if (!box.dataset || !box.dataset.role) return;
        // A column is a feature or the target, not both.
        const other = host.querySelector(`input[data-role="${box.dataset.role === 'feature' ? 'target' : 'feature'}"][data-index="${box.dataset.index}"]`);
        if (box.checked && other) other.checked = false;
        writeColumnPicker();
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
        host.querySelectorAll('input[data-role="feature"]').forEach((b) => {
            const target = host.querySelector(`input[data-role="target"][data-index="${b.dataset.index}"]`);
            b.checked = action === 'all' && !(target && target.checked);
        });
        writeColumnPicker();
    });
    document.addEventListener('digiterra:upload-complete', () => { if (!host.hidden) renderColumnPicker(); });
    document.addEventListener('digiterra:columns-changed', () => { if (!host.hidden) renderColumnPicker(); });
    const task = document.getElementById('outputType1');
    if (task) task.addEventListener('change', () => { if (!host.hidden) renderColumnPicker(); });
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initColumnPicker);
else initColumnPicker();
