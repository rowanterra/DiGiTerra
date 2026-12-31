/**
 * App shell: welcome, nav, popups, goToModelPreprocessing fallback. Depends on core.js and feature modules (upload, preprocess, modeling, inference).
 */
function welcomePage(){
    console.log('welcomePage function called');
    try {
        let welcomeDiv = document.getElementById("welcome")
        if (welcomeDiv) {
            welcomeDiv.classList.add("hidden")
        }

        // Show the app tabs toolbar
        if (appTabs) {
            appTabs.classList.remove('hidden');
        }

        // Use showTab to properly show the upload section
        showTab('upload')
    } catch (error) {
        console.error('Error in welcomePage:', error);
    }
}

// Also add event listener as backup in case inline onclick doesn't work
function setupStartModelingButton() {
    const startModelingButton = document.getElementById('startModelingButton');
    if (startModelingButton) {
        // Remove existing onclick to avoid double-firing, use addEventListener instead
        startModelingButton.onclick = null;
        startModelingButton.addEventListener('click', function(e) {
            e.preventDefault();
            e.stopPropagation();
            welcomePage();
        });
    }
}

// The welcome screen changes the view only. The server keeps the data and the model,
// and a run in progress continues. Restart is the control that clears them.
const LOGO_QUESTION = 'Return to the welcome screen? The data and the model are kept. Restart clears them.';

// Function to reset to welcome screen (full restart when user clicks logo)
function resetToWelcomeScreen() {
    // Show welcome screen
    const welcomeDiv = document.getElementById('welcome');
    if (welcomeDiv) {
        welcomeDiv.classList.remove('hidden');
    }
    
    // Hide app tabs
    const appTabs = document.getElementById('appTabs');
    if (appTabs) {
        appTabs.classList.add('hidden');
    }
    
    // Hide all main sections (use correct id: fileuploaddiv, not fileUpload)
    const fileUploadEl = document.getElementById('fileuploaddiv');
    const documentationSection = document.getElementById('documentationSection');
    const userInputSection = document.getElementById('userInputSection');
    const predictionDiv = document.getElementById('predictionDiv');
    const processingDiv = document.getElementById('processingDiv');
    const modelPreprocessingDiv = document.getElementById('modelPreprocessingDiv');
    const modelingDiv = document.getElementById('modelingDiv');
    
    if (fileUploadEl) fileUploadEl.classList.add('hidden');
    if (documentationSection) documentationSection.classList.add('hidden');
    if (userInputSection) userInputSection.classList.add('hidden');
    if (predictionDiv) predictionDiv.classList.add('hidden');
    if (processingDiv) processingDiv.classList.add('hidden');
    if (modelPreprocessingDiv) modelPreprocessingDiv.classList.add('hidden');
    if (modelingDiv) modelingDiv.classList.add('hidden');
    
    // Restore upload section to initial state so "Start Modeling" shows the upload page again
    const uploadHeader = document.getElementById('uploadHeader');
    if (uploadHeader) uploadHeader.textContent = 'Upload Data';
    const uploadCard = document.querySelector('.upload-card');
    if (uploadCard) uploadCard.classList.remove('section-header');
    const uploadFormEl = document.getElementById('uploadForm');
    if (uploadFormEl) {
        uploadFormEl.classList.remove('hidden');
        uploadFormEl.style.display = '';
    }
    const columnSection = document.getElementById('columnsection');
    if (columnSection) columnSection.classList.add('hidden');
    // The table, its choices and the results stay on their pages, as the question says.

    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Set up header logo click handler
function setupHeaderLogoClick() {
    const headerLogo = document.getElementById('headerLogo');
    if (headerLogo) {
        headerLogo.addEventListener('click', function() {
            if (confirm(LOGO_QUESTION)) {
                resetToWelcomeScreen();
            }
        });
        
        // Also handle keyboard navigation (Enter/Space)
        headerLogo.addEventListener('keydown', function(e) {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                if (confirm(LOGO_QUESTION)) {
                    resetToWelcomeScreen();
                }
            }
        });
        
        // Add hover effect
        headerLogo.style.transition = 'opacity 0.2s';
        headerLogo.addEventListener('mouseenter', function() {
            this.style.opacity = '0.8';
        });
        headerLogo.addEventListener('mouseleave', function() {
            this.style.opacity = '1';
        });
    }
}

// Set up button when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function() {
        setupStartModelingButton();
        setupHeaderLogoClick();
        setupContinueToModelPreprocessing();
    });
} else {
    // DOM is already loaded
    setupStartModelingButton();
    setupHeaderLogoClick();
    setupContinueToModelPreprocessing();
}

function setupContinueToModelPreprocessing() {
    // Expose globally so inline onclick on the button can call it (works even if addEventListener fails)
    window.goToModelPreprocessing = function() {
        try {
            if (typeof showTab === 'function') {
                showTab('model-preprocessing');
            }
            var section = document.getElementById('userInputSection');
            var uploadDiv = document.getElementById('fileuploaddiv');
            if (section) {
                section.classList.remove('hidden');
                section.style.display = '';
            }
            if (uploadDiv) {
                uploadDiv.classList.add('hidden');
            }
            var tabs = document.querySelectorAll('.tab-button[data-tab]');
            tabs.forEach(function(b) {
                b.classList.toggle('active', b.dataset.tab === 'model-preprocessing');
            });
            window.scrollTo(0, 0);
        } catch (err) {
            console.error('goToModelPreprocessing failed:', err);
        }
    };

    var btn = document.getElementById('continueToModelPreprocessing');
    if (btn) {
        btn.addEventListener('click', function(e) {
            e.preventDefault();
            e.stopPropagation();
            window.goToModelPreprocessing();
        });
    }
}


/* Called from HTML (onclick) */
/* eslint-disable-next-line no-unused-vars */
function moveToModelPreprocess(){
    showTab('model-preprocessing')
}
    // // opens popup
// function openPopup() {
//     document.getElementById("popup").style.display = "flex";
// }

    //closes the popup for glossary
/* Called from HTML (onclick) */
/* eslint-disable-next-line no-unused-vars */
function closePopup() {
    document.getElementById("popup").style.display = "none";
}
    // opens the 'are you sure you want to restart' popup when user clicks use new dataset
/* Called from HTML (onclick) */
/* eslint-disable-next-line no-unused-vars */
function openResetPopup(replacing = false){
    const say = (id, text) => { document.getElementById(id).textContent = text; };
    say('resetPopupTitle', replacing ? 'Replace the file?' : 'Restart and discard the session?');
    say('resetPopupText', `${replacing ? 'Replacing the file' : 'Restart'} clears the uploaded data and every result. A run in progress is stopped.`);
    say('resetPopupConfirm', replacing ? 'Replace' : 'Restart');
    document.getElementById("resetPopup").showModal();
}
    // closes the 'are you sure you want to restart' popup
/* Called from HTML (onclick) */
/* eslint-disable-next-line no-unused-vars */
function closeResetPopup(){
    document.getElementById("resetPopup").close();
}

    /// handles 'Change Columns or Output Type' Button - goes back to user input page 
/* eslint-disable-next-line no-unused-vars */
function differentColumns(){
    NumericResultDiv.classList.add("hidden")
    ClusterResultDiv.classList.add('hidden')
    ClassifierResultDiv.classList.add('hidden')
    errorDiv.classList.add("hidden")
    

    let columnDiv = document.getElementById('columnsection');
    columnDiv.classList.add('hidden');
    let fileuploaddiv = document.getElementById('fileuploaddiv');
    fileuploaddiv.classList.add('hidden');
    let userInputSection = document.getElementById('userInputSection');
    userInputSection.classList.remove('hidden');
    
    let columnSelection = document.getElementById('columnSelection');
    columnSelection.dataset.ready = 'false';
    columnSelection.style.display = 'none';
    showTab('model-preprocessing');

    showModelSettings();
}
    // when user clicks 'restart' 
/* Called from HTML (onclick) */
/* eslint-disable-next-line no-unused-vars */
function fileUploadPage(){
    // The server stops a run in progress and starts a session with no data and no model.
    fetch('/restart-session', { method: 'POST' }).catch(() => {}).finally(() => location.reload());
}

// function runModelAgain(){
//     fileUpload.classList.add('hidden');
//     NumericResultDiv.classList.add('hidden');
//     ClassifierResultDiv.classList.add('hidden');
//     ClusterResultDiv.classList.add('hidden');
//     columnSelection.style.display = 'block';
//     errorDiv.classList.add('hidden');

// }

//go to prediction page
/* eslint-disable-next-line no-unused-vars */
function predictionPage(){
    if (columnSelection) columnSelection.style.display = 'none';
    const predDiv = getCachedElement('predictionDiv');
    showElement(predDiv);
    showTab('historic');
}
// Reset Inference tab to "ready for new upload" so user can upload a different dataset
function resetInferenceUI() {
    const uploadPredictDf = document.getElementById('uploadPredictDf');
    const predictionResults = document.getElementById('predictionResults');
    const predictionErrorDiv = document.getElementById('predictionErrorDiv');
    const predictFileInput = document.getElementById('predictFile');
    if (uploadPredictDf) {
        uploadPredictDf.classList.remove('hidden');
        uploadPredictDf.style.display = '';
    }
    if (predictionResults) {
        predictionResults.classList.add('hidden');
        predictionResults.innerHTML = '';
    }
    if (predictionErrorDiv) {
        predictionErrorDiv.classList.add('hidden');
        predictionErrorDiv.innerHTML = '';
    }
    if (predictFileInput) {
        predictFileInput.value = '';
    }
}

// Upload new prediction file (e.g. after "Predict Another Dataset")
/* eslint-disable-next-line no-unused-vars */
function newPredict(){
    resetInferenceUI();
}

// goes back to model from prediction page
/* Called from HTML (onclick) */
/* eslint-disable-next-line no-unused-vars */
function backToModel(){
    if (columnSelection) columnSelection.style.display = 'block';
    hideElement(predictionDiv);
    hideElement(predictionResultsDiv);
    showTab('modeling');
}

// Helper function to copy hyperparameter values from Simple to Advanced
function copyHyperparametersToAdvanced(selectedModel, _outputType) {
    // Wait a bit more for hyperparameter fields to be visible after model change
    setTimeout(() => {
        // Define mappings: simpleFieldId -> advancedFieldId
        // Note: Non-essential hyperparameters share the same IDs between Simple and Advanced
        // Only essential ones and sliders need mapping
        const fieldMappings = {};
        
        // Common patterns for different models
        if (selectedModel === 'Ridge') {
            fieldMappings['RidgeAlpha'] = 'advancedRidgeAlpha';
            fieldMappings['nonreqRidgeSlider'] = 'advancedNonreqRidgeSlider';
        } else if (selectedModel === 'Lasso') {
            fieldMappings['LassoAlpha'] = 'advancedLassoAlpha';
            fieldMappings['nonreqLassoSlider'] = 'advancedNonreqLassoSlider';
        } else if (selectedModel === 'ElasticNet') {
            fieldMappings['ENAlpha'] = 'advancedENAlpha';
            fieldMappings['l1_ratio'] = 'advancedL1_ratio';
        } else if (selectedModel === 'SVM') {
            fieldMappings['C'] = 'advancedC';
            fieldMappings['kernel'] = 'advancedKernel';
            fieldMappings['nonreqSVMSlider'] = 'advancedNonreqSVMSlider';
            fieldMappings['svmGamma'] = 'advancedSvmGamma';
            fieldMappings['degree'] = 'advancedDegree';
        } else if (selectedModel === 'RF') {
            fieldMappings['RFn_estimators'] = 'advancedRFn_estimators';
            fieldMappings['nonreqRFSlider'] = 'advancedNonreqRFSlider';
        } else if (selectedModel === 'MLP') {
            fieldMappings['hidden_layer_sizes1'] = 'advancedHidden_layer_sizes1';
            fieldMappings['hidden_layer_sizes2'] = 'advancedHidden_layer_sizes2';
            fieldMappings['hidden_layer_sizes3'] = 'advancedHidden_layer_sizes3';
            fieldMappings['activation'] = 'advancedActivation';
            fieldMappings['nonreqMLPSlider'] = 'advancedNonreqMLPSlider';
        } else if (selectedModel === 'K-Nearest') {
            fieldMappings['KNearest'] = 'advancedKNearest';
            fieldMappings['nonreqKNearestSlider'] = 'advancedNonreqKNearestSlider';
        } else if (selectedModel === 'gradient_boosting') {
            fieldMappings['GBn_estimators'] = 'advancedGBn_estimators';
            fieldMappings['nonreqGBSlider'] = 'advancedNonreqGBSlider';
        } else if (selectedModel === 'Logistic_classifier') {
            fieldMappings['nonreqLogisticClassifierSlider'] = 'advancedNonreqLogisticClassifierSlider';
        } else if (selectedModel === 'MLP_classifier') {
            fieldMappings['Class_hidden_layer_sizes1'] = 'advancedClass_hidden_layer_sizes1';
            fieldMappings['Class_hidden_layer_sizes2'] = 'advancedClass_hidden_layer_sizes2';
            fieldMappings['Class_hidden_layer_sizes3'] = 'advancedClass_hidden_layer_sizes3';
            fieldMappings['Class_activation'] = 'advancedClass_activation';
            fieldMappings['nonreqMLPClassifierSlider'] = 'advancedNonreqMLPClassifierSlider';
        } else if (selectedModel === 'RF_classifier') {
            fieldMappings['Class_RFn_estimators'] = 'advancedClass_RFn_estmators'; // Note: typo in HTML
            fieldMappings['nonreqRFClassifierSlider'] = 'advancedNonreqRFClassifierSlider';
        } else if (selectedModel === 'SVC_classifier') {
            fieldMappings['Class_C'] = 'advancedClass_C';
            fieldMappings['Class_kernel'] = 'advancedClass_kernel';
            fieldMappings['nonreqSVCClassifierSlider'] = 'advancedNonreqSVCClassifierSlider';
        }
        
        // Copy all mapped fields (essential hyperparameters and sliders)
        for (const [simpleId, advancedId] of Object.entries(fieldMappings)) {
            const simpleField = document.getElementById(simpleId);
            const advancedField = document.getElementById(advancedId);
            
            if (simpleField && advancedField) {
                if (simpleField.type === 'checkbox') {
                    // Copy checkbox state
                    advancedField.checked = simpleField.checked;
                    // Trigger change event if it's a slider that shows/hides fields
                    if (simpleId.includes('Slider')) {
                        advancedField.dispatchEvent(new Event('change'));
                    }
                } else if (simpleField.tagName === 'SELECT') {
                    // Copy select value
                    advancedField.value = simpleField.value;
                } else if (simpleField.type === 'number' || simpleField.type === 'text') {
                    // Copy input value
                    advancedField.value = simpleField.value;
                }
            }
        }
        
        // Copy non-essential hyperparameters (they share the same IDs between Simple and Advanced)
        // List of common non-essential field IDs that are shared
        const sharedFieldIds = [
            'RidgeFitIntersept', 'RidgeCopyX', 'RidgePositive', 'RidgeMaxIter', 'RidgeTol', 'RidgeSolver',
            'LassoFitIntersept', 'LassoPrecompute', 'LassoCopyX', 'LassoWarmStart', 'LassoSelection', 'LassoMaxIter', 'LassoTol',
            'SVMcoef0', 'SVMCacheSize', 'SVMverbose', 'SVMtol',
            'RFoobScore', 'RFCriterion', 'RFmin_weight_fraction_leaf', 'RFMinImpurityDecrease', 'RFMax_depth', 'RFMin_samples_split', 'RFMin_samples_leaf',
            'MLPAlpha', 'MLPBatchSize', 'MLPValidationFraction', 'MLPLearningRate', 'MLPLearningRateInit',
            'metric', 'KNearestMetricParams',
            'GBCriterion', 'GBMax_depth', 'GBMinWeightFractionLeaf', 'GBMinImpurityDecrease', 'GBAlpha',
            'Class_LogisticDual', 'Class_LogisticFitIntercept', 'Class_LogisticSolver', 'Class_LogisticWarmStart', 'Class_CLogistic', 'Class_Logistic_penalty', 'Class_LogisticTol', 'Class_Logisticintercept_scaling', 'Class_LogisticClassWeight',
            'Class_MLPAlpha', 'Class_MLPBatchSize', 'Class_MLPValidationFraction', 'Class_MLPLearningRate', 'Class_MLPLearningRateInit',
            'Class_RFoobScore', 'Class_RFCriterion', 'Class_RFmin_weight_fraction_leaf', 'Class_RFMinImpurityDecrease', 'Class_RFMax_depth', 'Class_RFMin_samples_split', 'Class_RFMin_samples_leaf',
            'Class_SVMcoef0', 'Class_SVMCacheSize', 'Class_SVMClassWeight', 'Class_SVMdecisionFunctionShape', 'Class_SVMprobability', 'Class_SVMBreakTies', 'Class_SVMverbose', 'Class_SVMtol', 'Class_SVMdegree'
        ];
        
        sharedFieldIds.forEach(fieldId => {
            const simpleField = document.getElementById(fieldId);
            const advancedField = document.getElementById(fieldId);
            
            if (simpleField && advancedField) {
                if (simpleField.type === 'checkbox') {
                    advancedField.checked = simpleField.checked;
                } else if (simpleField.tagName === 'SELECT') {
                    advancedField.value = simpleField.value;
                } else if (simpleField.type === 'number' || simpleField.type === 'text') {
                    advancedField.value = simpleField.value;
                }
            }
        });
    }, 300); // Wait a bit longer for fields to be visible
}

// Navigate to Advanced Modeling page with the currently selected model
/* eslint-disable-next-line no-unused-vars */
function navigateToAdvancedWithModel(){
    // Get output type
    const outputType = getCachedElement('outputType1');
    if (!outputType || !outputType.value) {
        const errorDiv = getCachedElement('errorDiv');
        if (errorDiv) {
            showError(errorDiv, 'Select a model before you open Advanced Modeling.');
            errorDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
        return;
    }
    
    // Get the selected model from Simple Modeling page
    let selectedModel = '';
    let advancedModelSelector = null;
    
    if (outputType.value === 'Numeric') {
        const modelSelect = document.getElementById('nModels');
        if (modelSelect && modelSelect.value) {
            selectedModel = modelSelect.value;
            advancedModelSelector = 'advancedNModels';
        }
    } else if (outputType.value === 'Classifier') {
        const modelSelect = document.getElementById('classModels');
        if (modelSelect && modelSelect.value) {
            selectedModel = modelSelect.value;
            advancedModelSelector = 'advancedClassModels';
        }
    } else if (outputType.value === 'Cluster') {
        const modelSelect = document.getElementById('clModels');
        if (modelSelect && modelSelect.value) {
            selectedModel = modelSelect.value;
            advancedModelSelector = 'advancedClModels';
        }
    }
    
    if (!selectedModel) {
        const errorDiv = getCachedElement('errorDiv');
        if (errorDiv) {
            showError(errorDiv, 'Select a model before you open Advanced Modeling.');
            errorDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
        return;
    }
    
    // Navigate to unified Modeling page and switch to Advanced mode
    showTab('modeling');
    
    // Switch to Advanced mode and set the model after a short delay
    setTimeout(() => {
        // Switch to Advanced mode
        const advancedModeRadio = document.getElementById('advancedMode');
        if (advancedModeRadio) {
            advancedModeRadio.checked = true;
            switchModelingMode('advanced');
        }
        
        // Update output type display to show correct model selectors
        updateOutputTypeDisplay(outputType.value);
        
        // Set the selected model
        if (advancedModelSelector) {
            const advancedSelect = document.getElementById(advancedModelSelector);
            if (advancedSelect) {
                // Map model names if needed (some models might have different names)
                let modelValue = selectedModel;
                
                // Handle model name mappings if any
                if (selectedModel === 'TerraFORMER' && outputType.value === 'Numeric') {
                    // TerraFORMER might not be available on Advanced page, use Linear as fallback
                    modelValue = 'Linear';
                }
                
                // Check if the option exists
                const optionExists = Array.from(advancedSelect.options).some(opt => opt.value === modelValue);
                if (optionExists) {
                    advancedSelect.value = modelValue;
                    // Trigger change event to show hyperparameters
                    advancedSelect.dispatchEvent(new Event('change'));
                    
                    // Copy hyperparameters from Simple to Advanced
                    copyHyperparametersToAdvanced(selectedModel, outputType.value);
                } else {
                    // If exact match doesn't exist, try to find a similar one or use first available
                    console.log(`Model ${modelValue} not found in Advanced page, using first available option`);
                }
            }
        }
    }, 100);
}

// Global variables for progress tracking (set/read by modeling.js)
let progressEventSource = null;
// The run that this page started last: { mode, outputType }, as they were at the start.
let runOnPage = null;
// True from the request of a run until the answer of the server.
let runStarting = false;
/* eslint-disable-next-line no-unused-vars */
let sessionId = null;
/* eslint-disable-next-line no-unused-vars */
let processResultData = null;

// The mode cannot change while a run is in progress: the Stop button and the
// progress display belong to the mode that started the run.
function aRunIsGoingOn() {
    return runStarting || Boolean(progressEventSource);
}

function syncRunLock() {
    const running = aRunIsGoingOn();
    document.querySelectorAll('input[name="modelingMode"]').forEach((radio) => {
        radio.disabled = running;
        const label = radio.closest('.modeling-mode-option');
        if (label) label.title = running ? 'Stop the run or wait for the result before changing the mode.' : '';
    });
    ['advancedOptimizationSubmitButton', 'advancedOptimizationLegacySubmitButton'].forEach((id) => {
        const button = document.getElementById(id);
        if (!button) return;
        button.disabled = running;
        button.textContent = running ? 'Running...' : 'Run Model with Advanced Options';
    });
    if (!running) window.setTimeout(endRunForKeyboard, 0);
}

// Stop button, and a change of model during a run. The server ends the run; the
// session keeps the model of the last finished run.
/* eslint-disable-next-line no-unused-vars */
function stopModelRun() {
    fetch('/stop-run', { method: 'POST' })
        .then((response) => response.json())
        .catch(() => ({}))
        .then((answer) => {
            // A run that is already writing its results cannot be stopped. The result arrives in a moment.
            if (answer && answer.running) return;
            showRunStopped();
        });
}

// Put the page back into the state before the run, with a note that the run was stopped.
function showRunStopped() {
    if (progressEventSource) {
        progressEventSource.close();
        progressEventSource = null;
    }
    syncRunLock();

    const currentMode = runOnPage ? runOnPage.mode : 'simple';
    announceRun('The run was stopped.');

    let stopButton, runButton, loadingDiv;
    if (currentMode === 'automl') {
        stopButton = document.getElementById('stopAutomlButton');
        runButton = document.getElementById('automlSubmitButton');
        loadingDiv = document.getElementById('automlLoading');
    } else if (currentMode === 'advanced') {
        stopButton = document.getElementById('stopAdvancedButton');
        runButton = getAdvancedRunSubmitButton();
        loadingDiv = getAdvancedLoadingDiv();
    } else {
        stopButton = document.getElementById('stopSimpleButton');
        runButton = getCachedElement('processButton');
        loadingDiv = getCachedElement('loading');
    }

    if (stopButton) stopButton.style.display = 'none';
    if (runButton) {
        runButton.disabled = false;
        if (currentMode === 'automl') {
            runButton.textContent = 'Run AutoML';
        } else if (currentMode === 'advanced') {
            runButton.textContent = 'Run Model with Advanced Options';
        } else {
            runButton.textContent = 'Run This Model';
        }
    }

    if (loadingDiv) {
        loadingDiv.classList.remove('hidden');
        loadingDiv.innerHTML = `
            <p style="color: #d32f2f; font-weight: 600; margin-bottom: 8px;">Model run stopped</p>
            <p style="color: #666;">The run was stopped. A model of an earlier finished run stays in the session.</p>
        `;
    }
}

// Leaving the page (reload, Back, closing the window) ends the page's run. Without
// this the run would go on with no page to show the progress or the result.
function stopRunOnLeave() {
    if (!progressEventSource) return;
    // A beacon is sent even while the page unloads. A beacon has no headers, so the token goes in the form.
    const form = new FormData();
    form.append('csrf_token', csrfToken());
    navigator.sendBeacon(withApiRoot('/stop-run'), form);
    progressEventSource.close();
    progressEventSource = null;
}
window.addEventListener('pagehide', stopRunOnLeave);
// A click on a download link starts a navigation that does not leave the page, so the
// run goes on. Any other navigation away from the page (reload, Back, another address) ends the run.
let lastDownloadClick = 0;
document.addEventListener('click', (event) => {
    const link = event.target && event.target.closest ? event.target.closest('a[href]') : null;
    if (!link) return;
    if (link.hasAttribute('download') || /\/(download|export-bundle|user-visualizations)(\/|\?|$)/.test(link.getAttribute('href'))) {
        lastDownloadClick = Date.now();
    }
}, true);
window.addEventListener('beforeunload', () => {
    if (Date.now() - lastDownloadClick > 3000) stopRunOnLeave();
});

// Handle column selection and processing

/// Section 6: running the model
    //after user selects model and hyperparameters


/* ==========================================================================
   Hover explanations on the classic page (review of 2026-09-27).

   The guided page explains every control on hover of its label and on keyboard
   focus of the control. The classic page had none. The same mechanism is used
   here: the words of a label take a dotted underline, the explanation opens on
   hover or focus, stays open while the pointer is over it, and closes on Escape
   (WCAG 1.4.13). Page controls are explained by id; hyperparameter fields by the
   scikit-learn name their label carries ("Max Depth (int or None):" reads as
   max_depth), so one sentence serves every model that has the parameter.
   ========================================================================== */
(function classicHelp() {
    const GAMMA_HELP = 'Kernel coefficient for rbf, poly, and sigmoid kernels. A larger value for rbf limits the influence of a training row to nearer rows. Accepts: scale, auto, or a number.';
    const HELP = {
        file: 'A table with one header row. CSV, TSV, delimited TXT, Excel (.xlsx, .xlsm) and Parquet are read. The file goes to this server only.',
        corrCols: 'Columns used for the statistics, correlation matrix, and pairplot, as letters: "C-F" or "B,D,F". Text columns are skipped by the correlation.',
        exploreDropMissing: 'Where the action for blanks applies: the selected columns, or all columns of the file.',
        exploreZeroHandle: 'For data where zero means not measured. Keeps the zeros, removes the rows with a zero, or replaces the zeros with the column mean, the column median, or 0.01.',
        outputType1: 'Classification predicts a class label. Regression predicts a number. Clustering groups rows without a target. The examples come with a type selected, and another type can be chosen.',
        indicators: 'Columns used as model inputs, as spreadsheet letters: "B-G" or "B,C,E". Identifier columns and anything that leaks the target should be left out.',
        predictors: 'The target column, as a spreadsheet letter. Regression takes several columns for most models, as in "C-D". The selected type decides between regression and classification.',
        useTransformer: 'Text columns cannot enter an estimator as they are. One-hot encoding turns each text value into its own 0/1 column. The page detects text columns itself. A column of whole numbers stays a number, also when it has few different values. To read such a column as categories, for example the number of a site, select Yes and add its letter.',
        transformerColumn: 'The columns to one-hot encode, as letters: text columns, and number columns whose values are codes, such as the number of a site.',
        imputeStrategy: 'What to do with a blank in a modeling column. The row is removed, or the blank is filled with the column mean or median of the training rows, with 0, or with 0.01.',
        zeroHandle: 'What to do with zeros in the modeling columns, for data where zero means not measured: keep them, remove the rows, or fill them.',
        scalingYesNo: 'Gives the training and test sets about the same proportions of one column. A rare class or a site is then not left out of the test rows by chance.',
        specificVariableSelect: 'The column whose mix the split preserves.',
        quantileBins: 'A numeric column is stratified by binning it first: equal-count quantiles, or thresholds typed in the box.',
        scaler: 'Rescales the features before fitting. Trees do not need it. Distance and linear models often do. Standard centers to mean zero and unit variance, quantile maps the values to a uniform distribution, and robust uses the median and quartiles.',
        seedValue: 'The seed for random steps, written to the run record. The same seed, settings, data, and package versions give the same split. With no seed, a random one is used and written to the run record.',
        trainSize: 'The fraction of rows the model is fitted on. The rest is held out as the test set. 0.80 keeps one row in five for testing.',
        testSize: 'The fraction held out for the test score. It follows the train size.',
        simpleClassModels: 'The estimator to fit, from scikit-learn.',
        simpleNModels: 'The estimator to fit, from scikit-learn.',
        simpleClModels: 'The clustering method. Some methods take the number of groups as a setting, and other methods find the number.',
        unitName: 'Written beside the metrics in the result and the model card. It changes no number. "u*" is read as the micro sign.',
        sigfig: 'Decimal places shown for the metrics. The predictions file is always written at full precision.',
        quantiles: 'Number of equal-count groups that the numeric column is cut into. Every group keeps its share of rows in the training and test sets.',
        bins: 'Edges of the groups of the numeric column, from low to high. "0,0.5,10,inf" gives three groups. Every value of the column lies between the first and the last edge.',
        binsLabel: 'One name for each group, in the order of the thresholds. There is one name fewer than there are thresholds.',
        exploreImputeStrategy: 'Keeps the blanks, removes the rows with a blank, or fills the blanks with the column mean, the column median, 0, or 0.01.',
        exploreDrop0: 'Where the action for zeros applies: the selected columns, or all columns of the file.',
        headerNModels: 'The estimator to fit, from scikit-learn or from an optional install. The settings of the model are below.',
        headerClassModels: 'The estimator to fit, from scikit-learn or from an optional install. The settings of the model are below.',
        headerClModels: 'The clustering method. Some methods take the number of groups as a setting, and other methods find the number.',
        headerAdvancedNModels: 'The estimator to fit, from scikit-learn or from an optional install. The settings of the model are below.',
        headerAdvancedClassModels: 'The estimator to fit, from scikit-learn or from an optional install. The settings of the model are below.',
        headerAdvancedClModels: 'The clustering method. Some methods take the number of groups as a setting, and other methods find the number.',
        advancedNModels: 'The estimator to fit, from scikit-learn or from an optional install. The settings of the model are below.',
        advancedClassModels: 'The estimator to fit, from scikit-learn or from an optional install. The settings of the model are below.',
        advancedClModels: 'The clustering method. Some methods take the number of groups as a setting, and other methods find the number.',
        advancedUnitName: 'Written beside the metrics in the result and the model card. It changes no number. "u*" is read as the micro sign.',
        automlUnitName: 'Written beside the metrics in the result and the model card. It changes no number. "u*" is read as the micro sign.',
        advancedSigfig: 'Decimal places shown for the metrics. The predictions file is always written at full precision.',
        automlSigfig: 'Decimal places shown for the metrics. The predictions file is always written at full precision.',
        featureSelectionK: 'Number of feature columns that the selection keeps. An empty field keeps 10. Select From Model does not use this number.',
        outlierAction: 'Remove takes the outlier rows out of the training data. Cap moves the outlying values to the limit and keeps the rows.',
        searchCVFolds: 'Number of parts that the training rows are cut into to score each combination of settings. More folds take longer.',
        searchNIter: 'Number of combinations of settings that a randomized or Bayesian search tries. A grid search tries every combination and does not use this number.',
        advancedCrossValidationFolds: 'Number of parts that the rows are cut into. The model is fitted once for each part and scored on the part that was left out.',
        Gamma: GAMMA_HELP,
        SVCGamma: GAMMA_HELP,
        shareSender: 'Appears next to the sender code when the recipient looks at the file. The signature confirms the code, not the name.',
        bundleFile: 'Choosing a file shows its summary first, and the model is loaded only after a click on Open This Model.',
        shareNote: 'Up to 600 characters, saved in the file and shown to the recipient before the model is opened.',
        predictFile: 'A table with the same feature columns as the training file. Predictions are written with a novelty score and a note for rows outside the training range.',
    };
    const PARAM_HELP = {
        n_estimators: 'Number of trees or boosting rounds. More trees or rounds take longer.',
        max_depth: 'Deepest a tree may grow. Smaller values fit less closely to the training rows.',
        n_neighbors: 'Number of nearest training rows used for a prediction. Small values follow the training rows closely.',
        weights: 'With uniform, every neighbor has one vote. With distance, nearer neighbors count more.',
        learning_rate: 'How much each boosting round changes the model. Smaller needs more rounds. For a neural network, the schedule of the step size: constant, invscaling, or adaptive.',
        learning_rate_init: 'The starting step size of the optimizer.',
        c: 'Penalty on errors. A larger C fits the training rows more closely, and a smaller C gives a simpler model.',
        alpha: 'Regularization strength for linear models and neural networks. Larger values regularize more. For the quantile and Huber losses of gradient boosting, alpha is the quantile, between 0 and 1.',
        l1_ratio: 'Mix of L1 and L2 penalty: 0 is ridge, 1 is lasso.',
        max_iter: 'Largest number of solver iterations.',
        max_iterations: 'Largest number of solver iterations.',
        tol: 'Stopping tolerance for the solver.',
        random_state: 'Seed for this estimator. The run seed is used when blank.',
        class_weight: 'Weight of each class. With balanced, rare classes have more weight.',
        criterion: 'The split quality measure the trees use.',
        splitter: 'How each split is chosen: the best split, or a random one among the best.',
        min_samples_leaf: 'Fewest rows a leaf may contain. Larger values smooth the tree.',
        min_samples_split: 'Fewest rows a node needs before it can split.',
        max_features: 'How many features each split considers. With fewer features, the trees differ more. A decimal is a share of the features. Where the default is 1.0, the value 1 also means all features.',
        max_leaf_nodes: 'Largest number of leaves per tree. There is no limit by default.',
        min_impurity_decrease: 'A split must reduce impurity by at least this much.',
        ccp_alpha: 'Cost-complexity pruning strength. Larger values prune more.',
        bootstrap: 'Whether each tree is fitted on a resample of the rows.',
        oob_score: 'Scores the ensemble on each training row with the trees whose resample left the row out.',
        kernel: 'The kernel function of the support vector machine.',
        gamma: 'Kernel coefficient for rbf, poly, and sigmoid kernels. A larger value for rbf limits the influence of a training row to nearer rows.',
        degree: 'Degree of the polynomial kernel or features.',
        solver: 'The optimization routine that fits the estimator.',
        penalty: 'The regularization type.',
        n_jobs: 'CPU cores to use. Blank means one.',
        p: 'Power of the Minkowski distance: 1 is Manhattan, 2 is Euclidean.',
        metric: 'The distance measure between rows.',
        hidden_layer_sizes: 'Neurons in each hidden layer, one box per layer. Blank boxes are unused layers.',
        activation: 'The function applied between the layers of the network.',
        batch_size: 'Rows per optimizer step. The auto option uses min(200, rows).',
        momentum: 'Momentum of the sgd solver.',
        nesterovs_momentum: 'Uses the Nesterov form of momentum with the sgd solver.',
        early_stopping: 'Holds out a fraction of the training rows and stops when its score stops improving.',
        validation_fraction: 'The fraction of training rows held out for early stopping.',
        beta_1: 'Decay rate of the first-moment estimate in adam.',
        beta_2: 'Decay rate of the second-moment estimate in adam.',
        epsilon: 'Numerical stability term of adam, the tube width of epsilon-insensitive loss, or the residual limit of Huber regression.',
        shuffle: 'Whether rows are shuffled each iteration.',
        warm_start: 'Reuses the fitted state of an estimator in a later fit. DiGiTerra builds a new estimator for each run, and the setting changes no result.',
        verbose: 'Prints solver progress to the server log. The result is unchanged.',
        power_t: 'Exponent of the inverse-scaling learning rate schedule.',
        n_clusters: 'Number of groups to form.',
        n_init: 'How many times the clustering is started from new centers. The best run is kept.',
        init: 'How the starting centers of a clustering model are chosen. For gradient boosting, the estimator of the first prediction.',
        eps: 'Neighborhood radius of DBSCAN. For a LARS model, the machine precision of the computation.',
        min_samples: 'Rows a neighborhood needs to form a core point.',
        loss: 'The loss the model minimizes.',
        n_components: 'Number of components kept.',
        fit_intercept: 'Whether an intercept is fitted.',
        positive: 'Constrains the coefficients to be non-negative.',
        subsample: 'Fraction of rows each round is fitted on. Values below 1 add randomness.',
        damping: 'Damping factor of affinity propagation, from 0.5 to below 1.',
        linkage: 'How the distance between clusters is measured when they merge.',
        threshold: 'Radius of a subcluster in Birch.',
        branching_factor: 'Maximum subclusters per node in Birch.',
        quantile: 'Quantile the estimator targets or uses for its bandwidth.',
        nu: 'Upper bound on the fraction of margin errors and lower bound on the fraction of support vectors.',
        cv: 'Number of cross-validation folds the estimator uses internally.',
        num_leaves: 'Most leaves one LightGBM tree may have. Smaller values fit less closely to the training rows.',
        min_child_samples: 'Fewest training rows in a LightGBM leaf. With fewer than about twice this number of training rows, LightGBM does not split and predicts one value.',
        subsample_freq: 'How often LightGBM samples a new part of the rows, in rounds. With 0, subsample is not used.',
        colsample_bytree: 'Fraction of the feature columns that each LightGBM tree may use.',
        reg_alpha: 'L1 penalty on the leaf values. Larger values make the leaf values smaller.',
        reg_lambda: 'L2 penalty on the leaf values. Larger values make the leaf values smaller.',
        min_split_gain: 'Smallest loss reduction at which LightGBM splits a leaf.',
        objective: 'The loss that LightGBM minimizes: regression (squared error), regression_l1 (absolute error) or huber.',
        iterations: 'Number of CatBoost trees. More trees take longer.',
        depth: 'Depth of every CatBoost tree, from 1 to 16. Smaller values fit less closely to the training rows.',
        l2_leaf_reg: 'L2 penalty on the leaf values. The default is 3. A typed value turns off the automatic learning rate, and the default learning_rate is then 0.03.',
        random_strength: 'Amount of randomness that CatBoost adds to the scores of candidate splits.',
        border_count: 'Number of thresholds that CatBoost tries for each feature column.',
        loss_function: 'The measure of the error that the model minimizes on the training rows.',
        // Names that several models share.
        tol_float: 'Stopping tolerance for the solver.',
        copy_x: 'Whether the estimator works on a copy of the data. DiGiTerra passes a table of its own to every fit, and the setting changes no result.',
        copy: 'Whether the estimator works on a copy of the data. DiGiTerra passes a table of its own to every fit, and the setting changes no result.',
        algorithm: 'How the estimator computes its result. For the neighbor models, HDBSCAN, and OPTICS, the choice is the search method. For k-means, the choice is the update rule. The choice changes the time more than the result.',
        precompute: 'Whether products of the feature columns are computed once before the fit. The setting changes the time and not the model.',
        selection: 'The order in which the coefficients are updated: cyclic goes through the columns in turn, and random picks a column by chance.',
        dual: 'Whether the solver works on the dual form of the problem. The dual form suits a table with more feature columns than rows, and only some solvers have the form.',
        intercept_scaling: 'Size of the constant column that the liblinear solver adds for the intercept. Larger values regularize the intercept less.',
        shrinking: 'Whether the solver leaves out rows that are unlikely to become support vectors. The setting changes mostly the time.',
        probability: 'Whether the classifier also gives a probability for each class. The fit then takes longer, and a probability can disagree with the predicted class.',
        break_ties: 'Whether a tie between classes goes to the class with the higher confidence. False gives the first of the tied classes. True needs the ovr shape and more than two classes.',
        decision_function_shape: 'The form of the class scores: ovr gives one score for each class, and ovo gives one score for each pair of classes.',
        average: 'Whether the model uses the mean of the coefficients over the training steps or only the last coefficients.',
        learning_rate_schedule: 'How the step size changes during training: constant, smaller at each step (inverse scaling or optimal), or smaller when training stops improving (adaptive).',
        scoring: 'The score that early stopping reads. "loss" uses the training loss. A scikit-learn scorer name also works.',
        bootstrap_features: 'Whether the feature columns of each estimator are sampled with replacement.',
        fit_path: 'Whether the coefficients of every step are stored. The final model is the same.',
        fit_prior: 'Whether the class shares of the training rows are used. False gives every class the same share.',
        norm: 'Whether the feature weights of each class are normalized a second time.',
        multi_class: 'How the model separates more than two classes: one model for each class (ovr), or one joint model (crammer_singer).',
        alpha_per_target: 'Whether each target column gets its own regularization strength.',
        gcv_mode: 'How the leave-one-out scores are computed. The choice changes the time and not the scores.',
        store_cv_results: 'Whether the cross-validation values of every alpha are stored with the model. The coefficients are the same.',
        store_covariance: 'Whether the covariance matrix of the classes is stored with the model. The predictions are the same.',
        // Names of the clustering models.
        number_of_clusters: 'Number of groups to form.',
        number_of_components: 'Number of groups to form. Each group is one Gaussian distribution.',
        compute_distances: 'Whether the distances between merged groups are stored with the model. The groups are the same.',
        compute_full_tree: 'Whether merging goes on to one single group. False stops at the number of groups and takes less time.',
        memory: 'A folder of the computer that runs DiGiTerra, in which the merge steps are stored for a later fit. By default, nothing is stored.',
        connectivity: 'Which rows may merge, as a matrix with one row and one column for each training row. By default, all rows may merge.',
        covariance_type: 'The shape of the groups. Full gives every group its own shape, and tied gives one shape to all groups. Diag follows the axes, and spherical gives round groups.',
        init_params: 'How the starting groups are chosen.',
        reg_covar: 'A small number added to the variances. With it, a group of nearly equal rows still has a width.',
        weights_init: 'Starting share of each group, such as "0.5, 0.5" for two groups. The shares add up to 1. The default is the method of Init Params.',
        means_init: 'Starting center of each group, such as "[[0, 1], [2, 3]]" for two groups and two feature columns. The default is the method of Init Params.',
        precisions_init: 'Starting inverse covariance of each group, as a list in brackets. The default is the method of Init Params.',
        verbose_interval: 'Number of iterations between two lines of solver progress in the server log. The result is unchanged.',
        affinity: 'How the similarity of two rows is measured.',
        bin_seeding: 'Whether the starting points come from a grid and not from all rows. True takes less time.',
        cluster_all: 'Whether a row far from every group joins the nearest group. False marks the row as noise.',
        compute_labels: 'Whether the group of every training row is computed after the fit.',
        bisecting_strategy: 'Which group is split next: the group with the largest spread, or the group with the most rows.',
        allow_single_cluster: 'Whether the result may be one single group.',
        cluster_selection_method: 'How the groups are taken from the tree: eom keeps the most stable groups, and leaf keeps the smallest groups.',
        cluster_method: 'How the groups are taken from the ordering of the rows: xi looks for steep changes, and dbscan cuts at one distance.',
        predecessor_correction: 'Whether the xi method corrects the groups with the row that came before in the ordering.',
        // Names that had only the accepted values.
        degree_specificity: 'Highest power of the features in the polynomial.',
        degree_of_poly_kernel_function: 'Degree of the poly kernel. Other kernels do not use the value.',
        coef0: 'Constant term of the poly and sigmoid kernels. Other kernels do not use the value.',
        cache_size: 'Memory for kernel values during the fit, in MB. The setting changes the time and not the model.',
        min_weight_fraction_leaf: 'Smallest share of the total row weight that a leaf may contain. Larger values smooth the tree.',
        eta0: 'The starting step size of the training.',
        number_iterations_no_change: 'Number of passes without an improvement after which training stops.',
        n_iter_no_change: 'Number of rounds or passes without an improvement after which training stops.',
        leaf_size: 'Number of rows in a leaf of the search tree. The setting changes the time and the memory, not the neighbors.',
        metric_params: 'Extra settings of the distance measure, as a dictionary. The default is none.',
        distance_threshold: 'Distance above which groups do not merge. A value takes the place of the number of clusters, which is then left blank.',
        max_samples: 'Number or share of the training rows that each estimator is fitted on. The value 1 means all rows.',
        l2_regularization: 'L2 penalty on the leaf values. Larger values fit less closely to the training rows.',
        max_bins: 'Number of groups that the values of each feature are put into before the fit. The largest value is 255.',
        max_trials: 'Largest number of random row samples that RANSAC tries.',
        residual_threshold: 'Largest error of a row that counts as an inlier. The default is the median absolute deviation of the target.',
        stop_n_inliers: 'The search stops when a sample has this number of inliers.',
        stop_score: 'The search stops when a sample has this score.',
        stop_probability: 'The search stops when the chance of at least one sample without outliers has this value.',
        max_subpopulation: 'Largest number of row subsets that Theil-Sen fits. A table with more possible subsets uses a random part of them.',
        n_subsamples: 'Number of rows in each subset that Theil-Sen fits. The default is the smallest number, which is the least affected by outliers.',
        radius: 'Training rows within this distance are the neighbors of a prediction. With a scaler, the distance is in scaled units.',
        n_nonzero_coefs: 'Largest number of features with a coefficient that is not zero.',
        max_n_alphas: 'Largest number of points on the path at which the cross-validated error is computed.',
        n_alphas: 'Number of regularization strengths that the cross-validation tries.',
        alphas: 'The regularization strengths that the cross-validation tries.',
        shrinkage: 'Pulls the covariance matrix toward a simple one, from 0 (none) to 1 (full). The svd solver does not take a value.',
        priors: 'Share of each class before the features are read. The default is the shares of the training rows.',
        class_prior: 'Share of each class before the features are read. The default is the shares of the training rows.',
        reg_param: 'Pulls the covariance of each class toward a round shape. Larger values regularize more.',
        binarize: 'Feature values above this number are read as 1, and the others as 0. With no number, the features must already be 0 and 1.',
        min_categories: 'Smallest number of categories that each feature is given. By default, the number comes from the training rows.',
        min_category_count: 'Smallest number of categories that each feature is given.',
        convergence_iter: 'Number of iterations with the same number of groups after which the fit stops.',
        preference: 'How likely a row is to become the center of a group. Larger values give more groups. The default is the median similarity.',
        min_cluster_size: 'Fewest rows that form a group. Smaller groups are marked as noise.',
        cluster_selection_epsilon: 'Groups that are nearer to each other than this distance are merged.',
        max_cluster_size: 'Largest number of rows in one group. There is no limit by default.',
        bandwidth: 'Radius in which rows are averaged. Larger values give fewer groups. By default, the radius is estimated from the data.',
        seeds: 'Starting points of the search, as a list in brackets. The default is the rows of the table.',
        min_bin_freq: 'Fewest rows in a grid cell that is used as a starting point. The value has an effect only with Bin Seeding.',
        max_no_improvement: 'Number of batches without an improvement after which the fit stops.',
        reassignment_ratio: 'How often centers with few rows are moved. Larger values take longer and can give better groups.',
        max_eps: 'Largest distance between two rows of one neighborhood. Smaller values take less time.',
        alpha_1: 'First parameter of the gamma prior on the noise. Larger values assume that the noise is known better.',
        alpha_2: 'Second parameter of the gamma prior on the noise. Larger values assume more noise.',
        lambda_1: 'First parameter of the gamma prior on the size of the coefficients. Larger values keep the coefficients nearer to 0.',
        lambda_2: 'Second parameter of the gamma prior on the size of the coefficients. Larger values allow larger coefficients.',
        compute_score: 'Whether the fit stores its log marginal likelihood at each iteration. The model is the same.',
        threshold_lambda: 'Limit above which a feature is taken out of the model. Smaller values take out more features.',
        alpha_init: 'Starting value of the noise precision. The default is 1 divided by the variance of the target.',
        lambda_init: 'Starting value of the precision of the coefficients. The default is 1.',
        monotonic_cst: 'For each feature, 1 for a prediction that only rises, -1 for one that only falls, and 0 for no limit. There is no limit by default.',
        jitter: 'Largest random amount that is added to the target before the fit, which can make the result more stable. The default is none.',
        var_smoothing: 'Share of the largest feature variance that is added to every variance to keep each variance above 0.',
        eigen_solver: 'The method that computes the eigenvectors. By default, scikit-learn chooses the method. The choice changes mostly the run time.',
        eigen_tol: 'Stopping tolerance of the method that computes the eigenvectors.',
        assign_labels: 'How the rows are put into groups at the end: kmeans, discretize, or cluster_qr.',
        kernel_params: 'Extra settings of the similarity measure, as a dictionary. The default is none.',
        xi: 'Smallest steepness in the ordering that marks the edge of a group. The value has an effect only with the xi method.',
    };
    let tipCounter = 0;
    // Chrome marks a text field :focus-visible after a mouse click too, so the
    // focus tip opens only when the focus came from the keyboard. Otherwise the
    // tip covers the buttons under the field while a person types.
    let focusFromKeyboard = false;
    document.addEventListener('keydown', (ev) => { if (ev.key === 'Tab') focusFromKeyboard = true; }, true);
    document.addEventListener('pointerdown', () => { focusFromKeyboard = false; }, true);
    function attachHelp(target, text, control) {
        if (!target || !text || target.classList.contains('tipword')) return null;
        const id = 'tip' + (++tipCounter);
        const tip = document.createElement('span');
        tip.className = 'tip';
        tip.id = id;
        tip.setAttribute('role', 'tooltip');
        tip.textContent = text;
        const wrap = document.createElement('span');
        wrap.className = 'helpwrap';
        wrap.appendChild(tip);
        target.classList.add('tipword');
        target.insertAdjacentElement('afterend', wrap);
        // A tooltip that would cross the right edge of the window is moved back inside.
        // Below the lower edge, the tooltip opens above its label instead.
        const fit = () => {
            tip.style.transform = '';
            const box = tip.getBoundingClientRect();
            const at = target.getBoundingClientRect();
            const dx = Math.min(0, window.innerWidth - 8 - box.right) + Math.max(0, 8 - box.left);
            let dy = 0;
            // Moved sideways onto its label, or below the lower edge: the tooltip goes under
            // the label when there is room, otherwise above. The label stays clickable.
            const covers = dx !== 0 && box.left + dx < at.right && box.right + dx > at.left && box.top < at.bottom && box.bottom > at.top;
            if (covers) dy = at.bottom + 6 - box.top;
            if (box.bottom + dy > window.innerHeight - 8) dy = at.top - 6 - box.bottom;
            if (dx || dy) tip.style.transform = 'translate(' + dx + 'px, ' + dy + 'px)';
        };
        const open = () => {
            wrap.classList.remove('dismissed');
            wrap.classList.add('open');
            fit();
        };
        const close = () => wrap.classList.remove('open');
        // An open explanation can lie over a button or a field. A click on the explanation
        // closes it and goes to the control under it.
        tip.addEventListener('click', (ev) => {
            close();
            const under = document.elementFromPoint(ev.clientX, ev.clientY);
            if (!under || wrap.contains(under)) return;
            ev.stopPropagation();
            if (typeof under.focus === 'function') under.focus();
            under.click();
        });
        target.addEventListener('mouseenter', open);
        target.addEventListener('mouseleave', (ev) => { if (!wrap.contains(ev.relatedTarget)) close(); });
        wrap.addEventListener('mouseleave', (ev) => { if (ev.relatedTarget !== target && !target.contains(ev.relatedTarget)) close(); });
        if (control) {
            control.addEventListener('focusin', () => { if (focusFromKeyboard) open(); });
            control.addEventListener('focusout', (ev) => { if (!control.contains(ev.relatedTarget)) close(); });
            control.setAttribute('aria-describedby', id);
        }
        return id;
    }
    document.addEventListener('keydown', (ev) => {
        if (ev.key !== 'Escape') return;
        document.querySelectorAll('.helpwrap.open').forEach((w) => { w.classList.remove('open'); w.classList.add('dismissed'); });
    });
    function paramName(labelText) {
        let t = String(labelText).trim().replace(/:\s*$/, '');
        t = t.split(' - ')[0].split(' (')[0].trim();
        return t.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
    }
    function init() {
        Object.keys(HELP).forEach((id) => {
            const ctl = document.getElementById(id);
            if (!ctl) return;
            // Buttons get no hover tip: an open tip would sit over the button.
            // A control without a label of its own is named by a heading (aria-labelledby).
            const named = ctl.getAttribute('aria-labelledby');
            const label = document.querySelector('label[for="' + id + '"]') || (named ? document.getElementById(named) : null);
            if (label) attachHelp(label, HELP[id], ctl);
        });
        // A label or heading that carries its explanation in the markup as
        // data-help shows it on hover in place of a note under the control.
        document.querySelectorAll('[data-help]').forEach((el) => {
            const ctl = el.htmlFor ? document.getElementById(el.htmlFor) : null;
            attachHelp(el, el.dataset.help, ctl);
        });
        // Hyperparameter labels read as one line: the name alone. The descriptor
        // the markup carried ("# of trees (integer >=1)") moves into the hover
        // explanation, after the sentence for the parameter when there is one.
        document.querySelectorAll('[id$="Fields"] > label, [id^="nonreq"][id$="Params"] > label, [id^="advancedNonreq"][id$="Params"] > label, [id^="advanced"][id$="Fields"] label').forEach((label) => {
            if (label.querySelector('input, select')) return;
            const full = label.textContent.trim().replace(/:\s*$/, '');
            const name = paramName(full);
            const m = full.match(/^(.*?)(?:\s+-\s+|\s+\()(.*)$/);
            const short = label.dataset.name || (m ? m[1].trim() : full);
            // The accepted values are in the parentheses. Words before them repeat the name of the parameter.
            let descriptor = m ? full.slice(m[1].length).trim() : '';
            descriptor = descriptor.includes('(') ? descriptor.slice(descriptor.indexOf('(') + 1).replace(/\)$/, '').trim()
                : descriptor.startsWith('- enter ') ? descriptor.slice(8) : '';
            if (short && short !== label.textContent) label.textContent = short;
            const sentence = PARAM_HELP[name] || PARAM_HELP[name.replace(/^class_/, '')] || '';
            const text = [sentence, label.dataset.about, descriptor ? 'Accepts: ' + descriptor + '.' : ''].filter(Boolean).join(' ');
            if (!text) return;
            const ctl = label.htmlFor ? document.getElementById(label.htmlFor) : null;
            attachHelp(label, text, ctl);
        });
    }
    // A parameter field that the page draws after the load takes its explanation here.
    const DRAWN_HELP = { loss_function: 'The loss that CatBoost minimizes: RMSE (squared error) or MAE (absolute error).' };
    window.attachParameterHelp = (label, name, control, fallback) => attachHelp(label, DRAWN_HELP[name] || PARAM_HELP[name.toLowerCase()] || fallback || '', control);
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
