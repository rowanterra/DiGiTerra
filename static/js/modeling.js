/**
 * Modeling tab: run model, process results, hyperparameters. Depends on core.js, formatDateTimeForFilename, downloadFile, etc.
 */
// Shared across the split files (they run in one script scope).
let model1 = null;
let stratifyBool = false;
let quantileBinDict = {};
processForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    // A second request would be refused, and the page would lose the progress of the run.
    if (aRunIsGoingOn()) return;

    if (typeof window.commitDataCleaningFormToHiddenSelects === 'function') {
        window.commitDataCleaningFormToHiddenSelects();
    }

    // The mode and the target type of this run. The controls can change before the result
    // arrives, so every message of the run is shown by these values, not by the controls.
    const simpleModeRadio = document.getElementById('simpleMode');
    const advancedModeRadio = document.getElementById('advancedMode');
    const automlModeRadio = document.getElementById('automlMode');
    const currentMode = simpleModeRadio?.checked ? 'simple' : (advancedModeRadio?.checked ? 'advanced' : (automlModeRadio?.checked ? 'automl' : 'simple'));
    
    // Disable appropriate button and show stop button
    let runButton, stopButton;
    if (currentMode === 'automl') {
        runButton = document.getElementById('automlSubmitButton');
        stopButton = document.getElementById('stopAutomlButton');
    } else if (currentMode === 'advanced') {
        runButton = getAdvancedRunSubmitButton();
        stopButton = document.getElementById('stopAdvancedButton');
    } else {
        runButton = getCachedElement('processButton');
        stopButton = document.getElementById('stopSimpleButton');
    }
    
    if (runButton) runButton.disabled = true;
    if (stopButton) stopButton.style.display = 'inline-block';
    // A check on the page refused the run before it started.
    const runRefused = () => {
        if (runButton) {
            runButton.disabled = false;
            if (currentMode === 'automl') runButton.textContent = 'Run AutoML';
        }
        if (stopButton) stopButton.style.display = 'none';
        const automlLoading = document.getElementById('automlLoading');
        if (currentMode === 'automl' && automlLoading) {
            automlLoading.classList.add('hidden');
            automlLoading.innerHTML = '';
        }
    };

    const indicators = indicatorsSelect.value
    const predictors = predictorsSelect.value
    const outputType = getCachedElement('outputType1')
    const _models = getCachedElement('models');
    const scaler = getCachedElement('scaler');
    const seedValue = getCachedElement('seedValue')?.value || '';
    const testSize = getCachedElement('testSize')?.value || '';
    // Get units and sigfig based on current mode
    let units = '';
    let sigfig = '';
    if (currentMode === 'automl') {
        units = getCachedElement('automlUnitName')?.value || '';
        sigfig = getCachedElement('automlSigfig')?.value || '';
    } else if (currentMode === 'advanced') {
        units = getCachedElement('advancedUnitName')?.value || '';
        sigfig = getCachedElement('advancedSigfig')?.value || '';
    } else {
        units = getCachedElement('unitName')?.value || '';
        sigfig = getCachedElement('sigfig')?.value || '';
    }
    const stratifyColumn = getCachedElement('specificVariableSelect')?.value || '';
    const dropMissing = getCachedElement('dropMissing')?.value || '';
    const dropZero = getCachedElement('drop0')?.value || '';
    const imputeStrategy = getCachedElement('imputeStrategy')?.value || '';
    const zeroHandle = getCachedElement('zeroHandle')?.value || 'none';
    const quantileBins = getCachedElement('quantileBins')?.value || '';
    const useTransformer = getCachedElement('useTransformer')?.value || '';
    
    const isAdvancedPage = currentMode === 'advanced' || currentMode === 'automl';
    // The cross-validation fields are on the Advanced form. An AutoML run cross-validates
    // each candidate inside its hyperparameter search.
    const crossValidationType = currentMode === 'advanced' && outputType.value !== 'Cluster'
        ? (getCachedElement('advancedCrossValidationType')?.value || '')
        : 'None';
    const crossValidationFolds = currentMode === 'advanced'
        ? (getCachedElement('advancedCrossValidationFolds')?.value || '')
        : 5; // Not used, since the type is 'None'
    
    //creating stratifying dictionary to send to the backend with the number of quantiles/bins
    if (quantileBins=='None'){
        quantileBinDict = {
            quantile: 0,
            bin: 0
        }
    }
    else if (quantileBins=='quantiles'){
        const quantiles = document.getElementById('quantiles').value;
        quantileBinDict = {
            quantile: parseInt(quantiles),
            bin: 0
        }
    }
    else if (quantileBins=='Bins'){
        const bins = document.getElementById('bins').value;
        const binsLabel = document.getElementById('binsLabel').value
        quantileBinDict = {
            quantile: 0,
            bin: bins,
            binsLabel: binsLabel
        }
    }

    //ensure predictors and indicators - validate BEFORE clearing results
    let selectedOutputType = outputType.value
    if (!indicators.length || (!predictors.length && selectedOutputType !== 'Cluster')) {
        showError(NumericResultDiv, 'At least one feature column and one target column are required.');
        runRefused();
        return;
    }

    // Simple / Advanced: require an explicit model (placeholder "-- Select an option --" sends empty value)
    if (currentMode === 'simple' || currentMode === 'advanced') {
        let modelPick = '';
        if (selectedOutputType === 'Numeric') {
            modelPick = (currentMode === 'simple' ? document.getElementById('simpleNModels') : document.getElementById('advancedNModels'))?.value || '';
        } else if (selectedOutputType === 'Classifier') {
            modelPick = (currentMode === 'simple' ? document.getElementById('simpleClassModels') : document.getElementById('advancedClassModels'))?.value || '';
        } else if (selectedOutputType === 'Cluster') {
            modelPick = (currentMode === 'simple' ? document.getElementById('simpleClModels') : document.getElementById('advancedClModels'))?.value || '';
        }
        if (!String(modelPick).trim()) {
            const errDiv = getCachedElement('errorDiv');
            if (errDiv) showError(errDiv, 'A model must be selected from the dropdown before the run.');
            else showError(NumericResultDiv, 'A model must be selected from the dropdown before the run.');
            runRefused();
            return;
        }
    }

    // The earlier results stay on the page until this run has a result. A run that is
    // stopped or fails leaves the earlier model on the server, so its results stay usable.
    // processModelResult clears the results of every mode when the new result arrives.
    // Show placeholder when clearing results - use mode-specific placeholder
    let resultsPlaceholder = null;
    if (currentMode === 'simple') {
        resultsPlaceholder = document.getElementById('resultsPlaceholder');
    } else if (currentMode === 'advanced') {
        resultsPlaceholder = document.getElementById('advancedResultsPlaceholder');
    } else if (currentMode === 'automl') {
        resultsPlaceholder = document.getElementById('automlResultsPlaceholder');
    }
    if (resultsPlaceholder && !modeHasResults(currentMode)) resultsPlaceholder.style.display = 'block';
    
    //loading graphic - will be replaced by detailed progress bars
    // Always show and reset loading when starting a new model run
    // Check current mode and use appropriate loading div (reuse currentMode from above)
    let loadingDiv = null;
    if (currentMode === 'advanced') {
        loadingDiv = getAdvancedLoadingDiv();
    } else if (currentMode === 'automl') {
        loadingDiv = document.getElementById('automlLoading');
    } else {
        loadingDiv = loading;
    }
    const pressedToRun = document.activeElement;
    if (loadingDiv) {
        loadingDiv.classList.remove('hidden');
        const modeText = currentMode === 'automl' ? 'AutoML' : (currentMode === 'advanced' ? 'Advanced Modeling' : 'Modeling');
        loadingDiv.innerHTML = `
            <p style="font-size: 1.1em; font-weight: 600; margin-bottom: 12px; color: #357a53;">Initializing ${modeText}...</p>
            <p style="color: #666; margin-bottom: 16px;">Setting up model configuration and preparing data...</p>
            <div class="spinner" style="margin: 0 auto;"></div>
        `;
    }
    
    // Note: currentMode is already defined above, no need to redeclare


    //setting variables to send to the back end
    const predictorCols = getColumnIndices(predictors.toUpperCase().replace(/\s/g, ""));
    const indicatorCols = featureIndices(indicators);

    if (stratifyColumn !== ''){
        stratifyColumnNumber = columnToIndex(stratifyColumn.toUpperCase())
        stratifyBool = true
    }
    else {
        stratifyColumnNumber = ''
        stratifyBool = false
    }

    // Classification stratifies on the class labels, which is what train_test_split's
    // own stratify argument takes, so naming the target there is correct. The guard is
    // for regression, where the target is cut into bins that would carry it into the
    // split. The route and the training path make the same exception.
    if (
        stratifyBool &&
        selectedOutputType !== 'Cluster' &&
        selectedOutputType !== 'Classifier' &&
        predictorCols.indexOf(stratifyColumnNumber) !== -1
    ) {
        showError(NumericResultDiv, 'Stratifying by the target column leaks target information into the train/test split. Select a different stratify column.', false);
        runRefused();
        if (loadingDiv) loadingDiv.classList.add('hidden');
        return;
    }

    let transformerCols = []
    if (useTransformer === 'Yes'){
        const transformerColumnElement = document.getElementById('transformerColumn');
        if (transformerColumnElement && transformerColumnElement.value) {
            const transformerColumn = transformerColumnElement.value;
            transformerCols = getColumnIndices(transformerColumn.toUpperCase().replace(/\s/g, ""));
        }
    }


    
    //get output type to send to backend
    // Check which mode is selected - use appropriate model selectors
    let selectedModel1 = 'TerraFORMER'
    let nonreq=false
    if (currentMode === 'advanced') {
        // Use advanced model selectors - use section dropdowns directly
        if (selectedOutputType === 'Numeric'){
            model1 = document.getElementById('advancedNModels');
            selectedModel1 = model1 ? model1.value : ''
        }
        else if (selectedOutputType === 'Classifier'){
            model1 = document.getElementById('advancedClassModels');
            selectedModel1 = model1 ? model1.value : ''
        }
        else if (selectedOutputType === 'Cluster'){
            model1 = document.getElementById('advancedClModels');
            selectedModel1 = model1 ? model1.value : ''
        }
    } else if (currentMode === 'automl') {
        // Use AutoML model selectors (optional - can be empty to let AutoML choose)
        // A blank model is a request for AutoML to compare its candidates by
        // cross-validation and train the one that scores best; the server does
        // that when models is blank and taskType names the task.
        if (selectedOutputType === 'Numeric'){
            model1 = document.getElementById('automlNModels');
            selectedModel1 = model1 ? model1.value : ''
        }
        else if (selectedOutputType === 'Classifier'){
            model1 = document.getElementById('automlClassModels');
            selectedModel1 = model1 ? model1.value : ''
        }
        else if (selectedOutputType === 'Cluster'){
            model1 = document.getElementById('automlClModels');
            selectedModel1 = model1 ? model1.value : ''
            // If no model selected in AutoML, use a sensible default (KMeans is a good starting point)
            if (!selectedModel1 || selectedModel1 === '') {
                selectedModel1 = 'kmeans';
            }
        }
    } else {
        // Use regular (Simple) model selectors - use mode-specific dropdowns
        if (selectedOutputType === 'Numeric'){
            model1 = document.getElementById('simpleNModels');
            selectedModel1 = model1 ? model1.value : ''
        }
        else if (selectedOutputType === 'Classifier'){
            model1 = document.getElementById('simpleClassModels');
            selectedModel1 = model1 ? model1.value : ''
        }
        else if (selectedOutputType === 'Cluster'){
            model1 = document.getElementById('simpleClModels');
            selectedModel1 = model1 ? model1.value : ''
        }
    }
    
    //getting the hyperparameters based on the model 
    //each if statement checks if nonrequired hyperparameters are selected
        //if they are then adds them to the hyperparameters dictionary to send to the backend
        //if no nonreqs are changed then only send the required values to the backend
        //the backend will check if the nonreq bool is true or false
    let selectedModel = selectedModel1
    let hyperparameters = {}
    if (selectedModel === "TerraFORMER") {

    } 
    else if (selectedModel === "Linear") {
        // The two settings are on the Advanced page. Simple mode sends none, and the
        // trainer then uses the scikit-learn defaults.
        const fitIntercept = isAdvancedPage ? document.getElementById('advancedLinearFitIntercept') : null;
        const positive = isAdvancedPage ? document.getElementById('advancedLinearPositive') : null;
        if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
        if (positive) hyperparameters['positive'] = positive.value === 'true';
    } 
    else if (selectedModel === "Ridge") {
        // Get essential hyperparameters - check advanced page first, then regular
        const alpha = isAdvancedPage 
            ? document.getElementById('advancedRidgeAlpha')
            : document.getElementById('RidgeAlpha');
        if (alpha) {
            hyperparameters['alpha'] = parseFloat(alpha.value);
        }

        // Check for advanced slider if on advanced page, otherwise use regular slider
        let nonreqRidgeSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqRidgeSlider')
            : document.getElementById('nonreqRidgeSlider');
        if (nonreqRidgeSlider && nonreqRidgeSlider.checked){
            nonreq=true
            let RidgeFitIntersept = getModeScopedElement('RidgeFitIntersept').value
            let RidgeCopyX = getModeScopedElement('RidgeCopyX').value
            let RidgePositive = getModeScopedElement('RidgePositive').value
            let RidgeMaxIter = getModeScopedElement('RidgeMaxIter').value
            let RidgeTol = getModeScopedElement('RidgeTol').value
            const solver = getModeScopedElement('RidgeSolver');
            hyperparameters['solver'] = solver.value
            //let RidgeRandomState = document.getElementById('RidgeRandomState').value
            hyperparameters['RidgeFitIntersept'] = RidgeFitIntersept
            hyperparameters['RidgeCopyX'] = RidgeCopyX
            hyperparameters['RidgePositive'] = RidgePositive
            hyperparameters['RidgeMaxIter'] = parseInt(RidgeMaxIter)
            hyperparameters['RidgeTol'] = parseFloat(RidgeTol)
            //hyperparameters['RidgeRandomState'] = parseInt(RidgeRandomState)
        }
        
    } 
    else if (selectedModel === "Lasso") {
        // Get essential hyperparameters - check both pages
        // Advanced mode has its own field. The Simple field was read in both modes, so a
        // value typed in Advanced mode was not sent.
        const alpha = getModeScopedElement('LassoAlpha');
        if (alpha) {
            hyperparameters['alpha'] = parseFloat(alpha.value);
        }

        // Check for advanced slider if on advanced page, otherwise use regular slider
        let nonreqLassoSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqLassoSlider')
            : document.getElementById('nonreqLassoSlider');
        if (nonreqLassoSlider && nonreqLassoSlider.checked){
            nonreq=true
            let LassoFitIntersept = getModeScopedElement('LassoFitIntersept').value
            let LassoPrecompute = getModeScopedElement('LassoPrecompute').value
            let LassoCopyX = getModeScopedElement('LassoCopyX').value
            let LassoWarmStart = getModeScopedElement('LassoWarmStart').value
            let LassoPositive = getModeScopedElement('LassoPositive').value
            let LassoTol = getModeScopedElement('LassoTol').value
            //let LassoRandomState = document.getElementById('LassoRandomState').value
            let LassoSelection = getModeScopedElement('LassoSelection').value
            const max_iter = getModeScopedElement('LassoMax_iter');
            hyperparameters['LassoFitIntersept'] = LassoFitIntersept
            hyperparameters['LassoPrecompute'] = LassoPrecompute
            hyperparameters['LassoCopyX'] = LassoCopyX
            hyperparameters['LassoWarmStart'] = LassoWarmStart
            hyperparameters['LassoPositive'] = LassoPositive
            hyperparameters['LassoTol'] = parseFloat(LassoTol)
            //hyperparameters['LassoRandomState'] = parseInt(LassoRandomState)
            hyperparameters['LassoSelection'] = LassoSelection
            hyperparameters['max_iter'] = parseFloat(max_iter.value)
            
        }

    } 
    else if (selectedModel === "Logistic") {
        // Check for advanced slider if on advanced page, otherwise use regular slider
        let nonreqLogisticSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqLogisticSlider')
            : document.getElementById('nonreqLogisticSlider');
        if (nonreqLogisticSlider && nonreqLogisticSlider.checked){
            nonreq=true
            let LogisticDual = getModeScopedElement('LogisticDual').value
            let LogisticFitIntercept = getModeScopedElement('LogisticFitIntercept').value
            let LogisticSolver = getModeScopedElement('LogisticSolver').value
            let LogisticWarmStart = getModeScopedElement('LogisticWarmStart').value
            let LogisticTol = getModeScopedElement('LogisticTol').value
            let Logisticintercept_scaling = getModeScopedElement('Logisticintercept_scaling').value
            let LogisticClassWeight = getModeScopedElement('LogisticClassWeight').value
            //let LogisticRandomState = document.getElementById('LogisticRandomState').value
            let LogisticMaxIterations = getModeScopedElement('LogisticMaxIterations').value
            let LogisticVerbose = getModeScopedElement('LogisticVerbose').value
            let LogisticNJobs = getModeScopedElement('LogisticNJobs').value
            let Logisticl1Ratio = getModeScopedElement('Logisticl1Ratio').value

            const CLogistic = getModeScopedElement('CLogistic');
            const penatly = getModeScopedElement('penalty');
            hyperparameters['C'] = parseFloat(CLogistic.value);
            hyperparameters['penalty'] = penatly.value;
            
            hyperparameters['LogisticDual'] = LogisticDual
            hyperparameters['LogisticFitIntercept'] = LogisticFitIntercept
            hyperparameters['LogisticSolver'] = LogisticSolver
            hyperparameters['LogisticWarmStart'] = LogisticWarmStart
            hyperparameters['LogisticTol'] = parseFloat(LogisticTol)
            hyperparameters['Logisticintercept_scaling'] = parseFloat(Logisticintercept_scaling)
            hyperparameters['LogisticClassWeight'] = LogisticClassWeight
            //hyperparameters['LogisticRandomState'] = parseInt(LogisticRandomState)
            hyperparameters['LogisticMaxIterations'] = parseInt(LogisticMaxIterations)
            hyperparameters['LogisticVerbose'] = parseInt(LogisticVerbose)
            hyperparameters['LogisticNJobs'] = parseInt(LogisticNJobs)
            hyperparameters['Logisticl1Ratio'] = parseFloat(Logisticl1Ratio)
            
            
        }
    } 
    else if (selectedModel === "Polynomial") {
        const degree_specificity = getModeScopedElement('degree_specificity');
        hyperparameters['degree_specificity'] = parseFloat(degree_specificity.value)

    } 
    else if (selectedModel === "ElasticNet") {
        // Advanced mode has its own fields. The Simple fields were read in both modes, and
        // Advanced mode showed no field, so the run used values that the page did not show.
        const alpha = getModeScopedElement('ENAlpha');
        const l1_ratio = getModeScopedElement('l1_ratio');
        hyperparameters['alpha'] = parseFloat(alpha.value)
        hyperparameters['l1_ratio'] = parseFloat(l1_ratio.value)

    } 
    else if (selectedModel === "SVM") {
        // Get essential hyperparameters - check advanced page first, then regular
        const C = isAdvancedPage 
            ? document.getElementById('advancedC')
            : document.getElementById('C');
        const kernel = isAdvancedPage 
            ? document.getElementById('advancedKernel')
            : document.getElementById('kernel');
        if (C) hyperparameters['C'] = parseFloat(C.value);
        if (kernel) {
            hyperparameters['kernel'] = kernel.value;
            if (kernel.value === 'poly'){
                const degree = isAdvancedPage 
                    ? document.getElementById('advancedPolyDegree')
                    : document.getElementById('polyDegree');
                if (degree) hyperparameters['degree'] = parseFloat(degree.value);
                const gamma = isAdvancedPage 
                    ? document.getElementById('advancedGamma')
                    : document.getElementById('Gamma');
                if (gamma) {
                    if (gamma.value === 'scale' || gamma.value === 'auto'){
                        hyperparameters['gamma'] = gamma.value;
                    }
                    else {
                        hyperparameters['gamma'] = parseFloat(gamma.value);
                    }
                }
            }
            else if (kernel.value === 'rbf' || kernel.value === 'sigmoid'){
                const gamma = isAdvancedPage 
                    ? document.getElementById('advancedGamma')
                    : document.getElementById('Gamma');
                if (gamma) {
                    if (gamma.value === 'scale' || gamma.value === 'auto'){
                        hyperparameters['gamma'] = gamma.value;
                    }
                    else {
                        hyperparameters['gamma'] = parseFloat(gamma.value);
                    }
                }
            }
        }

        // Check for advanced slider if on advanced page, otherwise use regular slider
        let nonreqSVMSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqSVMSlider')
            : document.getElementById('nonreqSVMSlider');
        if (nonreqSVMSlider && nonreqSVMSlider.checked){
            nonreq=true
            let SVMshrinking = getModeScopedElement('SVMshrinking').value
            let SVMverbose = getModeScopedElement('SVMverbose').value
            let SVMcoef0 = getModeScopedElement('SVMcoef0').value
            let SVMtol = getModeScopedElement('SVMtol').value
            let SVMCacheSize = getModeScopedElement('SVMCacheSize').value
            let SVMmaxIter = getModeScopedElement('SVMmaxIter').value
            //let SVMrandomState = document.getElementById('SVMrandomState').value
            
            hyperparameters['SVMshrinking'] = SVMshrinking
            hyperparameters['SVMverbose'] = SVMverbose
            hyperparameters['SVMcoef0'] = parseFloat(SVMcoef0)
            hyperparameters['SVMtol'] = parseFloat(SVMtol)
            hyperparameters['SVMCacheSize'] = parseFloat(SVMCacheSize)
            hyperparameters['SVMmaxIter'] = parseInt(SVMmaxIter)
            //hyperparameters['SVMrandomState'] = SVMrandomState
            
        }
        
    } 
    else if (selectedModel === "RF") {
        // Get essential hyperparameters - check advanced page first, then regular
        const n_estimators = isAdvancedPage 
            ? document.getElementById('advancedRFn_estmators')
            : document.getElementById('RFn_estmators');
        if (n_estimators) {
            hyperparameters['n_estimators'] = parseFloat(n_estimators.value);
        }
        

        // Check for advanced slider if on advanced page, otherwise use regular slider
        let nonreqRFSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqRFSlider')
            : document.getElementById('nonreqRFSlider');
        if (nonreqRFSlider && nonreqRFSlider.checked){
            nonreq=true
            let RFBoostrap = getModeScopedElement('RFBoostrap').value
            let RFoobScore = getModeScopedElement('RFoobScore').value
            let RFWarmStart = getModeScopedElement('RFWarmStart').value
            let RFmin_weight_fraction_leaf = getModeScopedElement('RFmin_weight_fraction_leaf').value
            let RFMaxLeafNodes = getModeScopedElement('RFMaxLeafNodes').value
            let RFMinImpurityDecrease = getModeScopedElement('RFMinImpurityDecrease').value
            let RFNJobs = getModeScopedElement('RFNJobs').value
            //let RFRandomState = document.getElementById('RFRandomState').value
            let RFVerbose  = getModeScopedElement('RFVerbose').value

            const min_samples_split = getModeScopedElement('min_samples_split');
            const min_samples_leaf = getModeScopedElement('min_samples_leaf');
            const max_depth = getModeScopedElement('RFMax_depth');
            if (max_depth !== null) {
                hyperparameters['max_depth'] = parseFloat(max_depth.value)
            }
            hyperparameters['min_samples_split'] = parseFloat(min_samples_split.value)
            hyperparameters['min_samples_leaf'] = parseFloat(min_samples_leaf.value)
            
            hyperparameters['RFBoostrap'] = RFBoostrap
            hyperparameters['RFoobScore'] = RFoobScore
            hyperparameters['RFWarmStart'] = RFWarmStart
            hyperparameters['RFmin_weight_fraction_leaf'] = parseFloat(RFmin_weight_fraction_leaf)
            hyperparameters['RFMaxLeafNodes'] = parseInt(RFMaxLeafNodes)
            hyperparameters['RFMinImpurityDecrease'] = parseFloat(RFMinImpurityDecrease)
            hyperparameters['RFNJobs'] = parseInt(RFNJobs)
            //hyperparameters['RFRandomState'] = parseInt(RFRandomState)
            hyperparameters['RFVerbose'] = parseInt(RFVerbose)
            
        }
        
    } 
    else if (selectedModel === "Perceptron") {
        const max_iter = getModeScopedElement('PercMax_iter');
        const eta0 = getModeScopedElement('eta0');
        hyperparameters['max_iter'] = parseFloat(max_iter.value)
        hyperparameters['eta0'] = parseFloat(eta0.value)

        let nonreqPerceptronSlider = getModeScopedElement('nonreqPerceptronSlider')
        if (nonreqPerceptronSlider.checked){
            nonreq=true
            let PerceptronFitIntercept = getModeScopedElement('PerceptronFitIntercept')?.value
            let PerceptronShuffle = getModeScopedElement('PerceptronShuffle')?.value
            let PerceptronEarlyStopping = getModeScopedElement('PerceptronEarlyStopping')?.value
            let PerceptronWarmStart = getModeScopedElement('PerceptronWarmStart')?.value
            let PerceptronPenalty = getModeScopedElement('PerceptronPenalty')?.value
            let PerceptronAlpha = getModeScopedElement('PerceptronAlpha')?.value
            let PerceptronTol = getModeScopedElement('PerceptronTol')?.value
            let PerceptronVerbose = getModeScopedElement('PerceptronVerbose')?.value
            let PerceptronNJobs = getModeScopedElement('PerceptronNJobs')?.value
            //let PerceptronRandomState = getModeScopedElement('PerceptronRandomState')?.value
            let PerceptronValidationFraction = getModeScopedElement('PerceptronValidationFraction')?.value
            let PerceptronNIterNoChange = getModeScopedElement('PerceptronNIterNoChange')?.value
            let PerceptronClassWeight = getModeScopedElement('PerceptronClassWeight')?.value
            
            hyperparameters['PerceptronFitIntercept'] = PerceptronFitIntercept
            hyperparameters['PerceptronShuffle'] = PerceptronShuffle
            hyperparameters['PerceptronEarlyStopping'] = PerceptronEarlyStopping
            hyperparameters['PerceptronWarmStart'] = PerceptronWarmStart
            hyperparameters['PerceptronPenalty'] = PerceptronPenalty
            hyperparameters['PerceptronAlpha'] = parseFloat(PerceptronAlpha)
            hyperparameters['PerceptronTol'] = parseFloat(PerceptronTol)
            hyperparameters['PerceptronVerbose'] = parseInt(PerceptronVerbose)
            hyperparameters['PerceptronNJobs'] = parseInt(PerceptronNJobs)
            //hyperparameters['PerceptronRandomState'] = parseInt(PerceptronRandomState)
            hyperparameters['PerceptronValidationFraction'] = parseFloat(PerceptronValidationFraction)
            hyperparameters['PerceptronNIterNoChange'] = parseInt(PerceptronNIterNoChange)
            hyperparameters['PerceptronClassWeight'] = PerceptronClassWeight
            
            
        }
        
    } 
    else if (selectedModel === "MLP") {
        const hidden_layer_size1 = getModeScopedElement('hidden_layer_sizes1');
        const hidden_layer_sizes2 = getModeScopedElement('hidden_layer_sizes2');
        const hidden_layer_sizes3 = getModeScopedElement('hidden_layer_sizes3');
        const activation = getModeScopedElement('activation');
        const solver = getModeScopedElement('MLPSolver');
        
        hyperparameters['hidden_layer_sizes1'] = hidden_layer_size1.value
        hyperparameters['hidden_layer_sizes2'] = hidden_layer_sizes2.value
        hyperparameters['hidden_layer_sizes3'] = hidden_layer_sizes3.value
        hyperparameters['activation'] = activation.value
        hyperparameters['solver'] = solver.value

        let nonreqMLPSlider = getModeScopedElement('nonreqMLPSlider')
        if (nonreqMLPSlider.checked){
            nonreq=true
            let MLPNesterovsMomentum = getModeScopedElement('MLPNesterovsMomentum').value
            let MLPEarlyStopping = getModeScopedElement('MLPEarlyStopping').value
            let MLPShuffle = getModeScopedElement('MLPShuffle').value
            let MLPVerbose = getModeScopedElement('MLPVerbose').value
            let MLPWarmStart = getModeScopedElement('MLPWarmStart').value
            let MLPBatchSize = getModeScopedElement('MLPBatchSize').value
            let MLPLearningRateInit = getModeScopedElement('MLPLearningRateInit').value
            let MLPPowerT = getModeScopedElement('MLPPowerT').value
            let MLPMaxIter = getModeScopedElement('MLPMaxIter').value
            //let MLPRandomState = document.getElementById('MLPRandomState').value
            let MLPTol = getModeScopedElement('MLPTol').value
            let MLPMomentum = getModeScopedElement('MLPMomentum').value
            let MLPValidationFraction = getModeScopedElement('MLPValidationFraction').value
            let MLPBeta1 = getModeScopedElement('MLPBeta1').value
            let MLPBeta2 = getModeScopedElement('MLPBeta2').value
            let MLPEpsilon = getModeScopedElement('MLPEpsilon').value
            const alpha = getModeScopedElement('MLPAlpha');
            const learning_rate = getModeScopedElement('MLPLearning_rate');
            
            hyperparameters['learning_rate'] = learning_rate.value
            hyperparameters['alpha'] = parseFloat(alpha.value)
            hyperparameters['MLPNesterovsMomentum'] = MLPNesterovsMomentum
            hyperparameters['MLPEarlyStopping'] = MLPEarlyStopping
            hyperparameters['MLPShuffle'] = MLPShuffle
            hyperparameters['MLPVerbose'] = MLPVerbose
            hyperparameters['MLPWarmStart'] = MLPWarmStart
            if (MLPBatchSize == 'auto'){
                hyperparameters['MLPBatchSize'] = MLPBatchSize //auto or int
            }
            else{
                hyperparameters['MLPBatchSize'] = parseInt(MLPBatchSize) //auto or int
            }
            hyperparameters['MLPLearningRateInit'] = parseFloat(MLPLearningRateInit)
            hyperparameters['MLPPowerT'] = parseFloat(MLPPowerT)
            hyperparameters['MLPMaxIter'] = parseInt(MLPMaxIter)
            //hyperparameters['MLPRandomState'] = parseInt(MLPRandomState)
            hyperparameters['MLPTol'] = parseFloat(MLPTol)
            hyperparameters['MLPMomentum'] = parseFloat(MLPMomentum)
            hyperparameters['MLPValidationFraction'] = parseFloat(MLPValidationFraction)
            hyperparameters['MLPBeta1'] = parseFloat(MLPBeta1)
            hyperparameters['MLPBeta2'] = parseFloat(MLPBeta2)
            hyperparameters['MLPEpsilon'] = parseFloat(MLPEpsilon)
            
        }
        
    } 
    else if (selectedModel === "K-Nearest") {
        // Get essential hyperparameters - check advanced page first, then regular
        const n_neighbors = isAdvancedPage 
            ? document.getElementById('advancedN_neighbors')
            : document.getElementById('n_neighbors');
        if (n_neighbors) {
            hyperparameters['n_neighbors'] = parseFloat(n_neighbors.value);
        }

        let nonreqKNearestSlider = getModeScopedElement('nonreqKNearestSlider')
        if (nonreqKNearestSlider.checked){
            nonreq=true
            let KNearestWeights = getModeScopedElement('KNearestWeights').value
            let KNearestAlgorithm = getModeScopedElement('KNearestAlgorithm').value
            let KNearestLeafSize = getModeScopedElement('KNearestLeafSize').value
            let KNearestP = getModeScopedElement('KNearestP').value
            let KNearestMetricParams = getModeScopedElement('KNearestMetricParams').value
            let KNearestNJobs = getModeScopedElement('KNearestNJobs').value
            const metric = getModeScopedElement('metric');
            
            hyperparameters['metric'] = metric.value
            hyperparameters['KNearestWeights'] = KNearestWeights
            hyperparameters['KNearestAlgorithm'] = KNearestAlgorithm
            hyperparameters['KNearestLeafSize'] = parseInt(KNearestLeafSize)
            hyperparameters['KNearestP'] = parseInt(KNearestP)
            hyperparameters['KNearestMetricParams'] = KNearestMetricParams
            hyperparameters['KNearestNJobs'] = parseInt(KNearestNJobs)
            
        }
        
    } 
    else if (selectedModel === "gradient_boosting") {
        // Get essential hyperparameters - check advanced page first, then regular
        const n_estimators = isAdvancedPage 
            ? document.getElementById('advancedGBn_estimators')
            : document.getElementById('GBn_estimators');
        const learning_rate = isAdvancedPage 
            ? document.getElementById('advancedGBlearn')
            : document.getElementById('GBlearn');
        if (n_estimators) hyperparameters['n_estimators'] = parseFloat(n_estimators.value);
        if (learning_rate) hyperparameters['learning_rate'] = parseFloat(learning_rate.value);
    

        let nonreqGBSlider = getModeScopedElement('nonreqGBSlider')
        if (nonreqGBSlider.checked){
            nonreq=true
            let GBLoss = getModeScopedElement('GBLoss').value
            let GBWarmStart = getModeScopedElement('GBWarmStart').value
            let GBCriterion = getModeScopedElement('GBCriterion').value
            let GBSubsample = getModeScopedElement('GBSubsample').value
            let GBMinSamplesSplit = getModeScopedElement('GBMinSamplesSplit').value
            let GBMinSamplesLeaf = getModeScopedElement('GBMinSamplesLeaf').value
            let GBMinWeightFractionLeaf = getModeScopedElement('GBMinWeightFractionLeaf').value
            let GBMinImpurityDecrease = getModeScopedElement('GBMinImpurityDecrease').value
            let GBInit = getModeScopedElement('GBInit').value
            //let GBRandomState = document.getElementById('GBRandomState').value
            let GBMaxFeatrues = getModeScopedElement('GBMaxFeatrues').value
            let GBAlpha = getModeScopedElement('GBAlpha').value
            let GBVerbose = getModeScopedElement('GBVerbose').value
            let GBMaxLeafNodes = getModeScopedElement('GBMaxLeafNodes').value
            const max_depth = getModeScopedElement('GBMax_depth');
            
            hyperparameters['max_depth'] = parseFloat(max_depth.value)
            hyperparameters['GBLoss'] = GBLoss
            hyperparameters['GBWarmStart'] = GBWarmStart
            hyperparameters['GBCriterion'] = GBCriterion
            hyperparameters['GBSubsample'] = parseFloat(GBSubsample)
            hyperparameters['GBMinSamplesSplit'] = parseFloat(GBMinSamplesSplit)
            hyperparameters['GBMinSamplesLeaf'] = parseFloat(GBMinSamplesLeaf)
            hyperparameters['GBMinWeightFractionLeaf'] = parseFloat(GBMinWeightFractionLeaf)
            hyperparameters['GBMinImpurityDecrease'] = parseFloat(GBMinImpurityDecrease)
            hyperparameters['GBInit'] = GBInit
            //hyperparameters['GBRandomState'] = parseInt(GBRandomState)
            hyperparameters['GBMaxFeatrues'] = GBMaxFeatrues //int, float, or string
            hyperparameters['GBAlpha'] = parseFloat(GBAlpha)
            hyperparameters['GBVerbose'] = parseInt(GBVerbose)
            hyperparameters['GBMaxLeafNodes'] = parseInt(GBMaxLeafNodes)
            
        }
    }

    else if (selectedModel === "Logistic_classifier"){
        let nonreqLogisticClassifierSlider = getModeScopedElement('nonreqLogisticClassifierSlider')
        if (nonreqLogisticClassifierSlider.checked){
            nonreq=true
            let Class_LogisticDual = getModeScopedElement('Class_LogisticDual').value
            let Class_LogisticFitIntercept = getModeScopedElement('Class_LogisticFitIntercept').value
            let Class_LogisticSolver = getModeScopedElement('Class_LogisticSolver').value
            let Class_LogisticWarmStart = getModeScopedElement('Class_LogisticWarmStart').value
            let Class_CLogistic = getModeScopedElement('Class_CLogistic').value
            let Class_Logistic_penalty = getModeScopedElement('Class_Logistic_penalty').value
            let Class_LogisticTol = getModeScopedElement('Class_LogisticTol').value
            let Class_Logisticintercept_scaling = getModeScopedElement('Class_Logisticintercept_scaling').value
            let Class_LogisticClassWeight = getModeScopedElement('Class_LogisticClassWeight').value
            let Class_LogisticMaxIterations = getModeScopedElement('Class_LogisticMaxIterations').value
            let Class_LogisticVerbose = getModeScopedElement('Class_LogisticVerbose').value
            let Class_LogisticNJobs = getModeScopedElement('Class_LogisticNJobs').value
            let Class_Logisticl1Ratio = getModeScopedElement('Class_Logisticl1Ratio').value

            hyperparameters['Class_LogisticDual'] = Class_LogisticDual
            hyperparameters['Class_LogisticFitIntercept'] = Class_LogisticFitIntercept
            hyperparameters['Class_LogisticSolver'] = Class_LogisticSolver
            hyperparameters['Class_LogisticWarmStart'] = Class_LogisticWarmStart
            hyperparameters['Class_CLogistic'] = parseFloat(Class_CLogistic)
            hyperparameters['Class_Logistic_penalty'] = Class_Logistic_penalty
            hyperparameters['Class_LogisticTol'] = parseFloat(Class_LogisticTol)
            hyperparameters['Class_Logisticintercept_scaling'] = parseInt(Class_Logisticintercept_scaling)
            hyperparameters['Class_LogisticClassWeight'] = Class_LogisticClassWeight
            hyperparameters['Class_LogisticMaxIterations'] = parseInt(Class_LogisticMaxIterations)
            hyperparameters['Class_LogisticVerbose'] = parseInt(Class_LogisticVerbose)
            hyperparameters['Class_LogisticNJobs'] = parseInt(Class_LogisticNJobs)
            hyperparameters['Class_Logisticl1Ratio'] = parseFloat(Class_Logisticl1Ratio)

        }
    }
    else if (selectedModel === "MLP_classifier"){
        const hidden_layer_sizes1 = getModeScopedElement('Class_hidden_layer_sizes1');
        const hidden_layer_sizes2 = getModeScopedElement('Class_hidden_layer_sizes2');
        const hidden_layer_sizes3 = getModeScopedElement('Class_hidden_layer_sizes3');
        const activation = getModeScopedElement('Class_activation');
        const solver = getModeScopedElement('Class_MLPSolver');
        
        hyperparameters['hidden_layer_sizes1'] = hidden_layer_sizes1.value
        hyperparameters['hidden_layer_sizes2'] = hidden_layer_sizes2.value
        hyperparameters['hidden_layer_sizes3'] = hidden_layer_sizes3.value
        hyperparameters['activation'] = activation.value
        hyperparameters['solver'] = solver.value

        let nonreqMLPSlider = getModeScopedElement('nonreqMLPClassifierSlider')
        if (nonreqMLPSlider.checked){
            nonreq=true
            let MLPNesterovsMomentum = getModeScopedElement('Class_MLPNesterovsMomentum').value
            let MLPEarlyStopping = getModeScopedElement('Class_MLPEarlyStopping').value
            let MLPShuffle = getModeScopedElement('Class_MLPShuffle').value
            let MLPVerbose = getModeScopedElement('Class_MLPVerbose').value
            let MLPWarmStart = getModeScopedElement('Class_MLPWarmStart').value
            let MLPBatchSize = getModeScopedElement('Class_MLPBatchSize').value
            let MLPLearningRateInit = getModeScopedElement('Class_MLPLearningRateInit').value
            let MLPPowerT = getModeScopedElement('Class_MLPPowerT').value
            let MLPMaxIter = getModeScopedElement('Class_MLPMaxIter').value
            //let MLPRandomState = document.getElementById('MLPRandomState').value
            let MLPTol = getModeScopedElement('Class_MLPTol').value
            let MLPMomentum = getModeScopedElement('Class_MLPMomentum').value
            let MLPValidationFraction = getModeScopedElement('Class_MLPValidationFraction').value
            let MLPBeta1 = getModeScopedElement('Class_MLPBeta1').value
            let MLPBeta2 = getModeScopedElement('Class_MLPBeta2').value
            let MLPEpsilon = getModeScopedElement('Class_MLPEpsilon').value
            const alpha = getModeScopedElement('Class_MLPAlpha');
            const learning_rate = getModeScopedElement('Class_MLPLearning_rate');
            
            hyperparameters['learning_rate'] = learning_rate.value
            hyperparameters['alpha'] = parseFloat(alpha.value)
            hyperparameters['MLPNesterovsMomentum'] = MLPNesterovsMomentum
            hyperparameters['MLPEarlyStopping'] = MLPEarlyStopping
            hyperparameters['MLPShuffle'] = MLPShuffle
            hyperparameters['MLPVerbose'] = MLPVerbose
            hyperparameters['MLPWarmStart'] = MLPWarmStart
            if (MLPBatchSize == 'auto'){
                hyperparameters['MLPBatchSize'] = MLPBatchSize //auto or int
            }
            else{
                hyperparameters['MLPBatchSize'] = parseInt(MLPBatchSize) //auto or int
            }
            hyperparameters['MLPLearningRateInit'] = parseFloat(MLPLearningRateInit)
            hyperparameters['MLPPowerT'] = parseFloat(MLPPowerT)
            hyperparameters['MLPMaxIter'] = parseInt(MLPMaxIter)
            //hyperparameters['MLPRandomState'] = parseInt(MLPRandomState)
            hyperparameters['MLPTol'] = parseFloat(MLPTol)
            hyperparameters['MLPMomentum'] = parseFloat(MLPMomentum)
            hyperparameters['MLPValidationFraction'] = parseFloat(MLPValidationFraction)
            hyperparameters['MLPBeta1'] = parseFloat(MLPBeta1)
            hyperparameters['MLPBeta2'] = parseFloat(MLPBeta2)
            hyperparameters['MLPEpsilon'] = parseFloat(MLPEpsilon)
            
        }  
    }
    
    else if (selectedModel === "RF_classifier"){
        // Get essential hyperparameters - check advanced page first, then regular
        let n_estimators = isAdvancedPage 
            ? document.getElementById('advancedClass_RFn_estmators')
            : document.getElementById('Class_RFn_estmators');
        if (n_estimators) {
            hyperparameters['n_estimators'] = parseFloat(n_estimators.value);
        }
        

        let nonreqRFSlider = getModeScopedElement('nonreqRFClassifierSlider')
        if (nonreqRFSlider.checked){
            nonreq=true
            let RFBoostrap = getModeScopedElement('Class_RFBoostrap').value
            let RFoobScore = getModeScopedElement('Class_RFoobScore').value
            let RFWarmStart = getModeScopedElement('Class_RFWarmStart').value
            let RFmin_weight_fraction_leaf = getModeScopedElement('Class_RFmin_weight_fraction_leaf').value
            let RFMaxLeafNodes = getModeScopedElement('Class_RFMaxLeafNodes').value
            let RFMinImpurityDecrease = getModeScopedElement('Class_RFMinImpurityDecrease').value
            let RFNJobs = getModeScopedElement('Class_RFNJobs').value
            //let RFRandomState = document.getElementById('RFRandomState').value
            let RFVerbose  = getModeScopedElement('Class_RFVerbose').value

            const min_samples_split = getModeScopedElement('Class_min_samples_split');
            const min_samples_leaf = getModeScopedElement('Class_min_samples_leaf');
            const max_depth = getModeScopedElement('Class_RFMax_depth');
            if (max_depth !== null) {
                hyperparameters['max_depth'] = parseFloat(max_depth.value)
            }
            hyperparameters['min_samples_split'] = parseFloat(min_samples_split.value)
            hyperparameters['min_samples_leaf'] = parseFloat(min_samples_leaf.value)
            
            hyperparameters['RFBoostrap'] = RFBoostrap
            hyperparameters['RFoobScore'] = RFoobScore
            hyperparameters['RFWarmStart'] = RFWarmStart
            hyperparameters['RFmin_weight_fraction_leaf'] = parseFloat(RFmin_weight_fraction_leaf)
            hyperparameters['RFMaxLeafNodes'] = parseInt(RFMaxLeafNodes)
            hyperparameters['RFMinImpurityDecrease'] = parseFloat(RFMinImpurityDecrease)
            hyperparameters['RFNJobs'] = parseInt(RFNJobs)
            //hyperparameters['RFRandomState'] = parseInt(RFRandomState)
            hyperparameters['RFVerbose'] = parseInt(RFVerbose)
        }
    }
    
    else if (selectedModel === "SVC_classifier"){
        const C = getModeScopedElement('SVC_C');
        const kernel = getModeScopedElement('Class_kernel');
        hyperparameters['C'] = parseFloat(C.value)
        hyperparameters['kernel'] = kernel.value
        if (kernel.value === 'poly'){
            const degree = getModeScopedElement('Class_polyDegree');
            hyperparameters['degree'] = parseFloat(degree.value)
            const gamma = getModeScopedElement('SVCGamma');
            if (gamma.value === 'scale' || gamma.value === 'auto'){
                hyperparameters['gamma'] = gamma.value;
            }
            else {
                hyperparameters['gamma'] = parseFloat(gamma.value);
            }
        }
        else if (kernel.value === 'rbf' || kernel.value === 'sigmoid'){
            const gamma = getModeScopedElement('SVCGamma');
            if (gamma.value === 'scale' || gamma.value === 'auto'){
                hyperparameters['gamma'] = gamma.value;
            }
            else {
                hyperparameters['gamma'] = parseFloat(gamma.value);
            }
        }

        let nonreqSVMSlider = getModeScopedElement('nonreqSVCClassifierSlider')
        if (nonreqSVMSlider.checked){
            nonreq=true
            let SVCshrinking = getModeScopedElement('SVCshrinking').value
            let SVCprobability = getModeScopedElement('SVCprobability').value
            let SVCBreakTies = getModeScopedElement('SVCBreakTies').value
            let SVCverbose = getModeScopedElement('SVCverbose').value
            let SVCcoef0 = getModeScopedElement('SVCcoef0').value
            let SVCtol = getModeScopedElement('SVCtol').value
            let SVCCacheSize = getModeScopedElement('SVCCacheSize').value
            let SVCClassWeight = getModeScopedElement('SVCClassWeight').value
            let SVCmaxIter = getModeScopedElement('SVCmaxIter').value
            let SVCdecisionFunctionShape = getModeScopedElement('SVCdecisionFunctionShape').value
            //let SVMrandomState = document.getElementById('SVMrandomState').value
            
            hyperparameters['SVCshrinking'] = SVCshrinking
            hyperparameters['SVCprobability'] = SVCprobability
            hyperparameters['SVCBreakTies'] = SVCBreakTies
            hyperparameters['SVCverbose'] = SVCverbose
            hyperparameters['SVCcoef0'] = parseFloat(SVCcoef0)
            hyperparameters['SVCtol'] = parseFloat(SVCtol)
            hyperparameters['SVCCacheSize'] = parseFloat(SVCCacheSize)
            hyperparameters['SVCClassWeight'] = SVCClassWeight.trim() === '' ? null : SVCClassWeight.trim()
            hyperparameters['SVCmaxIter'] = parseInt(SVCmaxIter)
            hyperparameters['SVCdecisionFunctionShape'] = SVCdecisionFunctionShape
            //hyperparameters['SVMrandomState'] = SVMrandomState
            
        }
    }

    else if (selectedModel === 'agglo'){
        const n_clusters = getModeScopedElement('Agg_n_clusters').value
        hyperparameters['n_clusters'] = parseInt(n_clusters)
        
        let nonreqAgglomerativeSlider = getModeScopedElement('nonreqAgglomerativeSlider')
        if (nonreqAgglomerativeSlider.checked){
            nonreq=true
            let metric = getModeScopedElement('Aggmetric').value
            let memory = getModeScopedElement('Aggmemory').value
            let compute_full_tree = getModeScopedElement('aggcompute_full_tree').value
            let linkage = getModeScopedElement('Agglinkage').value
            let distance_threshold = getModeScopedElement('Aggdistance_threshold').value
            let compute_distances = getModeScopedElement('aggcompute_distances').value

            hyperparameters['metric']=metric
            hyperparameters['memory']=memory
            hyperparameters['compute_full_tree']=compute_full_tree
            hyperparameters['linkage']=linkage
            hyperparameters['distance_threshold']=parseFloat(distance_threshold)
            hyperparameters['compute_distances']=compute_distances

        }

    }

    else if (selectedModel === 'gmm'){
        const n_components = getModeScopedElement('Gaun_components').value
        hyperparameters['n_components'] = parseInt(n_components)
        
        let nonreqGaussianSlider = getModeScopedElement('nonreqGaussianSlider')
        if (nonreqGaussianSlider.checked){
            nonreq=true
            let covariance_type = getModeScopedElement('Gaucovariance_type').value
            let tol = getModeScopedElement('GauTol').value
            let reg_covar = getModeScopedElement('Gaureg_covar').value
            let max_iter = getModeScopedElement('GauMax_iter').value
            let n_init = getModeScopedElement('Gaun_init').value
            let init_params = getModeScopedElement('Gauinit_params').value
            let weights_init = getModeScopedElement('Gauweights_init').value
            let means_init = getModeScopedElement('Gaumeans_init').value
            let precisions_init = getModeScopedElement('Gauprecisions_init').value
            let warm_start = getModeScopedElement('GauWarmStart').value
            let verbose = getModeScopedElement('GauVerbose').value
            let verbose_interval = getModeScopedElement('GauVerbose_interval').value

            hyperparameters['covariance_type']=covariance_type
            hyperparameters['tol']=parseFloat(tol)
            hyperparameters['reg_covar']=parseFloat(reg_covar)
            hyperparameters['max_iter']=parseInt(max_iter)
            hyperparameters['n_init']=parseInt(n_init)
            hyperparameters['init_params']=init_params
            hyperparameters['weights_init']=weights_init
            hyperparameters['means_init']=means_init
            hyperparameters['precisions_init']=precisions_init
            hyperparameters['warm_start']=warm_start
            hyperparameters['verbose']=parseInt(verbose)
            hyperparameters['verbose_interval']=parseInt(verbose_interval)

        }
    }

    else if (selectedModel === 'kmeans'){
        const n_clusters = getModeScopedElement('Kmeansn_clusters').value
        hyperparameters['n_clusters'] = parseInt(n_clusters)
        
        let nonreqKmeansSlider = getModeScopedElement('nonreqKmeansSlider')
        if (nonreqKmeansSlider.checked){
            nonreq=true
            let init = getModeScopedElement('kmeansInit').value
            let n_init = getModeScopedElement('kmeansn_init').value
            let max_iter = getModeScopedElement('kmeansmax_iter').value
            let tol = getModeScopedElement('kmeanstol').value
            let verbose = getModeScopedElement('kmeansverbose').value
            let copy_x = getModeScopedElement('kmeansCopyX').value
            let algorithm = getModeScopedElement('Kmeansalgorithm').value

            hyperparameters['init'] = init
            hyperparameters['n_init'] = n_init
            hyperparameters['max_iter'] = parseInt(max_iter)
            hyperparameters['tol']= parseFloat(tol)
            hyperparameters['verbose'] = parseInt(verbose)
            hyperparameters['copy_x'] = copy_x
            hyperparameters['algorithm'] = algorithm

        }
    }
    
    // Additional regression models hyperparameter collection
    else if (selectedModel === "AdaBoost") {
        const n_estimators = isAdvancedPage 
            ? document.getElementById('advancedAdaBoostNEstimators')
            : null;
        const learning_rate = isAdvancedPage 
            ? document.getElementById('advancedAdaBoostLearningRate')
            : null;
        if (n_estimators) hyperparameters['n_estimators'] = parseInt(n_estimators.value);
        if (learning_rate) hyperparameters['learning_rate'] = parseFloat(learning_rate.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqAdaBoostSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const loss = document.getElementById('AdaBoostLoss');
            if (loss) hyperparameters['loss'] = loss.value;
        }
    }
    else if (selectedModel === "Bagging") {
        const n_estimators = isAdvancedPage 
            ? document.getElementById('advancedBaggingNEstimators')
            : null;
        if (n_estimators) hyperparameters['n_estimators'] = parseInt(n_estimators.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqBaggingSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const maxSamples = document.getElementById('BaggingMaxSamples');
            const maxFeatures = document.getElementById('BaggingMaxFeatures');
            const bootstrap = document.getElementById('BaggingBootstrap');
            const bootstrapFeatures = document.getElementById('BaggingBootstrapFeatures');
            const oobScore = document.getElementById('BaggingOobScore');
            const warmStart = document.getElementById('BaggingWarmStart');
            const nJobs = document.getElementById('BaggingNJobs');
            const verbose = document.getElementById('BaggingVerbose');
            if (maxSamples) hyperparameters['max_samples'] = maxSamples.value;
            if (maxFeatures) hyperparameters['max_features'] = maxFeatures.value;
            if (bootstrap) hyperparameters['bootstrap'] = bootstrap.value === 'true';
            if (bootstrapFeatures) hyperparameters['bootstrap_features'] = bootstrapFeatures.value === 'true';
            if (oobScore) hyperparameters['oob_score'] = oobScore.value === 'true';
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
        }
    }
    else if (selectedModel === "DecisionTree") {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqDecisionTreeSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const criterion = document.getElementById('DecisionTreeCriterion');
            const splitter = document.getElementById('DecisionTreeSplitter');
            const maxDepth = document.getElementById('DecisionTreeMaxDepth');
            const minSamplesSplit = document.getElementById('DecisionTreeMinSamplesSplit');
            const minSamplesLeaf = document.getElementById('DecisionTreeMinSamplesLeaf');
            const minWeightFractionLeaf = document.getElementById('DecisionTreeMinWeightFractionLeaf');
            const maxFeatures = document.getElementById('DecisionTreeMaxFeatures');
            const maxLeafNodes = document.getElementById('DecisionTreeMaxLeafNodes');
            const minImpurityDecrease = document.getElementById('DecisionTreeMinImpurityDecrease');
            const ccpAlpha = document.getElementById('DecisionTreeCcpAlpha');
            if (criterion) hyperparameters['criterion'] = criterion.value;
            if (splitter) hyperparameters['splitter'] = splitter.value;
            if (maxDepth && maxDepth.value) hyperparameters['max_depth'] = parseInt(maxDepth.value);
            if (minSamplesSplit) hyperparameters['min_samples_split'] = parseFloat(minSamplesSplit.value);
            if (minSamplesLeaf) hyperparameters['min_samples_leaf'] = parseFloat(minSamplesLeaf.value);
            if (minWeightFractionLeaf) hyperparameters['min_weight_fraction_leaf'] = parseFloat(minWeightFractionLeaf.value);
            if (maxFeatures && maxFeatures.value) hyperparameters['max_features'] = maxFeatures.value;
            if (maxLeafNodes && maxLeafNodes.value) hyperparameters['max_leaf_nodes'] = parseInt(maxLeafNodes.value);
            if (minImpurityDecrease) hyperparameters['min_impurity_decrease'] = parseFloat(minImpurityDecrease.value);
            if (ccpAlpha) hyperparameters['ccp_alpha'] = parseFloat(ccpAlpha.value);
        }
    }
    else if (selectedModel === "SGD") {
        const loss = isAdvancedPage ? document.getElementById('advancedSGDLoss') : null;
        const penalty = isAdvancedPage ? document.getElementById('advancedSGDPenalty') : null;
        const alpha = isAdvancedPage ? document.getElementById('advancedSGDAlpha') : null;
        const l1Ratio = isAdvancedPage ? document.getElementById('advancedSGDL1Ratio') : null;
        if (loss) hyperparameters['loss'] = loss.value;
        if (penalty) hyperparameters['penalty'] = penalty.value;
        if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
        if (l1Ratio) hyperparameters['l1_ratio'] = parseFloat(l1Ratio.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqSGDSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const fitIntercept = document.getElementById('SGDFitIntercept');
            const maxIter = document.getElementById('SGDMaxIter');
            const tol = document.getElementById('SGDTol');
            const shuffle = document.getElementById('SGDShuffle');
            const verbose = document.getElementById('SGDVerbose');
            const epsilon = document.getElementById('SGDEpsilon');
            const learningRate = document.getElementById('SGDLearningRate');
            const eta0 = document.getElementById('SGDEta0');
            const powerT = document.getElementById('SGDPowerT');
            const earlyStopping = document.getElementById('SGDEarlyStopping');
            const validationFraction = document.getElementById('SGDValidationFraction');
            const nIterNoChange = document.getElementById('SGDNIterNoChange');
            const warmStart = document.getElementById('SGDWarmStart');
            const average = document.getElementById('SGDAverage');
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (shuffle) hyperparameters['shuffle'] = shuffle.value === 'true';
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
            if (epsilon) hyperparameters['epsilon'] = parseFloat(epsilon.value);
            if (learningRate) hyperparameters['learning_rate'] = learningRate.value;
            if (eta0) hyperparameters['eta0'] = parseFloat(eta0.value);
            if (powerT) hyperparameters['power_t'] = parseFloat(powerT.value);
            if (earlyStopping) hyperparameters['early_stopping'] = earlyStopping.value === 'true';
            if (validationFraction) hyperparameters['validation_fraction'] = parseFloat(validationFraction.value);
            if (nIterNoChange) hyperparameters['n_iter_no_change'] = parseInt(nIterNoChange.value);
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (average) hyperparameters['average'] = average.value === 'true';
        }
    }
    else if (selectedModel === "HistGradientBoosting") {
        const learningRate = isAdvancedPage ? document.getElementById('advancedHistGBLearningRate') : null;
        const maxIter = isAdvancedPage ? document.getElementById('advancedHistGBMaxIter') : null;
        const maxLeafNodes = isAdvancedPage ? document.getElementById('advancedHistGBMaxLeafNodes') : null;
        if (learningRate) hyperparameters['learning_rate'] = parseFloat(learningRate.value);
        if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
        if (maxLeafNodes) hyperparameters['max_leaf_nodes'] = parseInt(maxLeafNodes.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqHistGBSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const loss = document.getElementById('HistGBLoss');
            const maxDepth = document.getElementById('HistGBMaxDepth');
            const minSamplesLeaf = document.getElementById('HistGBMinSamplesLeaf');
            const l2Regularization = document.getElementById('HistGBL2Regularization');
            const maxBins = document.getElementById('HistGBMaxBins');
            const warmStart = document.getElementById('HistGBWarmStart');
            const earlyStopping = document.getElementById('HistGBEarlyStopping');
            const scoring = document.getElementById('HistGBScoring');
            const validationFraction = document.getElementById('HistGBValidationFraction');
            const nIterNoChange = document.getElementById('HistGBNIterNoChange');
            const tol = document.getElementById('HistGBTol');
            const verbose = document.getElementById('HistGBVerbose');
            if (loss) hyperparameters['loss'] = loss.value;
            if (maxDepth && maxDepth.value) hyperparameters['max_depth'] = parseInt(maxDepth.value);
            if (minSamplesLeaf) hyperparameters['min_samples_leaf'] = parseInt(minSamplesLeaf.value);
            if (l2Regularization) hyperparameters['l2_regularization'] = parseFloat(l2Regularization.value);
            if (maxBins) hyperparameters['max_bins'] = parseInt(maxBins.value);
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (earlyStopping) hyperparameters['early_stopping'] = earlyStopping.value;
            if (scoring) hyperparameters['scoring'] = scoring.value;
            if (validationFraction) hyperparameters['validation_fraction'] = parseFloat(validationFraction.value);
            if (nIterNoChange) hyperparameters['n_iter_no_change'] = parseInt(nIterNoChange.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
        }
    }
    else if (selectedModel === "Huber") {
        const epsilon = isAdvancedPage ? document.getElementById('advancedHuberEpsilon') : null;
        const alpha = isAdvancedPage ? document.getElementById('advancedHuberAlpha') : null;
        if (epsilon) hyperparameters['epsilon'] = parseFloat(epsilon.value);
        if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqHuberSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const maxIter = document.getElementById('HuberMaxIter');
            const warmStart = document.getElementById('HuberWarmStart');
            const fitIntercept = document.getElementById('HuberFitIntercept');
            const tol = document.getElementById('HuberTol');
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
        }
    }
    else if (selectedModel === "Quantile") {
        const quantile = isAdvancedPage ? document.getElementById('advancedQuantileQuantile') : null;
        const alpha = isAdvancedPage ? document.getElementById('advancedQuantileAlpha') : null;
        if (quantile) hyperparameters['quantile'] = parseFloat(quantile.value);
        if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqQuantileSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const fitIntercept = document.getElementById('QuantileFitIntercept');
            const solver = document.getElementById('QuantileSolver');
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (solver) hyperparameters['solver'] = solver.value;
        }
    }
    else if (selectedModel === "LinearSVR") {
        const c = isAdvancedPage ? document.getElementById('advancedLinearSVRC') : null;
        const epsilon = isAdvancedPage ? document.getElementById('advancedLinearSVREpsilon') : null;
        if (c) hyperparameters['C'] = parseFloat(c.value);
        if (epsilon) hyperparameters['epsilon'] = parseFloat(epsilon.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqLinearSVRSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const loss = document.getElementById('LinearSVRLoss');
            const tol = document.getElementById('LinearSVRTol');
            const fitIntercept = document.getElementById('LinearSVRFitIntercept');
            const interceptScaling = document.getElementById('LinearSVRInterceptScaling');
            const dual = document.getElementById('LinearSVRDual');
            const verbose = document.getElementById('LinearSVRVerbose');
            const maxIter = document.getElementById('LinearSVRMaxIter');
            if (loss) hyperparameters['loss'] = loss.value;
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (interceptScaling) hyperparameters['intercept_scaling'] = parseFloat(interceptScaling.value);
            if (dual) hyperparameters['dual'] = dual.value === 'auto' ? 'auto' : dual.value === 'true';
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
        }
    }
    else if (selectedModel === "NuSVR") {
        const nu = isAdvancedPage ? document.getElementById('advancedNuSVRNu') : null;
        const c = isAdvancedPage ? document.getElementById('advancedNuSVRC') : null;
        const kernel = isAdvancedPage ? document.getElementById('advancedNuSVRKernel') : null;
        if (nu) hyperparameters['nu'] = parseFloat(nu.value);
        if (c) hyperparameters['C'] = parseFloat(c.value);
        if (kernel) hyperparameters['kernel'] = kernel.value;
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqNuSVRSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const degree = document.getElementById('NuSVRDegree');
            const gamma = document.getElementById('NuSVRGamma');
            const coef0 = document.getElementById('NuSVRCoef0');
            const shrinking = document.getElementById('NuSVRShrinking');
            const tol = document.getElementById('NuSVRTol');
            const cacheSize = document.getElementById('NuSVRCacheSize');
            const verbose = document.getElementById('NuSVRVerbose');
            const maxIter = document.getElementById('NuSVRMaxIter');
            if (degree) hyperparameters['degree'] = parseInt(degree.value);
            if (gamma) hyperparameters['gamma'] = gamma.value;
            if (coef0) hyperparameters['coef0'] = parseFloat(coef0.value);
            if (shrinking) hyperparameters['shrinking'] = shrinking.value === 'true';
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (cacheSize) hyperparameters['cache_size'] = parseFloat(cacheSize.value);
            if (verbose) hyperparameters['verbose'] = verbose.value === 'true';
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
        }
    }
    else if (selectedModel === "PassiveAggressive") {
        const c = isAdvancedPage ? document.getElementById('advancedPassiveAggressiveC') : null;
        const epsilon = isAdvancedPage ? document.getElementById('advancedPassiveAggressiveEpsilon') : null;
        if (c) hyperparameters['C'] = parseFloat(c.value);
        if (epsilon) hyperparameters['epsilon'] = parseFloat(epsilon.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqPassiveAggressiveSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const loss = document.getElementById('PassiveAggressiveLoss');
            const fitIntercept = document.getElementById('PassiveAggressiveFitIntercept');
            const maxIter = document.getElementById('PassiveAggressiveMaxIter');
            const tol = document.getElementById('PassiveAggressiveTol');
            const shuffle = document.getElementById('PassiveAggressiveShuffle');
            const verbose = document.getElementById('PassiveAggressiveVerbose');
            const earlyStopping = document.getElementById('PassiveAggressiveEarlyStopping');
            const validationFraction = document.getElementById('PassiveAggressiveValidationFraction');
            const nIterNoChange = document.getElementById('PassiveAggressiveNIterNoChange');
            const warmStart = document.getElementById('PassiveAggressiveWarmStart');
            const average = document.getElementById('PassiveAggressiveAverage');
            if (loss) hyperparameters['loss'] = loss.value;
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (shuffle) hyperparameters['shuffle'] = shuffle.value === 'true';
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
            if (earlyStopping) hyperparameters['early_stopping'] = earlyStopping.value === 'true';
            if (validationFraction) hyperparameters['validation_fraction'] = parseFloat(validationFraction.value);
            if (nIterNoChange) hyperparameters['n_iter_no_change'] = parseInt(nIterNoChange.value);
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (average) hyperparameters['average'] = average.value === 'true';
        }
    }
    else if (selectedModel === "RANSAC") {
        const maxTrials = isAdvancedPage ? document.getElementById('advancedRANSACMaxTrials') : null;
        if (maxTrials) hyperparameters['max_trials'] = parseInt(maxTrials.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqRANSACSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const minSamples = document.getElementById('RANSACMinSamples');
            const residualThreshold = document.getElementById('RANSACResidualThreshold');
            const stopNInliers = document.getElementById('RANSACStopNInliers');
            const stopScore = document.getElementById('RANSACStopScore');
            const stopProbability = document.getElementById('RANSACStopProbability');
            const loss = document.getElementById('RANSACLoss');
            if (minSamples && minSamples.value) hyperparameters['min_samples'] = parseFloat(minSamples.value);
            if (residualThreshold && residualThreshold.value) hyperparameters['residual_threshold'] = parseFloat(residualThreshold.value);
            if (stopNInliers && stopNInliers.value) hyperparameters['stop_n_inliers'] = parseInt(stopNInliers.value);
            if (stopScore && stopScore.value) hyperparameters['stop_score'] = parseFloat(stopScore.value);
            if (stopProbability) hyperparameters['stop_probability'] = parseFloat(stopProbability.value);
            if (loss) hyperparameters['loss'] = loss.value;
        }
    }
    else if (selectedModel === "TheilSen") {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqTheilSenSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const fitIntercept = document.getElementById('TheilSenFitIntercept');
            const maxSubpopulation = document.getElementById('TheilSenMaxSubpopulation');
            const nSubsamples = document.getElementById('TheilSenNSubsamples');
            const maxIter = document.getElementById('TheilSenMaxIter');
            const tol = document.getElementById('TheilSenTol');
            const nJobs = document.getElementById('TheilSenNJobs');
            const verbose = document.getElementById('TheilSenVerbose');
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (maxSubpopulation) hyperparameters['max_subpopulation'] = parseInt(maxSubpopulation.value);
            if (nSubsamples && nSubsamples.value) hyperparameters['n_subsamples'] = parseInt(nSubsamples.value);
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
            if (verbose) hyperparameters['verbose'] = verbose.value === 'true';
        }
    }
    else if (selectedModel === "RadiusNeighbors") {
        const radius = isAdvancedPage ? document.getElementById('advancedRadiusNeighborsRadius') : null;
        if (radius) hyperparameters['radius'] = parseFloat(radius.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqRadiusNeighborsSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const weights = document.getElementById('RadiusNeighborsWeights');
            const algorithm = document.getElementById('RadiusNeighborsAlgorithm');
            const leafSize = document.getElementById('RadiusNeighborsLeafSize');
            const p = document.getElementById('RadiusNeighborsP');
            const metric = document.getElementById('RadiusNeighborsMetric');
            const nJobs = document.getElementById('RadiusNeighborsNJobs');
            if (weights) hyperparameters['weights'] = weights.value;
            if (algorithm) hyperparameters['algorithm'] = algorithm.value;
            if (leafSize) hyperparameters['leaf_size'] = parseInt(leafSize.value);
            if (p) hyperparameters['p'] = parseFloat(p.value);
            if (metric) hyperparameters['metric'] = metric.value;
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
        }
    }
    else if (selectedModel === "OMP") {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqOMPSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const nNonzeroCoefs = document.getElementById('OMPNNonzeroCoefs');
            const tol = document.getElementById('OMPTol');
            const fitIntercept = document.getElementById('OMPFitIntercept');
            const precompute = document.getElementById('OMPPrecompute');
            if (nNonzeroCoefs && nNonzeroCoefs.value) hyperparameters['n_nonzero_coefs'] = parseInt(nNonzeroCoefs.value);
            if (tol && tol.value) hyperparameters['tol'] = parseFloat(tol.value);
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (precompute) hyperparameters['precompute'] = precompute.value;
        }
    }
    else if (selectedModel === "LARS") {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqLARSSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const fitIntercept = document.getElementById('LARSFitIntercept');
            const verbose = document.getElementById('LARSVerbose');
            const precompute = document.getElementById('LARSPrecompute');
            const nNonzeroCoefs = document.getElementById('LARSNNonzeroCoefs');
            const eps = document.getElementById('LARSEps');
            const copyX = document.getElementById('LARSCopyX');
            const fitPath = document.getElementById('LARSFitPath');
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (verbose) hyperparameters['verbose'] = verbose.value === 'true';
            if (precompute) hyperparameters['precompute'] = precompute.value;
            if (nNonzeroCoefs) hyperparameters['n_nonzero_coefs'] = parseInt(nNonzeroCoefs.value);
            if (eps && eps.value) hyperparameters['eps'] = parseFloat(eps.value);
            if (copyX) hyperparameters['copy_X'] = copyX.value === 'true';
            if (fitPath) hyperparameters['fit_path'] = fitPath.value === 'true';
        }
    }
    else if (selectedModel === "LARSCV") {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqLARSCVSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const fitIntercept = document.getElementById('LARSCVFitIntercept');
            const verbose = document.getElementById('LARSCVVerbose');
            const maxIter = document.getElementById('LARSCVMaxIter');
            const precompute = document.getElementById('LARSCVPrecompute');
            const maxNAlphas = document.getElementById('LARSCVMaxNAlphas');
            const nJobs = document.getElementById('LARSCVNJobs');
            const eps = document.getElementById('LARSCVEps');
            const copyX = document.getElementById('LARSCVCopyX');
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (verbose) hyperparameters['verbose'] = verbose.value === 'true';
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (precompute) hyperparameters['precompute'] = precompute.value;
            if (maxNAlphas) hyperparameters['max_n_alphas'] = parseInt(maxNAlphas.value);
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
            if (eps && eps.value) hyperparameters['eps'] = parseFloat(eps.value);
            if (copyX) hyperparameters['copy_X'] = copyX.value === 'true';
        }
    }
    else if (selectedModel === "LassoCV") {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqLassoCVSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const eps = document.getElementById('LassoCVEps');
            const nAlphas = document.getElementById('LassoCVNAlphas');
            const fitIntercept = document.getElementById('LassoCVFitIntercept');
            const precompute = document.getElementById('LassoCVPrecompute');
            const maxIter = document.getElementById('LassoCVMaxIter');
            const tol = document.getElementById('LassoCVTol');
            const copyX = document.getElementById('LassoCVCopyX');
            const verbose = document.getElementById('LassoCVVerbose');
            const nJobs = document.getElementById('LassoCVNJobs');
            const positive = document.getElementById('LassoCVPositive');
            const selection = document.getElementById('LassoCVSelection');
            if (eps) hyperparameters['eps'] = parseFloat(eps.value);
            if (nAlphas) hyperparameters['n_alphas'] = parseInt(nAlphas.value);
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (precompute) hyperparameters['precompute'] = precompute.value;
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (copyX) hyperparameters['copy_X'] = copyX.value === 'true';
            if (verbose) hyperparameters['verbose'] = verbose.value === 'true';
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
            if (positive) hyperparameters['positive'] = positive.value === 'true';
            if (selection) hyperparameters['selection'] = selection.value;
        }
    }
    else if (selectedModel === "ElasticNetCV") {
        const l1Ratio = isAdvancedPage ? document.getElementById('advancedElasticNetCVL1Ratio') : null;
        if (l1Ratio) hyperparameters['l1_ratio'] = parseFloat(l1Ratio.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqElasticNetCVSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const eps = document.getElementById('ElasticNetCVEps');
            const nAlphas = document.getElementById('ElasticNetCVNAlphas');
            const fitIntercept = document.getElementById('ElasticNetCVFitIntercept');
            const precompute = document.getElementById('ElasticNetCVPrecompute');
            const maxIter = document.getElementById('ElasticNetCVMaxIter');
            const tol = document.getElementById('ElasticNetCVTol');
            const copyX = document.getElementById('ElasticNetCVCopyX');
            const verbose = document.getElementById('ElasticNetCVVerbose');
            const nJobs = document.getElementById('ElasticNetCVNJobs');
            const positive = document.getElementById('ElasticNetCVPositive');
            const selection = document.getElementById('ElasticNetCVSelection');
            if (eps) hyperparameters['eps'] = parseFloat(eps.value);
            if (nAlphas) hyperparameters['n_alphas'] = parseInt(nAlphas.value);
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (precompute) hyperparameters['precompute'] = precompute.value;
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (copyX) hyperparameters['copy_X'] = copyX.value === 'true';
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
            if (positive) hyperparameters['positive'] = positive.value === 'true';
            if (selection) hyperparameters['selection'] = selection.value;
        }
    }
    else if (selectedModel === "RidgeCV") {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqRidgeCVSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const alphas = document.getElementById('RidgeCVAlphas');
            const fitIntercept = document.getElementById('RidgeCVFitIntercept');
            const scoring = document.getElementById('RidgeCVScoring');
            const gcvMode = document.getElementById('RidgeCVGCVMode');
            const storeCVResults = document.getElementById('RidgeCVStoreCVResults');
            const alphaPerTarget = document.getElementById('RidgeCVAlphaPerTarget');
            if (alphas && alphas.value) {
                // Parse comma-separated values
                try {
                    hyperparameters['alphas'] = alphas.value.split(',').map(v => parseFloat(v.trim()));
                } catch (e) {
                    hyperparameters['alphas'] = alphas.value;
                }
            }
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (scoring && scoring.value) hyperparameters['scoring'] = scoring.value;
            if (gcvMode) hyperparameters['gcv_mode'] = gcvMode.value;
            if (storeCVResults) hyperparameters['store_cv_results'] = storeCVResults.value === 'true';
            if (alphaPerTarget) hyperparameters['alpha_per_target'] = alphaPerTarget.value === 'true';
        }
    }
    
    // Additional classification models hyperparameter collection
    else if (selectedModel === 'AdaBoost_classifier') {
        const nEstimators = isAdvancedPage ? document.getElementById('advancedAdaBoostClassifierNEstimators') : null;
        const learningRate = isAdvancedPage ? document.getElementById('advancedAdaBoostClassifierLearningRate') : null;
        if (nEstimators) hyperparameters['n_estimators'] = parseInt(nEstimators.value);
        if (learningRate) hyperparameters['learning_rate'] = parseFloat(learningRate.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqAdaBoostClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            // No additional hyperparameters for AdaBoostClassifier
        }
    }
    else if (selectedModel === 'Bagging_classifier') {
        const nEstimators = isAdvancedPage ? document.getElementById('advancedBaggingClassifierNEstimators') : null;
        if (nEstimators) hyperparameters['n_estimators'] = parseInt(nEstimators.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqBaggingClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const maxSamples = document.getElementById('BaggingClassifierMaxSamples');
            const maxFeatures = document.getElementById('BaggingClassifierMaxFeatures');
            const bootstrap = document.getElementById('BaggingClassifierBootstrap');
            const bootstrapFeatures = document.getElementById('BaggingClassifierBootstrapFeatures');
            const oobScore = document.getElementById('BaggingClassifierOobScore');
            const warmStart = document.getElementById('BaggingClassifierWarmStart');
            const nJobs = document.getElementById('BaggingClassifierNJobs');
            const verbose = document.getElementById('BaggingClassifierVerbose');
            if (maxSamples) hyperparameters['max_samples'] = maxSamples.value;
            if (maxFeatures) hyperparameters['max_features'] = maxFeatures.value;
            if (bootstrap) hyperparameters['bootstrap'] = bootstrap.value === 'true';
            if (bootstrapFeatures) hyperparameters['bootstrap_features'] = bootstrapFeatures.value === 'true';
            if (oobScore) hyperparameters['oob_score'] = oobScore.value === 'true';
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
        }
    }
    else if (selectedModel === 'DecisionTree_classifier') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqDecisionTreeClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const criterion = document.getElementById('DecisionTreeClassifierCriterion');
            const splitter = document.getElementById('DecisionTreeClassifierSplitter');
            const maxDepth = document.getElementById('DecisionTreeClassifierMaxDepth');
            const minSamplesSplit = document.getElementById('DecisionTreeClassifierMinSamplesSplit');
            const minSamplesLeaf = document.getElementById('DecisionTreeClassifierMinSamplesLeaf');
            const minWeightFractionLeaf = document.getElementById('DecisionTreeClassifierMinWeightFractionLeaf');
            const maxFeatures = document.getElementById('DecisionTreeClassifierMaxFeatures');
            const maxLeafNodes = document.getElementById('DecisionTreeClassifierMaxLeafNodes');
            const minImpurityDecrease = document.getElementById('DecisionTreeClassifierMinImpurityDecrease');
            const classWeight = document.getElementById('DecisionTreeClassifierClassWeight');
            const ccpAlpha = document.getElementById('DecisionTreeClassifierCcpAlpha');
            if (criterion) hyperparameters['criterion'] = criterion.value;
            if (splitter) hyperparameters['splitter'] = splitter.value;
            if (maxDepth && maxDepth.value) hyperparameters['max_depth'] = parseInt(maxDepth.value);
            if (minSamplesSplit) hyperparameters['min_samples_split'] = parseFloat(minSamplesSplit.value);
            if (minSamplesLeaf) hyperparameters['min_samples_leaf'] = parseFloat(minSamplesLeaf.value);
            if (minWeightFractionLeaf) hyperparameters['min_weight_fraction_leaf'] = parseFloat(minWeightFractionLeaf.value);
            if (maxFeatures && maxFeatures.value) hyperparameters['max_features'] = maxFeatures.value;
            if (maxLeafNodes && maxLeafNodes.value) hyperparameters['max_leaf_nodes'] = parseInt(maxLeafNodes.value);
            if (minImpurityDecrease) hyperparameters['min_impurity_decrease'] = parseFloat(minImpurityDecrease.value);
            if (classWeight && classWeight.value) hyperparameters['class_weight'] = classWeight.value;
            if (ccpAlpha) hyperparameters['ccp_alpha'] = parseFloat(ccpAlpha.value);
        }
    }
    else if (selectedModel === 'GradientBoosting_classifier') {
        const nEstimators = isAdvancedPage ? document.getElementById('advancedGradientBoostingClassifierNEstimators') : null;
        const learningRate = isAdvancedPage ? document.getElementById('advancedGradientBoostingClassifierLearningRate') : null;
        if (nEstimators) hyperparameters['n_estimators'] = parseInt(nEstimators.value);
        if (learningRate) hyperparameters['learning_rate'] = parseFloat(learningRate.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqGradientBoostingClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const loss = document.getElementById('GradientBoostingClassifierLoss');
            const subsample = document.getElementById('GradientBoostingClassifierSubsample');
            const criterion = document.getElementById('GradientBoostingClassifierCriterion');
            const minSamplesSplit = document.getElementById('GradientBoostingClassifierMinSamplesSplit');
            const minSamplesLeaf = document.getElementById('GradientBoostingClassifierMinSamplesLeaf');
            const minWeightFractionLeaf = document.getElementById('GradientBoostingClassifierMinWeightFractionLeaf');
            const maxDepth = document.getElementById('GradientBoostingClassifierMaxDepth');
            const minImpurityDecrease = document.getElementById('GradientBoostingClassifierMinImpurityDecrease');
            const maxFeatures = document.getElementById('GradientBoostingClassifierMaxFeatures');
            const maxLeafNodes = document.getElementById('GradientBoostingClassifierMaxLeafNodes');
            const verbose = document.getElementById('GradientBoostingClassifierVerbose');
            const warmStart = document.getElementById('GradientBoostingClassifierWarmStart');
            const validationFraction = document.getElementById('GradientBoostingClassifierValidationFraction');
            const nIterNoChange = document.getElementById('GradientBoostingClassifierNIterNoChange');
            const tol = document.getElementById('GradientBoostingClassifierTol');
            if (loss) hyperparameters['loss'] = loss.value;
            if (subsample) hyperparameters['subsample'] = parseFloat(subsample.value);
            if (criterion) hyperparameters['criterion'] = criterion.value;
            if (minSamplesSplit) hyperparameters['min_samples_split'] = parseFloat(minSamplesSplit.value);
            if (minSamplesLeaf) hyperparameters['min_samples_leaf'] = parseFloat(minSamplesLeaf.value);
            if (minWeightFractionLeaf) hyperparameters['min_weight_fraction_leaf'] = parseFloat(minWeightFractionLeaf.value);
            if (maxDepth && maxDepth.value) hyperparameters['max_depth'] = parseInt(maxDepth.value);
            if (minImpurityDecrease) hyperparameters['min_impurity_decrease'] = parseFloat(minImpurityDecrease.value);
            if (maxFeatures && maxFeatures.value) hyperparameters['max_features'] = maxFeatures.value;
            if (maxLeafNodes && maxLeafNodes.value) hyperparameters['max_leaf_nodes'] = parseInt(maxLeafNodes.value);
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (validationFraction) hyperparameters['validation_fraction'] = parseFloat(validationFraction.value);
            if (nIterNoChange && nIterNoChange.value) hyperparameters['n_iter_no_change'] = parseInt(nIterNoChange.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
        }
    }
    else if (selectedModel === 'HistGradientBoosting_classifier') {
        const learningRate = isAdvancedPage ? document.getElementById('advancedHistGradientBoostingClassifierLearningRate') : null;
        const maxIter = isAdvancedPage ? document.getElementById('advancedHistGradientBoostingClassifierMaxIter') : null;
        const maxLeafNodes = isAdvancedPage ? document.getElementById('advancedHistGradientBoostingClassifierMaxLeafNodes') : null;
        if (learningRate) hyperparameters['learning_rate'] = parseFloat(learningRate.value);
        if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
        if (maxLeafNodes) hyperparameters['max_leaf_nodes'] = parseInt(maxLeafNodes.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqHistGradientBoostingClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const maxDepth = document.getElementById('HistGradientBoostingClassifierMaxDepth');
            const minSamplesLeaf = document.getElementById('HistGradientBoostingClassifierMinSamplesLeaf');
            const l2Regularization = document.getElementById('HistGradientBoostingClassifierL2Regularization');
            const maxBins = document.getElementById('HistGradientBoostingClassifierMaxBins');
            const warmStart = document.getElementById('HistGradientBoostingClassifierWarmStart');
            const earlyStopping = document.getElementById('HistGradientBoostingClassifierEarlyStopping');
            const scoring = document.getElementById('HistGradientBoostingClassifierScoring');
            const validationFraction = document.getElementById('HistGradientBoostingClassifierValidationFraction');
            const nIterNoChange = document.getElementById('HistGradientBoostingClassifierNIterNoChange');
            const tol = document.getElementById('HistGradientBoostingClassifierTol');
            const verbose = document.getElementById('HistGradientBoostingClassifierVerbose');
            if (maxDepth && maxDepth.value) hyperparameters['max_depth'] = parseInt(maxDepth.value);
            if (minSamplesLeaf) hyperparameters['min_samples_leaf'] = parseInt(minSamplesLeaf.value);
            if (l2Regularization) hyperparameters['l2_regularization'] = parseFloat(l2Regularization.value);
            if (maxBins) hyperparameters['max_bins'] = parseInt(maxBins.value);
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (earlyStopping) hyperparameters['early_stopping'] = earlyStopping.value;
            if (scoring) hyperparameters['scoring'] = scoring.value;
            if (validationFraction) hyperparameters['validation_fraction'] = parseFloat(validationFraction.value);
            if (nIterNoChange) hyperparameters['n_iter_no_change'] = parseInt(nIterNoChange.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
        }
    }
    else if (selectedModel === 'KNeighbors_classifier') {
        const nNeighbors = isAdvancedPage ? document.getElementById('advancedKNeighborsClassifierNNeighbors') : null;
        if (nNeighbors) hyperparameters['n_neighbors'] = parseInt(nNeighbors.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqKNeighborsClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const weights = document.getElementById('KNeighborsClassifierWeights');
            const algorithm = document.getElementById('KNeighborsClassifierAlgorithm');
            const leafSize = document.getElementById('KNeighborsClassifierLeafSize');
            const p = document.getElementById('KNeighborsClassifierP');
            const metric = document.getElementById('KNeighborsClassifierMetric');
            const nJobs = document.getElementById('KNeighborsClassifierNJobs');
            if (weights) hyperparameters['weights'] = weights.value;
            if (algorithm) hyperparameters['algorithm'] = algorithm.value;
            if (leafSize) hyperparameters['leaf_size'] = parseInt(leafSize.value);
            if (p) hyperparameters['p'] = parseFloat(p.value);
            if (metric) hyperparameters['metric'] = metric.value;
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
        }
    }
    else if (selectedModel === 'LDA_classifier') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqLDAClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const solver = document.getElementById('LDAClassifierSolver');
            const shrinkage = document.getElementById('LDAClassifierShrinkage');
            const priors = document.getElementById('LDAClassifierPriors');
            const nComponents = document.getElementById('LDAClassifierNComponents');
            const storeCovariance = document.getElementById('LDAClassifierStoreCovariance');
            const tol = document.getElementById('LDAClassifierTol');
            if (solver) hyperparameters['solver'] = solver.value;
            if (shrinkage && shrinkage.value) hyperparameters['shrinkage'] = parseFloat(shrinkage.value);
            if (priors && priors.value) hyperparameters['priors'] = priors.value;
            if (nComponents && nComponents.value) hyperparameters['n_components'] = parseInt(nComponents.value);
            if (storeCovariance) hyperparameters['store_covariance'] = storeCovariance.value === 'true';
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
        }
    }
    else if (selectedModel === 'LinearSVC_classifier') {
        const c = isAdvancedPage ? document.getElementById('advancedLinearSVCC') : null;
        if (c) hyperparameters['C'] = parseFloat(c.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqLinearSVCSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const loss = document.getElementById('LinearSVCLoss');
            const penalty = document.getElementById('LinearSVCPenalty');
            const dual = document.getElementById('LinearSVCDual');
            const tol = document.getElementById('LinearSVCTol');
            const multiClass = document.getElementById('LinearSVCMultiClass');
            const fitIntercept = document.getElementById('LinearSVCFitIntercept');
            const interceptScaling = document.getElementById('LinearSVCInterceptScaling');
            const maxIter = document.getElementById('LinearSVCMaxIter');
            const classWeight = document.getElementById('LinearSVCClassWeight');
            const verbose = document.getElementById('LinearSVCVerbose');
            if (loss) hyperparameters['loss'] = loss.value;
            if (penalty) hyperparameters['penalty'] = penalty.value;
            if (dual) hyperparameters['dual'] = dual.value === 'auto' ? 'auto' : dual.value === 'true';
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (multiClass) hyperparameters['multi_class'] = multiClass.value;
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (interceptScaling) hyperparameters['intercept_scaling'] = parseFloat(interceptScaling.value);
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (classWeight && classWeight.value) hyperparameters['class_weight'] = classWeight.value;
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
        }
    }
    else if (selectedModel === 'NuSVC_classifier') {
        const nu = isAdvancedPage ? document.getElementById('advancedNuSVCNu') : null;
        const kernel = isAdvancedPage ? document.getElementById('advancedNuSVCKernel') : null;
        if (nu) hyperparameters['nu'] = parseFloat(nu.value);
        if (kernel) hyperparameters['kernel'] = kernel.value;
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqNuSVCSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const degree = document.getElementById('NuSVCDegree');
            const gamma = document.getElementById('NuSVCGamma');
            const coef0 = document.getElementById('NuSVCCoef0');
            const shrinking = document.getElementById('NuSVCShrinking');
            const tol = document.getElementById('NuSVCTol');
            const cacheSize = document.getElementById('NuSVCCacheSize');
            const verbose = document.getElementById('NuSVCVerbose');
            const maxIter = document.getElementById('NuSVCMaxIter');
            const classWeight = document.getElementById('NuSVCClassWeight');
            const decisionFunctionShape = document.getElementById('NuSVCDecisionFunctionShape');
            const breakTies = document.getElementById('NuSVCBreakTies');
            if (degree) hyperparameters['degree'] = parseInt(degree.value);
            if (gamma) hyperparameters['gamma'] = gamma.value;
            if (coef0) hyperparameters['coef0'] = parseFloat(coef0.value);
            if (shrinking) hyperparameters['shrinking'] = shrinking.value === 'true';
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (cacheSize) hyperparameters['cache_size'] = parseFloat(cacheSize.value);
            if (verbose) hyperparameters['verbose'] = verbose.value === 'true';
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (classWeight && classWeight.value) hyperparameters['class_weight'] = classWeight.value;
            if (decisionFunctionShape) hyperparameters['decision_function_shape'] = decisionFunctionShape.value;
            if (breakTies) hyperparameters['break_ties'] = breakTies.value === 'true';
        }
    }
    else if (selectedModel === 'PassiveAggressive_classifier') {
        const c = isAdvancedPage ? document.getElementById('advancedPassiveAggressiveClassifierC') : null;
        if (c) hyperparameters['C'] = parseFloat(c.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqPassiveAggressiveClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const fitIntercept = document.getElementById('PassiveAggressiveClassifierFitIntercept');
            const maxIter = document.getElementById('PassiveAggressiveClassifierMaxIter');
            const tol = document.getElementById('PassiveAggressiveClassifierTol');
            const shuffle = document.getElementById('PassiveAggressiveClassifierShuffle');
            const verbose = document.getElementById('PassiveAggressiveClassifierVerbose');
            const loss = document.getElementById('PassiveAggressiveClassifierLoss');
            const warmStart = document.getElementById('PassiveAggressiveClassifierWarmStart');
            const classWeight = document.getElementById('PassiveAggressiveClassifierClassWeight');
            const nJobs = document.getElementById('PassiveAggressiveClassifierNJobs');
            const average = document.getElementById('PassiveAggressiveClassifierAverage');
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (shuffle) hyperparameters['shuffle'] = shuffle.value === 'true';
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
            if (loss) hyperparameters['loss'] = loss.value;
            if (warmStart) hyperparameters['warm_start'] = warmStart.value === 'true';
            if (classWeight && classWeight.value) hyperparameters['class_weight'] = classWeight.value;
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
            if (average) hyperparameters['average'] = average.value === 'true';
        }
    }
    else if (selectedModel === 'QDA_classifier') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqQDAClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const priors = document.getElementById('QDAClassifierPriors');
            const regParam = document.getElementById('QDAClassifierRegParam');
            const storeCovariance = document.getElementById('QDAClassifierStoreCovariance');
            const tol = document.getElementById('QDAClassifierTol');
            if (priors && priors.value) hyperparameters['priors'] = priors.value;
            if (regParam) hyperparameters['reg_param'] = parseFloat(regParam.value);
            if (storeCovariance) hyperparameters['store_covariance'] = storeCovariance.value === 'true';
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
        }
    }
    else if (selectedModel === 'Ridge_classifier') {
        const alpha = isAdvancedPage ? document.getElementById('advancedRidgeClassifierAlpha') : null;
        if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqRidgeClassifierSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const fitIntercept = document.getElementById('RidgeClassifierFitIntercept');
            const copyX = document.getElementById('RidgeClassifierCopyX');
            const maxIter = document.getElementById('RidgeClassifierMaxIter');
            const tol = document.getElementById('RidgeClassifierTol');
            const classWeight = document.getElementById('RidgeClassifierClassWeight');
            const solver = document.getElementById('RidgeClassifierSolver');
            const positive = document.getElementById('RidgeClassifierPositive');
            if (fitIntercept) hyperparameters['fit_intercept'] = fitIntercept.value === 'true';
            if (copyX) hyperparameters['copy_X'] = copyX.value === 'true';
            if (maxIter && maxIter.value) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (classWeight && classWeight.value) hyperparameters['class_weight'] = classWeight.value;
            if (solver) hyperparameters['solver'] = solver.value;
            if (positive) hyperparameters['positive'] = positive.value === 'true';
        }
    }
    else if (selectedModel === 'BernoulliNB_classifier') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqBernoulliNBSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const alpha = document.getElementById('BernoulliNBAlpha');
            const fitPrior = document.getElementById('BernoulliNBFitPrior');
            const binarize = document.getElementById('BernoulliNBBinarize');
            if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
            if (fitPrior) hyperparameters['fit_prior'] = fitPrior.value === 'true';
            if (binarize && binarize.value) hyperparameters['binarize'] = parseFloat(binarize.value);
        }
    }
    else if (selectedModel === 'CategoricalNB_classifier') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqCategoricalNBSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const alpha = document.getElementById('CategoricalNBAlpha');
            const fitPrior = document.getElementById('CategoricalNBFitPrior');
            const minCategoryCount = document.getElementById('CategoricalNBMinCategoryCount');
            if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
            if (fitPrior) hyperparameters['fit_prior'] = fitPrior.value === 'true';
            if (minCategoryCount) hyperparameters['min_category_count'] = parseInt(minCategoryCount.value);
        }
    }
    else if (selectedModel === 'ComplementNB_classifier') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqComplementNBSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const alpha = document.getElementById('ComplementNBAlpha');
            const fitPrior = document.getElementById('ComplementNBFitPrior');
            const norm = document.getElementById('ComplementNBNorm');
            if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
            if (fitPrior) hyperparameters['fit_prior'] = fitPrior.value === 'true';
            if (norm) hyperparameters['norm'] = norm.value === 'true';
        }
    }
    else if (selectedModel === 'MultinomialNB_classifier') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqMultinomialNBSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const alpha = document.getElementById('MultinomialNBAlpha');
            const fitPrior = document.getElementById('MultinomialNBFitPrior');
            const classPrior = document.getElementById('MultinomialNBClassPrior');
            if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
            if (fitPrior) hyperparameters['fit_prior'] = fitPrior.value === 'true';
            if (classPrior && classPrior.value) hyperparameters['class_prior'] = classPrior.value;
        }
    }
    
    // Additional clustering models hyperparameter collection
    else if (selectedModel === 'affinity_propagation') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqAffinityPropagationSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const damping = document.getElementById('AffinityPropagationDamping');
            const maxIter = document.getElementById('AffinityPropagationMaxIter');
            const convergenceIter = document.getElementById('AffinityPropagationConvergenceIter');
            const copy = document.getElementById('AffinityPropagationCopy');
            const preference = document.getElementById('AffinityPropagationPreference');
            const verbose = document.getElementById('AffinityPropagationVerbose');
            if (damping) hyperparameters['damping'] = parseFloat(damping.value);
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (convergenceIter) hyperparameters['convergence_iter'] = parseInt(convergenceIter.value);
            if (copy) hyperparameters['copy'] = copy.value === 'true';
            if (preference && preference.value) hyperparameters['preference'] = parseFloat(preference.value);
            if (verbose) hyperparameters['verbose'] = verbose.value === 'true';
        }
    }
    else if (selectedModel === 'bisecting_kmeans') {
        const nClusters = isAdvancedPage ? document.getElementById('advancedBisectingKmeansNClusters') : null;
        if (nClusters) hyperparameters['n_clusters'] = parseInt(nClusters.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqBisectingKmeansSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const init = document.getElementById('BisectingKmeansInit');
            const nInit = document.getElementById('BisectingKmeansNInit');
            const maxIter = document.getElementById('BisectingKmeansMaxIter');
            const verbose = document.getElementById('BisectingKmeansVerbose');
            const tol = document.getElementById('BisectingKmeansTol');
            const copyX = document.getElementById('BisectingKmeansCopyX');
            const algorithm = document.getElementById('BisectingKmeansAlgorithm');
            const bisectingStrategy = document.getElementById('BisectingKmeansBisectingStrategy');
            if (init) hyperparameters['init'] = init.value;
            if (nInit) hyperparameters['n_init'] = parseInt(nInit.value);
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (copyX) hyperparameters['copy_x'] = copyX.value === 'true';
            if (algorithm) hyperparameters['algorithm'] = algorithm.value;
            if (bisectingStrategy) hyperparameters['bisecting_strategy'] = bisectingStrategy.value;
        }
    }
    else if (selectedModel === 'hdbscan') {
        const minClusterSize = isAdvancedPage ? document.getElementById('advancedHDBSCANMinClusterSize') : null;
        if (minClusterSize) hyperparameters['min_cluster_size'] = parseInt(minClusterSize.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqHDBSCANSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const minSamples = document.getElementById('HDBSCANMinSamples');
            const clusterSelectionEpsilon = document.getElementById('HDBSCANClusterSelectionEpsilon');
            const maxClusterSize = document.getElementById('HDBSCANMaxClusterSize');
            const metric = document.getElementById('HDBSCANMetric');
            const alpha = document.getElementById('HDBSCANAlpha');
            const algorithm = document.getElementById('HDBSCANAlgorithm');
            const leafSize = document.getElementById('HDBSCANLeafSize');
            const clusterSelectionMethod = document.getElementById('HDBSCANClusterSelectionMethod');
            const allowSingleCluster = document.getElementById('HDBSCANAllowSingleCluster');
            const copy = document.getElementById('HDBSCANCopy');
            const nJobs = document.getElementById('HDBSCANNJobs');
            if (minSamples && minSamples.value) hyperparameters['min_samples'] = parseInt(minSamples.value);
            if (clusterSelectionEpsilon) hyperparameters['cluster_selection_epsilon'] = parseFloat(clusterSelectionEpsilon.value);
            if (maxClusterSize && maxClusterSize.value) hyperparameters['max_cluster_size'] = parseInt(maxClusterSize.value);
            if (metric) hyperparameters['metric'] = metric.value;
            if (alpha) hyperparameters['alpha'] = parseFloat(alpha.value);
            if (algorithm) hyperparameters['algorithm'] = algorithm.value;
            if (leafSize) hyperparameters['leaf_size'] = parseInt(leafSize.value);
            if (clusterSelectionMethod) hyperparameters['cluster_selection_method'] = clusterSelectionMethod.value;
            if (allowSingleCluster) hyperparameters['allow_single_cluster'] = allowSingleCluster.value === 'true';
            if (copy) hyperparameters['copy'] = copy.value === 'true';
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
        }
    }
    else if (selectedModel === 'meanshift') {
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqMeanshiftSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const bandwidth = document.getElementById('MeanshiftBandwidth');
            const seeds = document.getElementById('MeanshiftSeeds');
            const binSeeding = document.getElementById('MeanshiftBinSeeding');
            const minBinFreq = document.getElementById('MeanshiftMinBinFreq');
            const clusterAll = document.getElementById('MeanshiftClusterAll');
            const nJobs = document.getElementById('MeanshiftNJobs');
            const maxIter = document.getElementById('MeanshiftMaxIter');
            if (bandwidth && bandwidth.value) hyperparameters['bandwidth'] = parseFloat(bandwidth.value);
            if (seeds && seeds.value) hyperparameters['seeds'] = seeds.value;
            if (binSeeding) hyperparameters['bin_seeding'] = binSeeding.value === 'true';
            if (minBinFreq) hyperparameters['min_bin_freq'] = parseInt(minBinFreq.value);
            if (clusterAll) hyperparameters['cluster_all'] = clusterAll.value === 'true';
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
        }
    }
    else if (selectedModel === 'minibatch_kmeans') {
        const nClusters = isAdvancedPage ? document.getElementById('advancedMinibatchKmeansNClusters') : null;
        if (nClusters) hyperparameters['n_clusters'] = parseInt(nClusters.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqMinibatchKmeansSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const init = document.getElementById('MinibatchKmeansInit');
            const maxIter = document.getElementById('MinibatchKmeansMaxIter');
            const batchSize = document.getElementById('MinibatchKmeansBatchSize');
            const verbose = document.getElementById('MinibatchKmeansVerbose');
            const tol = document.getElementById('MinibatchKmeansTol');
            const maxNoImprovement = document.getElementById('MinibatchKmeansMaxNoImprovement');
            const nInit = document.getElementById('MinibatchKmeansNInit');
            const reassignmentRatio = document.getElementById('MinibatchKmeansReassignmentRatio');
            if (init) hyperparameters['init'] = init.value;
            if (maxIter) hyperparameters['max_iter'] = parseInt(maxIter.value);
            if (batchSize) hyperparameters['batch_size'] = parseInt(batchSize.value);
            if (verbose) hyperparameters['verbose'] = parseInt(verbose.value);
            if (tol) hyperparameters['tol'] = parseFloat(tol.value);
            if (maxNoImprovement) hyperparameters['max_no_improvement'] = parseInt(maxNoImprovement.value);
            if (nInit) hyperparameters['n_init'] = nInit.value.trim() === 'auto' ? 'auto' : parseInt(nInit.value);
            if (reassignmentRatio) hyperparameters['reassignment_ratio'] = parseFloat(reassignmentRatio.value);
        }
    }
    else if (selectedModel === 'optics') {
        const minSamples = isAdvancedPage ? document.getElementById('advancedOPTICSMinSamples') : null;
        if (minSamples) hyperparameters['min_samples'] = parseInt(minSamples.value);
        
        const nonreqSlider = isAdvancedPage 
            ? document.getElementById('advancedNonreqOPTICSSlider')
            : null;
        if (nonreqSlider && nonreqSlider.checked) {
            nonreq = true;
            const maxEps = document.getElementById('OPTICSMaxEps');
            const metric = document.getElementById('OPTICSMetric');
            const p = document.getElementById('OPTICSP');
            const clusterMethod = document.getElementById('OPTICSClusterMethod');
            const eps = document.getElementById('OPTICSEps');
            const xi = document.getElementById('OPTICSXi');
            const predecessorCorrection = document.getElementById('OPTICSPredecessorCorrection');
            const minClusterSize = document.getElementById('OPTICSMinClusterSize');
            const algorithm = document.getElementById('OPTICSAlgorithm');
            const leafSize = document.getElementById('OPTICSLeafSize');
            const nJobs = document.getElementById('OPTICSNJobs');
            if (maxEps && maxEps.value) hyperparameters['max_eps'] = parseFloat(maxEps.value);
            if (metric) hyperparameters['metric'] = metric.value;
            if (p) hyperparameters['p'] = parseFloat(p.value);
            if (clusterMethod) hyperparameters['cluster_method'] = clusterMethod.value;
            if (eps && eps.value) hyperparameters['eps'] = parseFloat(eps.value);
            if (xi) hyperparameters['xi'] = parseFloat(xi.value);
            if (predecessorCorrection) hyperparameters['predecessor_correction'] = predecessorCorrection.value === 'true';
            if (minClusterSize && minClusterSize.value) hyperparameters['min_cluster_size'] = parseInt(minClusterSize.value);
            if (algorithm) hyperparameters['algorithm'] = algorithm.value;
            if (leafSize) hyperparameters['leaf_size'] = parseInt(leafSize.value);
            if (nJobs && nJobs.value) hyperparameters['n_jobs'] = parseInt(nJobs.value);
        }
    }


    
    //getting the units if user selected
    let _unitMessageStr = ''
    let unitStr = ''
    if (units) {
        let newUnits = units.replace("u*", "\u00B5")
        _unitMessageStr = `with ${newUnits} units`
        unitStr = `${newUnits}`
    }

    // An AutoML run starts from the default settings of the model. The page shows no settings
    // in this mode, and values typed on the Advanced form reached the run unseen.
    if (currentMode === 'automl') {
        hyperparameters = {}
        nonreq = false
    }

    // Extract hyperparameter search parameters based on current mode
    // Note: currentMode is already declared at the start of this event listener (line 3419)
    let hyperparameterSearch = 'none';
    let searchCVFolds = 5;
    let searchNIter = 50;
    let featureSelectionMethod = 'none';
    let featureSelectionK = '';
    let outlierMethod = 'none';
    let outlierAction = 'remove';
    
    if (currentMode === 'automl') {
        // AutoML mode: set automatic defaults based on intensity level
        // Quick and Long use the settings listed below.
        const intensitySelect = document.getElementById('automlIntensity');
        const intensity = intensitySelect ? intensitySelect.value : 'medium';
        outlierMethod = automlOutlierMethod();
        outlierAction = 'remove';
        
        if (intensity === 'quick') {
            // Quick: no feature selection; randomized search, 3 folds, 20 candidates
            featureSelectionMethod = 'none';
            featureSelectionK = '';
            hyperparameterSearch = 'randomized';
            searchCVFolds = 3;
            searchNIter = 20;
        } else if (intensity === 'long') {
            // Long: RFE to 10 features; grid search, 10 folds
            featureSelectionMethod = 'RFE';
            featureSelectionK = '10';
            hyperparameterSearch = 'grid';
            searchCVFolds = 10;
            searchNIter = 100;
        } else {
            // Medium: RFE to 10 features; randomized search, 5 folds, 50 candidates
            featureSelectionMethod = 'RFE';
            featureSelectionK = '10';
            hyperparameterSearch = 'randomized';
            searchCVFolds = 5;
            searchNIter = 50;
        }
    } else if (currentMode === 'advanced') {
        // Advanced mode: get from form
        hyperparameterSearch = getCachedElement('hyperparameterSearch')?.value || 'none';
        searchCVFolds = getCachedElement('searchCVFolds')?.value || 5;
        searchNIter = getCachedElement('searchNIter')?.value || 50;
        featureSelectionMethod = getCachedElement('featureSelectionMethod')?.value || 'none';
        featureSelectionK = getCachedElement('featureSelectionK')?.value || '';
        outlierMethod = getCachedElement('outlierMethod')?.value || 'none';
        outlierAction = getCachedElement('outlierAction')?.value || 'remove';
    }
    // Simple mode: all remain 'none' (defaults above)
    // Clustering has no target. A choice made before for another kind of model is off the page, so it stays out of the run.
    if (selectedOutputType === 'Cluster') {
        hyperparameterSearch = 'none';
        featureSelectionMethod = 'none';
    }
    if (!['SelectKBest', 'RFE'].includes(featureSelectionMethod)) featureSelectionK = '';
    
    // Split method and column are Advanced-mode controls. The column is a
    // column letter, converted to a 0-based index like stratifyColumn; the server
    // resolves the name.
    let splitMethod = 'random';
    let splitColumn = '';
    let allowUnsafe = false;
    let allowUnsafeReason = '';
    if (currentMode === 'advanced') {
        const splitMethodEl = document.getElementById('advancedSplitMethod');
        const splitColumnEl = document.getElementById('advancedSplitColumn');
        splitMethod = splitMethodEl ? splitMethodEl.value : 'random';
        const splitLetter = splitColumnEl ? splitColumnEl.value.trim() : '';
        splitColumn = splitLetter !== '' ? columnToIndex(splitLetter.toUpperCase()) : '';
        // The Group Column of the Train/Test Split card applies when Advanced keeps the random split.
        if (splitMethod === 'random') {
            const group = readGroupSplitColumn();
            if (group !== '') {
                splitMethod = 'group';
                splitColumn = group;
            }
        }
        const allowUnsafeEl = document.getElementById('advancedAllowUnsafe');
        allowUnsafe = allowUnsafeEl ? allowUnsafeEl.value === 'yes' : false;
        const reasonEl = document.getElementById('advancedAllowUnsafeReason');
        allowUnsafeReason = reasonEl ? reasonEl.value.trim() : '';
    } else {
        // Simple and AutoML have no split controls of their own. The Group Column applies.
        const group = readGroupSplitColumn();
        if (group !== '') {
            splitMethod = 'group';
            splitColumn = group;
        } else if (window.pastValuesTimeColumn !== null && window.pastValuesTimeColumn !== undefined) {
            // A table with past-value columns is tested on its latest rows. A random
            // test row would have a close copy, the reading next to it, in the training rows.
            splitMethod = 'time';
            splitColumn = window.pastValuesTimeColumn;
        }
    }

    //sending all the data to the backend
    const requestData = {
        filename: uploadedFileName,
        indicators: indicatorCols,
        predictors: predictorCols,
        models: selectedModel,
        taskType: selectedOutputType,
        scaler: scaler.value,
        targetTransform: (document.getElementById('targetTransform') || {}).value || 'none',
        hyperparameters: hyperparameters,
        nonreq: nonreq,
        estimatorParams: currentMode === 'advanced' ? estimatorFieldValues(selectedModel) : {},
        units: unitStr,
        sigfig: parseInt(sigfig),
        stratifyColumn: stratifyColumnNumber,
        splitMethod: splitMethod,
        splitColumn: splitColumn,
        scoreByColumn: readColumnLetter('scoreByColumn'),
        learningCurve: !!(document.getElementById('learningCurve') || {}).checked,
        allowUnsafe: allowUnsafe,
        allowUnsafeReason: allowUnsafeReason,
        stratifyBool: stratifyBool,
        seedValue: parseInt(seedValue),
        testSize: parseFloat(testSize),
        dropMissing: dropMissing,
        imputeStrategy: imputeStrategy,
        dropZero: dropZero,
        zeroHandle: zeroHandle,
        numberCodes: numberCodesChoice(),
        quantileBinDict: quantileBinDict,
        useTransformer: useTransformer,
        transformerCols: transformerCols,
        crossValidationType: crossValidationType,
        crossValidationFolds: parseInt(crossValidationFolds),
        hyperparameterSearch: hyperparameterSearch,
        searchCVFolds: parseInt(searchCVFolds),
        searchNIter: parseInt(searchNIter),
        featureSelectionMethod: featureSelectionMethod,
        featureSelectionK: featureSelectionK ? parseInt(featureSelectionK) : null,
        featureSelectionTargets: selectionTargetsChoice(currentMode),
        outlierMethod: outlierMethod,
        outlierAction: outlierAction,
        modelingMode: currentMode,
    };

    // Set up progress tracking (variables are now global)
    
    // Function to start progress tracking via SSE
    function startProgressTracking(sessionId) {
        let loadingDiv;
        if (currentMode === 'advanced') {
            loadingDiv = getAdvancedLoadingDiv();
        } else if (currentMode === 'automl') {
            loadingDiv = document.getElementById('automlLoading');
        } else {
            loadingDiv = getCachedElement('loading');
        }
        if (!loadingDiv) return;
        
        // Show stop button
        let stopButton;
        if (currentMode === 'automl') {
            stopButton = document.getElementById('stopAutomlButton');
        } else if (currentMode === 'advanced') {
            stopButton = document.getElementById('stopAdvancedButton');
        } else {
            stopButton = document.getElementById('stopSimpleButton');
        }
        if (stopButton) stopButton.style.display = 'inline-block';
        
        openProgressStream(sessionId, 0);
    }

const SLOT_ASK_MS = 3000;

/** A run was refused because a stopped run had not ended. When it has ended, say so.
    The page stops asking when another message replaces this one. */
function replaceErrorWhenASlotIsFree(errorDiv) {
    const shown = errorDiv.textContent;
    const ask = async () => {
        if (errorDiv.textContent !== shown || !shown) return;
        const answer = await fetch('/run-slot').then((r) => r.json()).catch(() => ({}));
        if (errorDiv.textContent !== shown) return;
        if (!answer.free) {
            setTimeout(ask, SLOT_ASK_MS);
            return;
        }
        errorDiv.innerHTML = '<p class="slot-free">The stopped run has ended, and a new run can start now.</p>';
    };
    setTimeout(ask, SLOT_ASK_MS);
}

    // The server ends a progress stream after a time limit, and the run goes on. A
    // connection can also drop for a moment. The page connects again and gives up only
    // after this many failures in a row with no message between them.
    const PROGRESS_RECONNECT_TRIES = 8;
    const PROGRESS_RECONNECT_WAIT_MS = 2000;

    function openProgressStream(sessionId, failures) {
        let failed = failures;
        const eventSource = new EventSource(`/progress/${sessionId}`);
        progressEventSource = eventSource;
        syncRunLock();
        
        eventSource.onmessage = function(event) {
            failed = 0;
            try {
                const progress = JSON.parse(event.data);

                // A run that was stopped, from this page or by Restart, ends here.
                if (progress.cancelled || (progress.type === 'result' && progress.data && progress.data.cancelled)) {
                    showRunStopped();
                    return;
                }
                
                // Handle result message - process the result data
                if (progress.type === 'result' && progress.data) {
                    console.log('Received result via SSE:', progress.data);
                    // Process result when training completes
                    if (processResultData) {
                        // processResultData callback will handle closing the event source
                        processResultData(progress.data);
                        return; // Exit early - callback handles cleanup
                    } else {
                        console.error('processResultData function not set');
                        // Fallback: process directly (with empty defaults for variables)
                        // Try to get unitStr from DOM if available
                        const unitNameElement = getCachedElement('unitName');
                        let fallbackUnitStr = '';
                        if (unitNameElement && unitNameElement.value) {
                            let newUnits = unitNameElement.value.replace("u*", "\u00B5");
                            fallbackUnitStr = `${newUnits}`;
                        }
                        processModelResult(progress.data, fallbackUnitStr, progress.data.predictors || [], run);
                        // Only close event source in fallback case (callback not set)
                        eventSource.close();
                        progressEventSource = null;
                        syncRunLock();
                        let loadingDiv;
                        if (currentMode === 'advanced') {
                            loadingDiv = getAdvancedLoadingDiv();
                        } else if (currentMode === 'automl') {
                            loadingDiv = document.getElementById('automlLoading');
                        } else {
                            loadingDiv = getCachedElement('loading');
                        }
                        if (loadingDiv) {
                            loadingDiv.classList.add('hidden');
                            loadingDiv.innerHTML = ``;
                        }
                        
                        // Re-enable appropriate button and hide stop button
                        let stopButton;
                        if (currentMode === 'automl') {
                            const automlButton = document.getElementById('automlSubmitButton');
                            if (automlButton) {
                                automlButton.disabled = false;
                                automlButton.textContent = 'Run AutoML';
                            }
                            stopButton = document.getElementById('stopAutomlButton');
                        } else if (currentMode === 'advanced') {
                            const advancedButton = getAdvancedRunSubmitButton();
                            if (advancedButton) advancedButton.disabled = false;
                            stopButton = document.getElementById('stopAdvancedButton');
                        } else {
                            const processButton = getCachedElement('processButton');
                            if (processButton) processButton.disabled = false;
                            stopButton = document.getElementById('stopSimpleButton');
                        }
                        if (stopButton) stopButton.style.display = 'none';
                        return;
                    }
                }
                
                // Handle error
                if (progress.error) {
                    console.error('Progress error:', progress.error);
                    const errorDiv = getCachedElement('errorDiv');
                    if (errorDiv) {
                        showError(errorDiv, `Error: ${progress.error}`);
                    }
                    
                    // Re-enable appropriate button on error
                    let stopButton;
                    if (currentMode === 'automl') {
                        const automlButton = document.getElementById('automlSubmitButton');
                        if (automlButton) {
                            automlButton.disabled = false;
                            automlButton.textContent = 'Run AutoML';
                        }
                        stopButton = document.getElementById('stopAutomlButton');
                    } else if (currentMode === 'advanced') {
                        const advancedButton = getAdvancedRunSubmitButton();
                        if (advancedButton) advancedButton.disabled = false;
                        stopButton = document.getElementById('stopAdvancedButton');
                    } else {
                        const processButton = getCachedElement('processButton');
                        if (processButton) processButton.disabled = false;
                        stopButton = document.getElementById('stopSimpleButton');
                    }
                    if (stopButton) stopButton.style.display = 'none';
                    
                    // Hide the loading indicator of the mode that ran.
                    let failedLoadingDiv;
                    if (currentMode === 'advanced') {
                        failedLoadingDiv = getAdvancedLoadingDiv();
                    } else if (currentMode === 'automl') {
                        failedLoadingDiv = document.getElementById('automlLoading');
                    } else {
                        failedLoadingDiv = getCachedElement('loading');
                    }
                    if (failedLoadingDiv) {
                        failedLoadingDiv.classList.add('hidden');
                        failedLoadingDiv.innerHTML = ``;
                    }
                    
                    eventSource.close();
                    progressEventSource = null;
                    syncRunLock();
                    return;
                }
                
                // Update progress display - in the loading region of the mode of the run
                let loadingDiv;
                if (currentMode === 'advanced') {
                    loadingDiv = getAdvancedLoadingDiv();
                } else if (currentMode === 'automl') {
                    loadingDiv = document.getElementById('automlLoading');
                } else {
                    loadingDiv = getCachedElement('loading');
                }
                if (loadingDiv) {
                    updateProgressDisplay(progress, loadingDiv);
                }
                
                // If progress is complete but no result yet, wait for it
                if (progress.overall_progress >= 100) {
                    // Result should come in next message
                }
            } catch (e) {
                console.error('Error parsing progress:', e);
            }
        };
        
        eventSource.onerror = function(error) {
            // A stream that Stop, Restart or a finished run closed is not opened again.
            if (progressEventSource !== eventSource) {
                eventSource.close();
                return;
            }
            failed += 1;
            if (failed < PROGRESS_RECONNECT_TRIES) {
                eventSource.close();
                setTimeout(() => {
                    if (progressEventSource === eventSource) openProgressStream(sessionId, failed);
                }, PROGRESS_RECONNECT_WAIT_MS);
                return;
            }
            console.error('SSE error:', error);
            
            // Re-enable appropriate button on SSE error
            let stopButton;
            if (currentMode === 'automl') {
                const automlButton = document.getElementById('automlSubmitButton');
                if (automlButton) {
                    automlButton.disabled = false;
                    automlButton.textContent = 'Run AutoML';
                }
                stopButton = document.getElementById('stopAutomlButton');
            } else if (currentMode === 'advanced') {
                const advancedButton = getAdvancedRunSubmitButton();
                if (advancedButton) advancedButton.disabled = false;
                stopButton = document.getElementById('stopAdvancedButton');
            } else {
                const processButton = getCachedElement('processButton');
                if (processButton) processButton.disabled = false;
                stopButton = document.getElementById('stopSimpleButton');
            }
            if (stopButton) stopButton.style.display = 'none';
            
            let currentLoadingDiv;
            if (currentMode === 'advanced') {
                currentLoadingDiv = getAdvancedLoadingDiv();
            } else if (currentMode === 'automl') {
                currentLoadingDiv = document.getElementById('automlLoading');
            } else {
                currentLoadingDiv = getCachedElement('loading');
            }
            
            announceRun('The page lost the connection to the server, but the run may still be going on.');
            // Show error message in loading div
            if (currentLoadingDiv) {
                currentLoadingDiv.innerHTML = `
                    <p style="color: #d32f2f; font-weight: 600;">Connection Error</p>
                    <p style="color: #666;">The page lost the connection to the server, but the run may still be going on.</p>
                `;
            }
            
            eventSource.close();
            progressEventSource = null;
            syncRunLock();
        };
    }
    
    // Function to update progress display
    const STEP_TIME_NOTE_SECONDS = 10;
    function updateProgressDisplay(progress, container) {
        if (typeof narrativeSetStages === 'function') narrativeSetStages(progress);
        if (!container || !progress) return;
        
        const stages = progress.stages || {};
        const stageNow = Object.keys(stages).find((name) => stages[name].status === 'running');
        if (stageNow && stageNow !== announcedStage) {
            announcedStage = stageNow;
            announceRun(`Running: ${stageNow.replace(/_/g, ' ')}.`);
        }
        const overallProgress = progress.overall_progress || 0;
        const elapsedTime = progress.elapsed_time || 0;
        const _estimatedTimeRemaining = progress.estimated_time_remaining || 0;
        
        const isAutoML = currentMode === 'automl';
        
        // Format time
        const formatTime = (seconds) => {
            if (!seconds || seconds < 0) return 'Calculating...';
            const mins = Math.floor(seconds / 60);
            const secs = Math.floor(seconds % 60);
            return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
        };
        
        // One long fit or search sends no update until it returns. The running stage
        // then shows how long the step has taken, so the page does not look stopped.
        const secondsInStep = progress.seconds_in_step || 0;
        const stepTimeNote = (stageName, stage) => {
            if (stage.status !== 'running' || stageName !== progress.current_stage) return '';
            if (secondsInStep < STEP_TIME_NOTE_SECONDS || overallProgress >= 100) return '';
            return `<div class="progress-stage-message progress-stage-time">This step has run for ${formatTime(secondsInStep)}, and the percentage changes when the step ends.</div>`;
        };

        // Generate HTML for stages
        let stagesHtml = '';
        for (const [stageName, stage] of Object.entries(stages)) {
            if (stage.status === 'skipped') continue;
            
            const statusClass = stage.status === 'running' ? 'running' : 
                               stage.status === 'completed' ? 'completed' : '';
            const icon = stage.status === 'running' ? '...' : 
                        stage.status === 'completed' ? '✓' : '–';
            
            stagesHtml += `
                <div class="progress-stage ${statusClass}">
                    <div class="progress-stage-header">
                        <span class="progress-stage-icon">${icon}</span>
                        <span class="progress-stage-name">${stageName.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}</span>
                        <span class="progress-stage-percent">${Math.round(stage.progress)}%</span>
                    </div>
                    <div class="progress-stage-message">${stage.message || ''}</div>
                    ${stepTimeNote(stageName, stage)}
                </div>
            `;
        }
        
        // Enhanced display for AutoML - only show "Running" if not complete
        const isComplete = overallProgress >= 100;
        const autoMLWrapper = isAutoML
            ? `<p class="progress-headline">${isComplete ? 'AutoML is complete.' : 'AutoML is running.'}</p>`
            : '';

        container.innerHTML = autoMLWrapper + `
            <div class="progress-container">
                <div class="progress-overall">
                    <h3>Overall Progress</h3>
                    <div class="progress-bar-container">
                        <div class="progress-bar" style="width: ${overallProgress}%"></div>
                    </div>
                    <div class="progress-time">
                        <span>Elapsed: ${formatTime(elapsedTime)}</span>
                        <span>${Math.round(overallProgress)}%</span>
                    </div>
                </div>
                <div class="progress-stages">
                    ${stagesHtml}
                </div>
            </div>
        `;
        if (!isComplete) keepProgressInView(runOnPage);
    }
    
    let isAsyncProcessing = false;
    const run = { mode: currentMode, outputType: selectedOutputType, model: modelTextOfForm(currentMode, selectedOutputType) };
    runOnPage = run;
    announcedStage = '';
    announceRun('The run has started.');
    // The button is off during the run, so the focus goes to the progress.
    if (loadingDiv && pressedToRun && /^(processButton|advancedOptimization\w*SubmitButton|automlSubmitButton)$/.test(pressedToRun.id)) {
        run.focused = true;
        run.button = pressedToRun;
        loadingDiv.focus({ preventScroll: true });
    }
    run.box = loadingDiv;
    keepProgressInView(run);
    // The mode stays fixed from here, also before the server has answered.
    runStarting = true;
    syncRunLock();
    if (typeof narrativeSetStep === 'function') narrativeSetStep('run');
    try {
        const startRun = () => fetch('/process', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(requestData),
        });
        let response = await startRun();
        // The server holds a run that this page does not show, for example a run left
        // by a reload. That run is stopped and the request is sent once more.
        if (response.status === 429 && !progressEventSource) {
            const stop = await fetch('/stop-run', { method: 'POST' }).then((r) => r.json()).catch(() => ({}));
            if (stop && stop.stopped) response = await startRun();
        }
        let data = await response.json();
        
        // Check if this is an async processing response (202 Accepted)
        isAsyncProcessing = response.status === 202 || (data && data.status === 'processing');
        
        // Start progress tracking if session_id is returned
        if (data && data.session_id) {
            sessionId = data.session_id;
            startProgressTracking(sessionId);
        }
        
        // If async processing, wait for result from SSE (don't process response data)
        if (isAsyncProcessing) {
            // Result will be processed when received via SSE
            // Store the processing function to be called from SSE handler
            // Capture variables needed by processModelResult in closure
            const capturedUnitStr = unitStr;
            const capturedPredictorCols = predictorCols;
            processResultData = function(resultData) {
                // Pass captured variables to processModelResult
                processModelResult(resultData, capturedUnitStr, capturedPredictorCols, run);
                // Close event source and clean up after processing result
                if (progressEventSource) {
                    progressEventSource.close();
                    progressEventSource = null;
                    syncRunLock();
                }
                
                // Hide loading div and stop button when result is processed
                let loadingDiv;
                let stopButton;
                if (currentMode === 'automl') {
                    loadingDiv = document.getElementById('automlLoading');
                    const automlButton = document.getElementById('automlSubmitButton');
                    if (automlButton) {
                        automlButton.disabled = false;
                        automlButton.textContent = 'Run AutoML';
                    }
                    stopButton = document.getElementById('stopAutomlButton');
                } else if (currentMode === 'advanced') {
                    loadingDiv = getAdvancedLoadingDiv();
                    const advancedButton = getAdvancedRunSubmitButton();
                    if (advancedButton) advancedButton.disabled = false;
                    stopButton = document.getElementById('stopAdvancedButton');
                } else {
                    loadingDiv = getCachedElement('loading');
                    const processButton = getCachedElement('processButton');
                    if (processButton) processButton.disabled = false;
                    stopButton = document.getElementById('stopSimpleButton');
                }
                if (stopButton) stopButton.style.display = 'none';
                
                // Hide loading div when result is complete
                if (loadingDiv) {
                    loadingDiv.classList.add('hidden');
                    loadingDiv.innerHTML = '';
                }
            };
            // Don't close event source or hide loading here - wait for result via SSE
            return; // Exit early, result will come via SSE
        }

        // Synchronous response - process immediately (backward compatibility)
        if (response.ok) {
            processModelResult(data, unitStr, predictorCols, run);
        } else {
            showError(errorDiv, data.error ? `Error: ${data.error}` : 'The request failed. Open the browser console for the details.');
            if (data.stopped_run) replaceErrorWhenASlotIsFree(errorDiv);
        }
    } catch (error) {
        console.error('Error:', error);
        // Always clean up on error, regardless of async processing state
        // This handles cases where error occurs after isAsyncProcessing is set but before SSE is established
        if (progressEventSource) {
            progressEventSource.close();
            progressEventSource = null;
            syncRunLock();
        }
        showError(errorDiv, 'The run failed. Open the browser console for the details.');
        
        let loadingDiv;
        if (currentMode === 'advanced') {
            loadingDiv = getAdvancedLoadingDiv();
        } else if (currentMode === 'automl') {
            loadingDiv = document.getElementById('automlLoading');
        } else {
            loadingDiv = loading;
        }
        if (loadingDiv) {
            loadingDiv.classList.add('hidden');
            loadingDiv.innerHTML = ``;
        }
        
        // Re-enable appropriate button and hide stop button
        let stopButton;
        if (currentMode === 'automl') {
            const automlButton = document.getElementById('automlSubmitButton');
            if (automlButton) {
                automlButton.disabled = false;
                automlButton.textContent = 'Run AutoML';
            }
            stopButton = document.getElementById('stopAutomlButton');
        } else if (currentMode === 'advanced') {
                    const advancedButton = getAdvancedRunSubmitButton();
            if (advancedButton) advancedButton.disabled = false;
            stopButton = document.getElementById('stopAdvancedButton');
        } else {
            const processButton = getCachedElement('processButton');
            if (processButton) processButton.disabled = false;
            stopButton = document.getElementById('stopSimpleButton');
        }
        if (stopButton) stopButton.style.display = 'none';
    }
    finally {
        // Only close event source and clean up if NOT doing async processing
        // (For async processing, cleanup happens in processResultData callback)
        // Note: Error cases are handled in catch block above
        if (!isAsyncProcessing) {
            if (progressEventSource) {
                progressEventSource.close();
                progressEventSource = null;
                syncRunLock();
            }
            // Hide the correct loading region (unified advanced tab uses #advancedLoading, legacy panel uses #advancedOptimizationLegacyLoading)
            const loadingDiv = currentMode === 'advanced'
                ? getAdvancedLoadingDiv()
                : (currentMode === 'automl' ? document.getElementById('automlLoading') : loading);
            if (loadingDiv) {
                loadingDiv.classList.add('hidden');
                loadingDiv.innerHTML = ``;
            }
            if (runButton) {
                runButton.disabled = false;
                if (currentMode === 'automl') runButton.textContent = 'Run AutoML';
            }
            if (stopButton) stopButton.style.display = 'none';
        }
        runStarting = false;
        syncRunLock();
    }
});

// Add event listeners for stop buttons and model dropdowns (selecting a new model auto-stops current run)
document.addEventListener('DOMContentLoaded', function() {
    const stopSimpleButton = document.getElementById('stopSimpleButton');
    const stopAdvancedButton = document.getElementById('stopAdvancedButton');
    const stopAutomlButton = document.getElementById('stopAutomlButton');
    
    if (stopSimpleButton) {
        stopSimpleButton.addEventListener('click', stopModelRun);
    }
    if (stopAdvancedButton) {
        stopAdvancedButton.addEventListener('click', stopModelRun);
    }
    if (stopAutomlButton) {
        stopAutomlButton.addEventListener('click', stopModelRun);
    }

    // When user selects a different model, stop any running model so they can run the new one
    const modelSelectIds = [
        'simpleNumericModels', 'simpleClusterModels', 'simpleClassifierModels',
        'advancedNumericModels', 'advancedClusterModels', 'advancedClassifierModels',
        'automlNumericModels', 'automlClusterModels', 'automlClassifierModels',
        'headerNumericModels', 'headerClusterModels', 'headerClassifierModels',
        'headerAdvancedNumericModels', 'headerAdvancedClusterModels', 'headerAdvancedClassifierModels',
        'headerAutomlNumericModels', 'headerAutomlClusterModels', 'headerAutomlClassifierModels'
    ];
    modelSelectIds.forEach(function(id) {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('change', function() {
                if (progressEventSource) {
                    stopModelRun();
                }
            });
        }
    });
});

// The Group Column field of the Train/Test Split card, as a 0-based column index.
// An empty field gives '' and the split stays random.
function readGroupSplitColumn() {
    return readColumnLetter('groupSplitColumn');
}

// The 0-based column index for the letter typed in the field with this id, or '' for an empty field.
function readColumnLetter(id) {
    const el = document.getElementById(id);
    const letter = el ? el.value.trim().toUpperCase() : '';
    return /^[A-Z]{1,3}$/.test(letter) ? columnToIndex(letter) : '';
}

// A closed region with the number of data warnings in its line, and one row for each warning inside,
// with its name in a yellow first column. Notes, such as few removed rows, follow in a lighter yellow.
function findingsTable(warnings, notes, html) {
    const line = (kind) => (f) => `<tr class="data-warnings__${kind}"><th scope="row">${escapeHtml(f.title || 'Warning')}</th><td>${html(f.message)}</td></tr>`;
    const count = `Data warnings (${warnings.length})${notes.length ? `, notes (${notes.length})` : ''}`;
    return `<details class="data-warnings-region${warnings.length ? '' : ' data-warnings-region--notes'}"><summary>${count}</summary>`
        + `<table class="data-warnings"><tbody>${warnings.map(line('warn')).join('')}${notes.map(line('note')).join('')}</tbody></table></details>`;
}

// The data warnings of a run. With no warning and no note it is one line.
function dataWarningTable(checks, warnings, blocking) {
    const notes = Array.isArray(checks.notes) ? checks.notes : [];
    if (warnings.length || notes.length) return findingsTable(warnings, notes, columnNamesHtml);
    return blocking.length ? '' : `<p class="data-warnings__none">Data warnings: none for ${escapeHtml(String(checks.n_rows))} rows and ${escapeHtml(String(checks.n_features))} feature columns</p>`;
}

// Run notes shown above every result. Problems (blocked runs or data warnings, a
// model not kept, a model no better than the baseline) keep their shaded boxes.
// Everything else is one short line per item in a two-column list: no data warnings,
// the model AutoML chose, the split, the baseline, and the files for this run.
function renderRunNotes(data) {
    const boxes = [];
    const rows = [];
    const row = (term, html) => rows.push(`<dt>${escapeHtml(term)}</dt><dd>${html}</dd>`);
    const fmt3 = (v) => (Number.isFinite(Number(v)) && v !== null && v !== '' ? minusSign(Number(v).toFixed(3)) : String(v));
    const checks = data && data.data_checks;
    if (checks) {
        const blocking = Array.isArray(checks.blocking) ? checks.blocking : [];
        const warnings = Array.isArray(checks.warnings) ? checks.warnings : [];
        if (blocking.length > 0) {
            const reason = checks.override_reason ? ` Reason given: ${escapeHtml(checks.override_reason)}` : '';
            boxes.push(`<p class="run-note run-note-block"><strong>Less valid for conclusion making. A problem in the data blocked this run and the override trained it anyway.</strong> ${columnNamesHtml(blocking.map(f => f.message).join(' '))}${reason}</p>`);
        }
        boxes.push(dataWarningTable(checks, warnings, blocking));
        const repairs = Array.isArray(checks.repairs) ? checks.repairs : [];
        if (repairs.length > 0) {
            boxes.push(`<p class="run-note run-note-warn"><strong>Values changed by DiGiTerra.</strong> ${columnNamesHtml(repairs.join(' '))}</p>`);
        }
    }
    const base = data && data.baseline;
    const metric = base && base.metric ? String(base.metric) : 'score';
    // The values before the 4-decimal rounding of the record, so the line and the table round one number.
    const baseScore = base ? (base.baseline_exact ?? base.baseline_value) : null;
    const modelScore = base ? (base.model_exact ?? base.model_value) : null;
    const cmp = data && data.model_comparison;
    if (cmp && cmp.chosen) {
        const name = (r) => String(r.label || r.model).replace('_classifier', '');
        const summary = Array.isArray(cmp.summary) ? cmp.summary : [];
        const best = summary[0];
        const next = summary[1];
        let text = escapeHtml(String(cmp.chosen_label || cmp.chosen).replace('_classifier', ''));
        if (best) text += `, mean ${escapeHtml(metric)} ${fmt3(best.mean)} ± ${fmt3(best.std)}`;
        if (next) {
            const tied = (Number(best.mean) - Number(next.mean)) < Number(best.std);
            text += tied
                ? `. ${escapeHtml(name(next))} (${fmt3(next.mean)}) is within that spread.`
                : `. Next: ${escapeHtml(name(next))} (${fmt3(next.mean)}).`;
        }
        row('Model chosen', `${text} <span class="run-summary__aside">${escapeHtml(String(summary.length))} candidates, ${escapeHtml(String(cmp.folds))} folds × ${escapeHtml(String(cmp.seeds))} seed${cmp.seeds === 1 ? '' : 's'}, shown under Graphics.</span>`);
    }
    if (data && data.run_record_note) {
        boxes.push(`<p class="run-note run-note-warn"><strong>Run record not written.</strong> ${escapeHtml(String(data.run_record_note))}</p>`);
    }
    if (data && data.capacity_note) {
        boxes.push(`<p class="run-note run-note-warn"><strong>Model not kept.</strong> ${escapeHtml(String(data.capacity_note))}</p>`);
    }
    if (data && data.target_transform === 'log10') {
        row('Target', 'Fitted on the base 10 logarithm, with metrics, figures, and predictions in data units.');
    }
    if (data && data.detection_limits_note) {
        row('Detection limits', columnNamesHtml(data.detection_limits_note));
    }
    if (data && data.number_codes_note) {
        row('Codes for missing values', columnNamesHtml(data.number_codes_note));
    }
    if (data && data.join_note) {
        row('Joined files', columnNamesHtml(data.join_note));
    }
    if (data && data.split_note) {
        row('Split', columnNamesHtml(data.split_note));
    }
    if (data && data.past_values_note) {
        row('Past values', columnNamesHtml(data.past_values_note));
    }
    if (data && data.last_value && data.last_value.sentence) {
        const sentence = escapeHtml(String(data.last_value.sentence));
        if (data.last_value.model_beats_last_value === false) {
            boxes.push(`<p class="run-note run-note-warn"><strong>Repeating the last value.</strong> ${sentence}</p>`);
        } else {
            row('Repeating the last value', sentence);
        }
    }
    if (base && base.metric) {
        const better = base.model_beats_baseline;
        if (better === false) {
            boxes.push(`<p class="run-note run-note-warn"><strong>Baseline.</strong> ${escapeHtml(base.description)} scores ${escapeHtml(fmt3(baseScore))} ${escapeHtml(base.metric)} on the test set, compared with ${escapeHtml(fmt3(modelScore))} for the model. ${escapeHtml(base.verdict || 'The model scores no better than the baseline, and the score contains no information beyond the target distribution.')}</p>`);
        } else {
            const what = base.kind === 'classification' && base.majority_class !== undefined
                ? `most common class (${escapeHtml(String(base.majority_class))})`
                : 'training mean';
            row('Baseline', `Predicting the ${what} scores ${escapeHtml(metric)} ${escapeHtml(fmt3(baseScore))} on the test set, and the model scores ${escapeHtml(fmt3(modelScore))}.`);
        }
    }
    const ranges = data && data.score_ranges;
    if (ranges) {
        row('Score ranges', scoreRangesHtml(ranges));
    }
    const curve = data && data.learning_curve;
    if (curve && curve.text) {
        row('Learning curve', escapeHtml(String(curve.text)));
    }
    const list = rows.length ? `<dl class="run-summary">${rows.join('')}</dl>` : '';
    const details = learningCurveHtml(curve)
        + scoresByGroupHtml(data && data.scores_by_group)
        + largestErrorsHtml(data && data.largest_errors, data && data.test_rows_file)
        + runHistoryHtml(data && data.run_history, data && data.run_history_file);
    return (boxes.length || list || details) ? `<div class="run-notes">${boxes.join('')}${list}${details}</div>` : '';
}

// The learning curve of the run: the figure and the value at each size, in a block that opens on a click.
function learningCurveHtml(curve) {
    const points = curve && Array.isArray(curve.points) ? curve.points : [];
    if (!curve || !curve.file || points.length === 0) return '';
    const label = escapeHtml(String(curve.score_label || 'score'));
    const num = (v) => `<td>${escapeHtml(fixedDigits(v, curve.digits))}</td>`;
    const body = points.map(p => `<tr><td>${escapeHtml(String(p.rows))}</td>${num(p.validation)}${num(p.low)}${num(p.high)}${num(p.training)}</tr>`).join('');
    const head = ['Training rows', `Validation ${label} (mean of ${escapeHtml(String(curve.folds))} folds)`, 'Lowest fold', 'Highest fold', `Training ${label}`]
        .map(h => `<th scope="col">${h}</th>`).join('');
    const grouped = curve.unit === 'groups' ? ` Each group of column ${escapeHtml(String(curve.group_column))} stays in one fold.` : '';
    const skipped = curve.skipped > 0 ? ` The model did not fit at ${escapeHtml(String(curve.skipped))} of the smaller sizes.` : '';
    const src = withApiRoot(`/user-visualizations/${encodeURIComponent(curve.file)}?t=${Date.now()}${resultQuery()}`);
    return `<div class="run-rows learning-curve"><details class="app-details"><summary>Learning curve (figure and values)</summary>`
        + `<p class="run-rows__note">Computed from the training rows only, and feature selection, outlier handling, and hyperparameter search are not repeated inside the folds.${grouped}${skipped}</p>`
        + `<img class="learning-curve__figure" src="${src}" alt="Learning curve: ${label} at each number of training rows">`
        + `<div class="run-rows__scroll"><table class="run-rows__table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`
        + `<p class="run-rows__file">${sessionFileLink(curve.file, 'Download the figure (PNG)')}</p></details></div>`;
}

// The test scores of each value of one column, in a table that opens on a click.
function scoresByGroupHtml(byGroup) {
    if (!byGroup || !Array.isArray(byGroup.groups) || byGroup.groups.length === 0) return '';
    const column = escapeHtml(String(byGroup.column || 'group'));
    if (byGroup.reason) {
        return `<div class="run-rows"><p class="run-rows__file">${escapeHtml(String(byGroup.reason))}</p></div>`;
    }
    // A classification run states the accuracy of each group alone, and the labels list that score.
    const keys = Object.keys(byGroup.labels || {});
    const head = `<th scope="col">${column}</th><th scope="col">Test rows</th>`
        + keys.map(k => `<th scope="col">${escapeHtml(String(byGroup.labels[k]))}</th>`).join('');
    const body = byGroup.groups.map((g) => {
        const scores = g.scores
            ? keys.map(k => `<td>${escapeHtml(fixedDigits(g.scores[k], byGroup.digits))}</td>`).join('')
            : `<td colspan="${keys.length}">fewer than ${escapeHtml(String(byGroup.min_rows))} test rows</td>`;
        return `<tr><td>${escapeHtml(String(g.group))}</td><td>${escapeHtml(String(g.rows))}</td>${scores}</tr>`;
    }).join('');
    const more = byGroup.groups_total > byGroup.groups.length
        ? ` The table lists the ${byGroup.groups.length} values with the most test rows, of ${escapeHtml(String(byGroup.groups_total))}.`
        : '';
    const blank = byGroup.rows_without_group > 0
        ? ` ${escapeHtml(String(byGroup.rows_without_group))} test rows have a blank in the column.`
        : '';
    const missing = byGroup.groups.some(g => g.scores && keys.some(k => g.scores[k] === null || g.scores[k] === undefined));
    const r2 = byGroup.kind === 'regression' && missing ? ' R² is not available for a group whose measured values are all equal.' : '';
    return `<div class="run-rows"><details class="app-details"><summary>Test scores by ${column} (${escapeHtml(String(byGroup.groups_total))} values)</summary>`
        + `<p class="run-rows__note">A score from few test rows is uncertain.${r2}${more}${blank}</p>`
        + `<div class="run-rows__scroll"><table class="run-rows__table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div></details></div>`;
}

// The finished runs of the session in one table, newest first, for a comparison of
// the models that were tried. The table opens on a click.
function runHistoryHtml(runs, file) {
    if (!Array.isArray(runs) || runs.length === 0) return '';
    const cell = (v) => `<td>${escapeHtml(v === null || v === undefined ? '' : String(v))}</td>`;
    const newest = runs[runs.length - 1].run;
    // Clustering runs have no target and no score range, so a list of them has no empty columns.
    const withTargets = runs.some((r) => (r.targets || []).length);
    const withRanges = runs.some((r) => r.score_range);
    const columns = ['Run', 'Model', withTargets && 'Targets', 'Test score', withRanges && 'Range', 'Other scores', 'Seed', 'Settings'].filter(Boolean);
    const body = runs.slice().reverse().map((r) => {
        const scores = Array.isArray(r.scores) ? r.scores : [];
        // Every score but the training score is a test score, which the column heads state.
        const short = (s) => `${String(s.label).replace(' (test)', '')} ${minusSign(s.value)}`;
        const first = scores[0] ? short(scores[0]) : '';
        const others = scores.slice(1).map(short).join(', ');
        const settings = [
            `${r.feature_count} feature${r.feature_count === 1 ? '' : 's'}`,
            r.train_rows && r.test_rows ? `${r.train_rows} training and ${r.test_rows} test rows` : '',
            r.scaler ? `scaler ${r.scaler}` : '',
            r.target_transform ? `target ${r.target_transform}` : '',
            r.feature_selection ? `feature selection ${r.feature_selection}` : '',
            r.outliers ? `outliers ${r.outliers}` : '',
            r.hyperparameter_search ? `search ${r.hyperparameter_search}` : '',
            r.cross_validation ? `cross-validation ${r.cross_validation}` : '',
            r.trained_past_blocking_check ? 'trained past a blocking data check' : '',
        ].filter(Boolean).join('; ');
        const target = withTargets ? cell((r.targets || []).join(', ')) : '';
        const range = withRanges ? cell(r.score_range) : '';
        return `<tr${r.run === newest ? ' class="run-rows__current"' : ''}>${cell(r.run)}<th scope="row">${escapeHtml(`${r.model} (${r.mode})`)}</th>${target}${cell(first)}${range}${cell(others)}${cell(r.seed)}${cell(settings)}</tr>`;
    }).join('');
    const head = columns.map(h => `<th scope="col">${h}</th>`).join('');
    const link = file ? sessionFileLink(file, 'Download the list with all settings (CSV)') : '';
    return `<div class="run-rows run-history"><details class="app-details"><summary>Runs of this session (${runs.length})</summary>`
        + '<p class="run-rows__note">Newest first, and scores are comparable between runs with the same file, targets, seed, and test size.</p>'
        + `<div class="run-rows__scroll"><table class="run-rows__table run-rows__table--text"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`
        + `<p class="run-rows__file">${link} <button type="button" class="run-history__clear" onclick="clearRunHistory(this)">Clear the list</button></p></details></div>`;
}

// Empty the list of runs on the server and on the page. The model of the session stays.
/* eslint-disable-next-line no-unused-vars */
function clearRunHistory(button) {
    fetch(withApiRoot('/run-history/clear'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })
        .then(response => response.json())
        .then((answer) => {
            if (!answer || !answer.cleared) return;
            document.querySelectorAll('.run-history').forEach((el) => el.remove());
        })
        .catch((error) => { console.error('Run history not cleared:', error); if (button) button.disabled = false; });
    if (button) button.disabled = true;
}

// A link to a file of the session. The desktop window saves the file through its own
// dialog, and a browser downloads it. The name is a fixed file name of the application.
function sessionFileLink(file, text) {
    const name = String(file).replace(/[^A-Za-z0-9._-]/g, '');
    return `<a href="/download/${name}?download_name=${name}${resultQuery()}" onclick="return downloadFile('${name}', '${name}')">${escapeHtml(text)}</a>`;
}

// A number of a result with the decimal places of the run.
// A score without a limit arrives as the text inf or -inf.
function fixedDigits(value, digits) {
    if (value === 'inf' || value === '-inf') return minusSign(value);
    const n = Number(value);
    if (value === null || value === undefined || value === '' || !Number.isFinite(n)) return 'not available';
    return minusSign(n.toFixed(Number.isInteger(digits) && digits >= 0 && digits <= 15 ? digits : 3));
}

// One row of a hyperparameter table. The name of a model or a text setting can hold a sign of HTML.
function hyperparameterRowHtml([key, value]) {
    const group = value && typeof value === 'object' && !Array.isArray(value);
    // The report and the workbook have these words of scikit-learn too.
    const words = { true: 'True', false: 'False' };
    const text = value === null || value === undefined ? 'None' : group ? JSON.stringify(value) : words[value] || String(value);
    return `<tr><td>${escapeHtml(key)}</td><td>${escapeHtml(text)}</td></tr>`;
}

// The rows of the cross-validation table.
function crossValidationRowsHtml(data) {
    const names = data.cross_validation_names || {};
    // A row that counts folds has no Std, and its count is a whole number.
    const cells = (row) => row.Std === '' ? [String(row.Mean), ''] : [row.Mean, row.Std].map(v => fixedDigits(v, data.cross_validation_digits));
    return data.cross_validation_summary.map(row => '<tr>'
        + [names[row.Metric] ?? row.Metric, ...cells(row)].map(text => `<td>${escapeHtml(String(text))}</td>`).join('')
        + '</tr>').join('');
}

// One line that states the range of each test score, or the reason that none is stated.
function scoreRangesHtml(ranges) {
    if (ranges.reason) return escapeHtml(String(ranges.reason));
    const scores = (Array.isArray(ranges.scores) ? ranges.scores : []).filter(s => s.low !== null && s.high !== null);
    if (scores.length === 0) return 'Not available for this test set.';
    const parts = scores.map(s => `${escapeHtml(String(s.label))} ${fixedDigits(s.low, ranges.digits)} to ${fixedDigits(s.high, ranges.digits)}`);
    const drawn = ranges.unit === 'groups'
        ? `the ${escapeHtml(String(ranges.groups))} groups of ${escapeHtml(String(ranges.group_column))} in the test set`
        : `the ${escapeHtml(String(ranges.rows))} test rows`;
    const note = ranges.note ? ` ${escapeHtml(String(ranges.note))}` : '';
    return `${parts.join('; ')} <span class="run-summary__aside">${escapeHtml(String(Math.round(Number(ranges.level) * 100)))}% range from ${escapeHtml(Number(ranges.resamples).toLocaleString('en-US'))} resamples of ${drawn}.${note}</span>`;
}

// The test rows with the largest errors, in a table that opens on a click, and the
// link to the file with every test row.
function largestErrorsHtml(errors, file) {
    const items = errors && Array.isArray(errors.items) ? errors.items : [];
    const link = file
        ? `<p class="run-rows__file">${sessionFileLink(file, 'Download all test rows with measured and predicted values (CSV)')}</p>`
        : '';
    if (!errors || (items.length === 0 && errors.kind !== 'classification')) {
        return link ? `<div class="run-rows">${link}</div>` : '';
    }
    const cell = (v) => `<td>${escapeHtml(String(v))}</td>`;
    let summary;
    let head;
    let body;
    if (errors.kind === 'classification') {
        if (errors.wrong === 0) {
            return `<div class="run-rows"><p class="run-rows__file">The model predicted the class of each of the ${escapeHtml(String(errors.rows))} test rows correctly.</p>${link}</div>`;
        }
        const shown = items.length < errors.wrong ? `, the first ${items.length} shown` : '';
        summary = `Test rows with a wrong class (${escapeHtml(String(errors.wrong))} of ${escapeHtml(String(errors.rows))}${shown})`;
        head = '<th scope="col">File row</th><th scope="col">Measured class</th><th scope="col">Predicted class</th>';
        body = items.map(i => `<tr>${cell(i.file_row)}${cell(i.measured)}${cell(i.predicted)}</tr>`).join('');
    } else {
        const several = new Set(items.map(i => i.target)).size > 1;
        summary = `Test rows with the largest errors (${items.length} of ${escapeHtml(String(errors.rows))})`;
        head = `<th scope="col">File row</th>${several ? '<th scope="col">Target</th>' : ''}<th scope="col">Measured</th><th scope="col">Predicted</th><th scope="col">Error (predicted − measured)</th>`;
        body = items.map(i => `<tr>${cell(i.file_row)}${several ? cell(i.target) : ''}${cell(fixedDigits(i.measured, errors.digits))}${cell(fixedDigits(i.predicted, errors.digits))}${cell(fixedDigits(i.error, errors.digits))}</tr>`).join('');
    }
    return `<div class="run-rows"><details class="app-details"><summary>${summary}</summary>`
        + '<p class="run-rows__note">File rows are numbered as in a spreadsheet, with the header in row 1.</p>'
        + `<div class="run-rows__scroll"><table class="run-rows__table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div></details>${link}</div>`;
}

// The model card and model bundle sit with the other downloads, as matching buttons.
function runFileButtons(data) {
    // A run of some models writes no graphics PDF. The button is hidden for such a run.
    document.body.classList.toggle('no-graphics-pdf', !!data && data.graphics_pdf === false);
    if (!data || !data.model_card_url) return '';
    return `<a class="export-button" href="${escapeHtml(data.model_card_url)}?${resultQuery()}" target="_blank" rel="noopener">Model Card</a>`
        + (data.bundle_url ? `<a class="export-button" href="${escapeHtml(data.bundle_url)}?${resultQuery()}">Model ZIP</a>` : '');
}

// The head of the scores, with the button that opens the Share This Model window at its end.
function performanceHead(title, data) {
    const share = data && data.model_card_url && data.bundle_url
        ? '<button type="button" class="export-button share-model-button">Share This Model</button>' : '';
    return `<div class="performance-head"><h3>${title}</h3>${share}</div>`;
}

// The zip of the sidebar has each file of these buttons but the model file.
function allDownloadsLine(data) {
    const but = data && data.bundle_url ? ' except Model ZIP' : '';
    return `<p class="field-note all-downloads-note">For all of these${but}, click <strong>Download Latest Results (.zip)</strong> under the list of pages, or pick single files below.</p>`;
}

const RESULT_PANELS = {
    simple: { ids: ['NumericResultDiv', 'ClusterResultDiv', 'ClassifierResultDiv'], placeholder: 'resultsPlaceholder' },
    advanced: { ids: ['AdvancedNumericResultDiv', 'AdvancedClusterResultDiv', 'AdvancedClassifierResultDiv'], placeholder: 'advancedResultsPlaceholder' },
    automl: { ids: ['AutoMLNumericResultDiv', 'AutoMLClusterResultDiv', 'AutoMLClassifierResultDiv'], placeholder: 'automlResultsPlaceholder' },
};

/** Remove the choices of graphics that the run does not have. `names` is the list of the server. */
// The model that the form of a mode names, as the menu shows it. AutoML can run without a model.
function modelTextOfForm(mode, outputType) {
    const menu = { Numeric: 'NModels', Cluster: 'ClModels', Classifier: 'ClassModels' }[outputType];
    const select = document.getElementById(`${mode}${menu}`);
    return select && select.value && select.selectedIndex >= 0 ? select.options[select.selectedIndex].text.trim() : '';
}

function targetNameOf(data) {
    return Array.isArray(data.predictors) && data.predictors.length ? String(data.predictors[0]).split('/').pop() : '';
}

/** The description of a result graphic for a screen reader: the plot, the model and the target. */
function resultGraphicText(select, run, target) {
    const plot = select && select.selectedIndex >= 0 ? select.options[select.selectedIndex].text.replace(/\s*\(per target\)/i, '').trim() : 'Graphic';
    return [plot, run && run.model ? `model ${run.model}` : '', target ? `target ${target}` : ''].filter(Boolean).join(', ');
}

/* The page says the start, each stage and the end of a run once. The progress box itself is
   redrawn about twice a second, and is not a live region. */
let announcedStage = '';
function announceRun(text) {
    const box = document.getElementById('runAnnouncement');
    if (box && box.textContent !== text) box.textContent = text;
}

/** Scroll until the progress below the Run button is on the screen. The page stays where a
    person has scrolled it during the run. */
function keepProgressInView(run) {
    const box = run && run.box;
    if (!box || run.scrolledAway || box.getClientRects().length === 0) return;
    if (run.scrolledTo !== undefined && Math.abs(window.scrollY - run.scrolledTo) > 2) {
        run.scrolledAway = true;
        return;
    }
    const gap = 12;
    const header = document.querySelector('.header');
    const top = (header ? Math.max(header.getBoundingClientRect().bottom, 0) : 0) + gap;
    const at = box.getBoundingClientRect();
    const below = at.bottom + gap - window.innerHeight;
    // The start of a box that is taller than the window stays visible.
    const move = at.top < top ? at.top - top : Math.min(Math.max(below, 0), at.top - top);
    if (move) window.scrollBy({ top: move, behavior: 'instant' });
    run.scrolledTo = window.scrollY;
}

function focusIsLost() {
    const at = document.activeElement;
    return !at || at === document.body || at.getClientRects().length === 0;
}

/** A run ended. A person who started it with the button goes on at the results, or at the button
    when there are none. A person who has moved on to another control stays there. */
/* eslint-disable-next-line no-unused-vars */
function endRunForKeyboard() {
    const run = runOnPage;
    if (!run || run.ended || aRunIsGoingOn()) return;
    run.ended = true;
    const panels = RESULT_PANELS[run.mode];
    const shown = run.finished && panels ? panels.ids.map((id) => document.getElementById(id)).find((el) => el && el.getClientRects().length) : null;
    if (run.finished) announceRun('The run is complete. The results are on the page.');
    if (!run.focused || !(focusIsLost() || document.activeElement === run.box)) return;
    const heading = shown && shown.parentElement.querySelector('h2');
    if (heading) heading.tabIndex = -1;
    const next = heading || run.button;
    if (next && !next.disabled) next.focus({ preventScroll: true });
}

function offerGraphicsOfTheRun(names, ...selects) {
    if (!Array.isArray(names)) return;
    selects.forEach((select) => {
        [...select.options].forEach((option) => { if (!names.includes(option.value)) option.remove(); });
    });
}

/** Give the second panel a graphic that the first panel does not show, when the run has one. */
function chooseAnother(second, first) {
    const other = [...second.options].find((option) => option.value !== first.value);
    if (other) second.value = other.value;
}

function modeHasResults(mode) {
    const panels = RESULT_PANELS[mode];
    return !!panels && panels.ids.some((id) => {
        const el = document.getElementById(id);
        return el && el.innerHTML.trim() !== '' && !el.classList.contains('hidden');
    });
}

// The server keeps the files of one run. The pictures and file buttons of results that
// are on the page read those files, so results of an earlier run in any mode would show
// the newest run's pictures. This empties the result panels of every mode. The caller
// then draws the newest result in its own mode.
function clearModelResults() {
    Object.values(RESULT_PANELS).forEach((panels) => {
        panels.ids.forEach((id) => {
            const el = document.getElementById(id);
            if (el) { el.innerHTML = ''; el.classList.add('hidden'); }
        });
        const placeholder = document.getElementById(panels.placeholder);
        if (placeholder) placeholder.style.display = 'block';
    });
}

// `run` has the mode and the target type that the run was started with. The result goes to
// the panel of that mode and has the layout of that type, whatever the page shows now.
function processModelResult(data, unitStr, predictorCols, run) {
    // The units are text that a person typed. They go into table HTML below, so the
    // markup characters are escaped here, once, for every use in this function.
    unitStr = escapeHtml(unitStr);
    if (typeof narrativeSetStep === 'function') narrativeSetStep('results');
    run.finished = true;
    // The way on shows once there is a model to apply, inside the results panel.
    // Queued rather than called: the panel this appends to is revealed by the render
    // that is still running, so a direct call finds every panel hidden.
    if (typeof showInferenceForward === 'function') window.setTimeout(showInferenceForward, 0);
    // The code of the run, in a closed region at the end of the results.
    if (typeof showRunCode === 'function') window.setTimeout(showRunCode, 0);
    console.log('processModelResult called with data:', data);
    try {
        const errorDiv = getCachedElement('errorDiv');
        
        const currentMode = run.mode;

        // The result panels of the mode of the run
        let NumericResultDiv, ClassifierResultDiv, ClusterResultDiv, resultsContainer, resultsPlaceholder, imageSelector;
        
        if (currentMode === 'simple') {
            NumericResultDiv = getCachedElement('NumericResultDiv');
            ClassifierResultDiv = getCachedElement('ClassifierResultDiv');
            ClusterResultDiv = getCachedElement('ClusterResultDiv');
            resultsContainer = document.getElementById('simpleModelingResults');
            resultsPlaceholder = document.getElementById('resultsPlaceholder');
            imageSelector = document.getElementById('imageSelector');
        } else if (currentMode === 'advanced') {
            NumericResultDiv = getCachedElement('AdvancedNumericResultDiv');
            ClassifierResultDiv = getCachedElement('AdvancedClassifierResultDiv');
            ClusterResultDiv = getCachedElement('AdvancedClusterResultDiv');
            resultsContainer = document.getElementById('advancedModelingResults');
            resultsPlaceholder = document.getElementById('advancedResultsPlaceholder');
            imageSelector = document.getElementById('advancedImageSelector');
        } else { // automl
            NumericResultDiv = getCachedElement('AutoMLNumericResultDiv');
            ClassifierResultDiv = getCachedElement('AutoMLClassifierResultDiv');
            ClusterResultDiv = getCachedElement('AutoMLClusterResultDiv');
            resultsContainer = document.getElementById('automlModelingResults');
            resultsPlaceholder = document.getElementById('automlResultsPlaceholder');
            imageSelector = document.getElementById('automlImageSelector');
        }
        
        if (data.error) {
            console.error('Error in result data:', data.error);
            if (errorDiv) showError(errorDiv, `Error: ${data.error}`);
            return;
        }
        clearModelResults();
        runsOfPage.results = data.run_id || '';
        pageHasModel(data.run_id);
        
        // Use predictorCols from data if available, otherwise use passed parameter
        const actualPredictorCols = data.predictors && data.predictors.length > 0 ? data.predictors : predictorCols;
        
        // The table lists the parameters of the fitted model, which the server reports.
        // Before 2026-12-22 the table also listed the values that the page sent, so a
        // value that the model did not take was shown as used.
        let allHyperparameters = {};
        if (data.model_params && typeof data.model_params === 'object') {
            allHyperparameters = {...data.model_params};
            // JavaScript writes 1.0 as 1, which scikit-learn reads as one feature or one row.
            (data.model_params_of_all || []).forEach((name) => { allHyperparameters[name] = '1.0'; });
        }
        
        if (errorDiv) errorDiv.innerHTML = '';
        const resultTimestamp = formatDateTimeForFilename()
        // Determine prefix based on current mode
        let modePrefix = 'simplemodeling_';
        if (currentMode === 'advanced') {
            modePrefix = 'advancedmodeling_';
        } else if (currentMode === 'automl') {
            modePrefix = 'automl_';
        }
        const performanceDownloadName = `${modePrefix}model_performance_${resultTimestamp}.xlsx`
        const visualizationsDownloadName = `${modePrefix}model_visualizations_${resultTimestamp}.pdf`
        const crossValidationDownloadName = `${modePrefix}cross_validation_${resultTimestamp}.xlsx`
        let _detailsStr = ''
        if (Object.keys(allHyperparameters).length!==0){
            _detailsStr = 'and hyperparameters: <br>'
            _detailsStr += '<table class="hyperparameterstable" border="1">';
            _detailsStr += '<tr><th>Hyperparameter</th><th>Value</th></tr>';
            _detailsStr += Object.entries(allHyperparameters)
                .map(hyperparameterRowHtml)
                .join("");
            _detailsStr += '</table><br>';
        }
        
        
    ///output type varies by the selected model because different tables and graphics are displayed so check output type first

        const selectedOutputType = run.outputType;
        
        //columnSelection.style.display = 'none';
        // Ensure results container is visible for the current mode
        if (resultsContainer) {
            resultsContainer.style.display = 'block';
            resultsContainer.style.visibility = 'visible';
            resultsContainer.classList.remove('hidden');
        }
        
        // Hide all result divs first, then show the appropriate one
        if (NumericResultDiv) NumericResultDiv.classList.add('hidden');
        if (ClusterResultDiv) ClusterResultDiv.classList.add('hidden');
        if (ClassifierResultDiv) ClassifierResultDiv.classList.add('hidden');
        
        // Show placeholder when no results are displayed
        if (resultsPlaceholder) resultsPlaceholder.style.display = 'block';
        
        if (selectedOutputType === 'Numeric'){
                // Ensure results container is visible
                if (resultsContainer) {
                    resultsContainer.style.display = 'block';
                    resultsContainer.style.visibility = 'visible';
                    resultsContainer.classList.remove('hidden');
                }
                // Hide placeholder and show results
                if (resultsPlaceholder) resultsPlaceholder.style.display = 'none';
                if (NumericResultDiv) NumericResultDiv.classList.remove('hidden')

                //if multiple targets then need to let users select which graphic they want to see for each target
                // Check if we're on Simple Modeling page (not Advanced Modeling)
                // True when not on the standalone legacy advanced page (#advancedOptimization); unified advanced tab is still "simple" for this value (CV button placement).
                const isLegacyAdvancedPageVisible = document.getElementById('advancedOptimization') && !document.getElementById('advancedOptimization').classList.contains('hidden');
                const isSimpleModelingPage = !isLegacyAdvancedPageVisible;
                const crossValidationButton = isSimpleModelingPage ? '' : (data.cross_validation_file ? `
                            <a class="downloadperformanceButton export-button" href="/download/${data.cross_validation_file}?download_name=${encodeURIComponent(crossValidationDownloadName)}${resultQuery()}" onclick="return downloadFile('${data.cross_validation_file}', '${crossValidationDownloadName}')">CV XLSX</a>
                        ` : `
                            <button type="button" class='downloadperformanceButton export-button export-button--muted' onclick="showCrossValidationUnavailable()">CV XLSX</button>
                        `);
                if (actualPredictorCols.length > 1){
                    const allRegressionVisuals = data.regression_visuals || [
                        { label: 'Predicted vs Actual + Residuals', file: 'target_plot' },
                    ];
                    
                    // The server lists the graphics of the reported model alone.
                    const regressionVisuals = allRegressionVisuals;
                    // Remove "Baseline" and any combined-view options for Simple Modeling page
                    const regressionVisualsClean = regressionVisuals
                        .filter(v => !/combined/i.test(v.label || ''))
                        .map(v => ({
                            ...v,
                            label: (v.label || '').replace(/\s*-\s*Baseline\s*$/i, '').replace(/\s*-\s*DiGiTerra(\s+(AutoML|Advanced Modeling|Advanced))?\s*$/i, '').trim()
                        }));
                    // Build hyperparameter table HTML using merged hyperparameters (without wrapper for Simple Modeling page)
                    const hyperparameterTableHtml = Object.keys(allHyperparameters).length > 0 ? `
                        <table class="stats-table model-stats-table">
                            <tr><th>Hyperparameter</th><th>Value</th></tr>
                            ${Object.entries(allHyperparameters).map(hyperparameterRowHtml).join('')}
                        </table>` : '<p>No hyperparameters to display</p>';
                    
                    // Build hyperparameter table HTML with wrapper for Advanced Modeling page
                    const hyperparameterTableHtmlWithWrapper = Object.keys(allHyperparameters).length > 0 ? `
                        <div class="model-stats-table-wrapper">
                            <table class="stats-table model-stats-table">
                                <tr><th>Hyperparameter</th><th>Value</th></tr>
                                ${Object.entries(allHyperparameters).map(hyperparameterRowHtml).join('')}
                            </table>
                        </div>` : '<p>No hyperparameters to display</p>';
                    
                    // Build cross validation table HTML
                    const cvTableHtml = data.cross_validation_summary && data.cross_validation_summary.length > 0 ? `
                        <div class="model-stats-table-wrapper">
                            <table class="stats-table model-stats-table">
                                <tr><th>Metric</th><th>Mean</th><th>Std</th></tr>
                                ${crossValidationRowsHtml(data)}
                            </table>
                        </div>` : '<p>No cross-validation data available</p>';
                    
                    // Build feature selection table HTML
                    const featureSelectionTableHtml = data.feature_selection_info ? `
                        <div class="model-stats-table-wrapper">
                            <table class="stats-table model-stats-table">
                                <tr><th>Property</th><th>Value</th></tr>
                                <tr><td>Method</td><td>${data.feature_selection_info.method || 'N/A'}</td></tr>
                                ${data.feature_selection_info.targets ? `<tr><td>Targets</td><td>${escapeHtml(data.feature_selection_info.targets)}</td></tr>` : ''}
                                ${data.feature_selection_info.k_requested ? `<tr><td>K Requested</td><td>${data.feature_selection_info.k_requested}</td></tr>` : ''}
                                <tr><td>Original Features</td><td>${data.feature_selection_info.original_count ?? 'N/A'}</td></tr>
                                <tr><td>Selected Features</td><td>${data.feature_selection_info.selected_count ?? 'N/A'}</td></tr>
                                ${data.feature_selection_info.selected_features && data.feature_selection_info.selected_features.length > 0 ? 
                                    `<tr><td colspan="2"><strong>Selected Feature Names:</strong><br>${escapeHtml(data.feature_selection_info.selected_features.join(', '))}</td></tr>` : ''}
                            </table>
                        </div>` : (Array.isArray(data.skipped_options) && data.skipped_options.length > 0 ? `<p class="field-note">${escapeHtml(data.skipped_options.map(o => `${o.option}: ${o.reason}`).join('. '))}.</p>` : '<p>No feature selection data available</p>');
                    
                    // Build outlier handling table HTML
                    const outlierHandlingTableHtml = data.outlier_info ? `
                        <div class="model-stats-table-wrapper">
                            <table class="stats-table model-stats-table">
                                <tr><th>Property</th><th>Value</th></tr>
                                <tr><td>Method</td><td>${data.outlier_info.method || 'N/A'}</td></tr>
                                <tr><td>Action</td><td>${data.outlier_info.action || 'N/A'}</td></tr>
                                <tr><td>Outliers Detected</td><td>${data.outlier_info.n_outliers || 0}</td></tr>
                                <tr><td>Original Samples</td><td>${data.outlier_info.original_samples ?? 'N/A'}</td></tr>
                                <tr><td>Remaining Samples</td><td>${data.outlier_info.remaining_samples ?? 'N/A'}</td></tr>
                            </table>
                        </div>` : '<p>No outlier handling data available</p>';
                    
                    NumericResultDiv.innerHTML = `
                    ${renderRunNotes(data)}
                    <div class="resultValues">
                        <div style="display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start;">
                            <div style="flex: 1; min-width: 300px;">
                                ${performanceHead('Performance', data)}
                                ${allDownloadsLine(data)}
                                <div class="download-buttons download-row">
                                    <a class="downloadperformanceButton export-button" href="/download/model_performance.xlsx?download_name=${encodeURIComponent(performanceDownloadName)}${resultQuery()}" onclick="return downloadFile('model_performance.xlsx', '${performanceDownloadName}')">Performance XLSX</a>
                                    <a class="export-button" href="/download/visualizations.pdf?download_name=${encodeURIComponent(visualizationsDownloadName)}${resultQuery()}" onclick="return downloadFile('visualizations.pdf', '${visualizationsDownloadName}')">Graphics PDF</a>
                                    ${runFileButtons(data)}
                                    ${crossValidationButton}
                                </div>
                                <div class="model-stats-table-wrapper">
                                    <table class="stats-table model-stats-table performance-table">
                                        <tr><th>Value</th><th>Training</th><th>Test</th><th class="delta-col">Δ (Training − Test)</th></tr>
                                        <tr> <td>n</td> <td>${data.train_n != null ? data.train_n : 'N/A'}</td> <td>${data.test_n != null ? data.test_n : 'N/A'}</td> <td class="delta-col"></td> </tr>
                                        <tr> <td>R²</td> <td>${minusSign(data.trainscore)}</td> <td>${minusSign(data.valscore)}</td> <td class="delta-col">${formatDelta(data.trainscore, data.valscore)}</td> </tr>
                                        <tr> <td>RMSE</td> <td>${data.trainrmse}  ${unitStr}</td> <td>${data.valrmse}  ${unitStr}</td> <td class="delta-col">${formatDelta(data.trainrmse, data.valrmse, unitStr)}</td> </tr>
                                        ${data.trainrmsestd && data.trainrmsestd !== 'N/A' && data.valrmsestd && data.valrmsestd !== 'N/A' ? `<tr> <td>RMSE σ</td> <td>${data.trainrmsestd}  ${unitStr}</td> <td>${data.valrmsestd}  ${unitStr}</td> <td class="delta-col">${formatDelta(data.trainrmsestd, data.valrmsestd, unitStr)}</td> </tr>` : ''}
                                        <tr> <td>MAE</td> <td>${data.trainmae}  ${unitStr}</td> <td>${data.valmae} ${unitStr}</td> <td class="delta-col">${formatDelta(data.trainmae, data.valmae, unitStr)}</td> </tr>
                                        ${data.trainmaestd && data.trainmaestd !== 'N/A' && data.valmaestd && data.valmaestd !== 'N/A' ? `<tr> <td>MAE σ</td> <td>${data.trainmaestd}  ${unitStr}</td> <td>${data.valmaestd} ${unitStr}</td> <td class="delta-col">${formatDelta(data.trainmaestd, data.valmaestd, unitStr)}</td> </tr>` : ''}
                                    </table>
                                </div>
                            </div>
                            <div style="flex: 1; min-width: 300px;">
                                ${currentMode === 'simple' ? `
                                <h3 style="margin: 0; margin-bottom: 10px;">Hyperparameters</h3>
                                <div class="model-stats-table-wrapper">
                                    ${hyperparameterTableHtml}
                                </div>
                                ` : `
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; gap: 12px;">
                                    <h3 style="margin: 0;">Additional Information</h3>
                                    <div style="display: flex; align-items: center; gap: 8px;">
                                        <label for="${currentMode === 'advanced' ? 'advancedAdditionalTableToggle' : 'automlAdditionalTableToggle'}" style="margin: 0; white-space: nowrap;">Select:</label>
                                        <select id="${currentMode === 'advanced' ? 'advancedAdditionalTableToggle' : 'automlAdditionalTableToggle'}" style="margin: 0; width: 200px; padding: 4px 8px;">
                                            <option value="hyperparameters">Hyperparameters</option>
                                            <option value="crossvalidation" ${data.cross_validation_summary && data.cross_validation_summary.length > 0 ? '' : 'disabled'}>Cross Validation</option>
                                            <option value="featureselection" ${data.feature_selection_info ? '' : 'disabled'}>Feature Selection</option>
                                            <option value="outlierhandling" ${data.outlier_info ? '' : 'disabled'}>Outlier Handling</option>
                                        </select>
                                    </div>
                                </div>
                                <div id="${currentMode === 'advanced' ? 'advancedAdditionalTableContent' : 'automlAdditionalTableContent'}">
                                    ${hyperparameterTableHtmlWithWrapper}
                                </div>
                                `}
                            </div>
                        </div>
                            <br>
                            <br>
                        </div>

                    <div class="result-graphic-row-train-test" style="display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start;">
                        <div class="result-graphic-box" style="flex: 1; min-width: 320px;">
                            <h4 style="margin: 0 0 8px 0; font-size: 1.1rem;">Visualization 1</h4>
                            <label class="sr-only" for="${currentMode === 'simple' ? 'regressionVisualSelector' : currentMode === 'advanced' ? 'advancedRegressionVisualSelector' : 'automlRegressionVisualSelector'}">Select visualization</label>
                            <select id="${currentMode === 'simple' ? 'regressionVisualSelector' : currentMode === 'advanced' ? 'advancedRegressionVisualSelector' : 'automlRegressionVisualSelector'}" style="max-width: 360px;">
                                ${regressionVisualsClean
                                    .map((visual) => `<option value="${visual.file}">${visual.label}</option>`)
                                    .join('')}
                            </select>
                            <label for="${currentMode === 'simple' ? 'imageSelector' : currentMode === 'advanced' ? 'advancedImageSelector' : 'automlImageSelector'}">Select target</label>
                            <select id="${currentMode === 'simple' ? 'imageSelector' : currentMode === 'advanced' ? 'advancedImageSelector' : 'automlImageSelector'}"></select>
                            <br><br>
                            <img id="${currentMode === 'simple' ? 'targetGraphic' : currentMode === 'advanced' ? 'advancedTargetGraphic' : 'automlTargetGraphic'}" class="result-graphic" src='/user-visualizations/target_plot_1${currentMode === 'advanced' ? '_advanced' : ''}.png?t=${new Date().getTime()}${resultQuery()}' alt="">
                        </div>
                        <div class="result-graphic-box" style="flex: 1; min-width: 320px;">
                            <h4 style="margin: 0 0 8px 0; font-size: 1.1rem;">Visualization 2</h4>
                            <label class="sr-only" for="${currentMode === 'simple' ? 'regressionVisualSelector2' : currentMode === 'advanced' ? 'advancedRegressionVisualSelector2' : 'automlRegressionVisualSelector2'}">Select visualization</label>
                            <select id="${currentMode === 'simple' ? 'regressionVisualSelector2' : currentMode === 'advanced' ? 'advancedRegressionVisualSelector2' : 'automlRegressionVisualSelector2'}" style="max-width: 360px;">
                                ${regressionVisualsClean
                                    .map((visual) => `<option value="${visual.file}">${visual.label}</option>`)
                                    .join('')}
                            </select>
                            <label for="${currentMode === 'simple' ? 'imageSelector2' : currentMode === 'advanced' ? 'advancedImageSelector2' : 'automlImageSelector2'}">Select target</label>
                            <select id="${currentMode === 'simple' ? 'imageSelector2' : currentMode === 'advanced' ? 'advancedImageSelector2' : 'automlImageSelector2'}"></select>
                            <br><br>
                            <img id="${currentMode === 'simple' ? 'targetGraphic2' : currentMode === 'advanced' ? 'advancedTargetGraphic2' : 'automlTargetGraphic2'}" class="result-graphic" src='/user-visualizations/target_plot_1${currentMode === 'advanced' ? '_advanced' : ''}.png?t=${new Date().getTime()}${resultQuery()}' alt="">
                        </div>
                    </div>
                    <div><br></div>
                    </div>


                    `;
                    // No table toggle needed for Simple Modeling page - hyperparameters are displayed directly
                    
                    // Set up table toggle event listeners for advanced/automl modes (multiple targets)
                    if (currentMode === 'advanced' || currentMode === 'automl') {
                        // Store HTML strings for table switching (closure to preserve access)
                        const tableHtmls = {
                            hyperparameters: hyperparameterTableHtmlWithWrapper,
                            crossvalidation: cvTableHtml,
                            featureselection: featureSelectionTableHtml,
                            outlierhandling: outlierHandlingTableHtml
                        };
                        
                        // Set up event listeners immediately after HTML is inserted
                        const toggleId = currentMode === 'advanced' ? 'advancedAdditionalTableToggle' : 'automlAdditionalTableToggle';
                        const contentId = currentMode === 'advanced' ? 'advancedAdditionalTableContent' : 'automlAdditionalTableContent';
                        
                        const tableToggle = document.getElementById(toggleId);
                        const tableContent = document.getElementById(contentId);
                        if (tableToggle && tableContent) {
                            tableToggle.addEventListener('change', function() {
                                const selectedValue = this.value;
                                if (tableHtmls[selectedValue]) {
                                    tableContent.innerHTML = tableHtmls[selectedValue];
                                }
                            });
                        }
                    }
                    
                    // Populate dropdowns and wire two side-by-side visualization panels (multiple targets)
                    // Always re-query after innerHTML: a static placeholder div may have had the same id before replace.
                    imageSelector = document.getElementById("imageSelector") ||
                        document.getElementById("advancedImageSelector") ||
                        document.getElementById("automlImageSelector");
                    const imageSelector2 = document.getElementById(currentMode === 'simple' ? 'imageSelector2' : currentMode === 'advanced' ? 'advancedImageSelector2' : 'automlImageSelector2');
                    const targetGraphicId = currentMode === 'simple' ? 'targetGraphic' : currentMode === 'advanced' ? 'advancedTargetGraphic' : 'automlTargetGraphic';
                    const targetGraphicId2 = currentMode === 'simple' ? 'targetGraphic2' : currentMode === 'advanced' ? 'advancedTargetGraphic2' : 'automlTargetGraphic2';
                    const visualSelectorId = currentMode === 'simple' ? 'regressionVisualSelector' : currentMode === 'advanced' ? 'advancedRegressionVisualSelector' : 'automlRegressionVisualSelector';
                    const visualSelectorId2 = currentMode === 'simple' ? 'regressionVisualSelector2' : currentMode === 'advanced' ? 'advancedRegressionVisualSelector2' : 'automlRegressionVisualSelector2';
                    let targetGraphic = document.getElementById(targetGraphicId);
                    let targetGraphic2 = document.getElementById(targetGraphicId2);
                    const regressionVisualSelector = document.getElementById(visualSelectorId);
                    const regressionVisualSelector2 = document.getElementById(visualSelectorId2);

                    if (imageSelector && Array.isArray(data.predictors)) {
                        data.predictors.forEach((predictor, index) => {
                            const option = document.createElement("option");
                            option.value = index + 1;
                            option.textContent = predictor.split('/').pop();
                            imageSelector.appendChild(option);
                            if (imageSelector2) {
                                const option2 = document.createElement("option");
                                option2.value = index + 1;
                                option2.textContent = predictor.split('/').pop();
                                imageSelector2.appendChild(option2);
                            }
                        });
                    } else {
                        console.error('Regression multi-target: target <select> not found after render (check duplicate ids).');
                    }

                    const buildRegressionGraphicUrl = (selectedVisual, selectedImage) => {
                        const visualObj = regressionVisuals.find(v => v.file === selectedVisual);
                        const _visualType = visualObj ? visualObj.type : 'default';
                        const perTargetBases = ['target_plot', 'target_plot_pred_actual', 'target_plot_residuals'];
                        const base = selectedVisual.replace(/_advanced$/, '');
                        const suffix = selectedVisual.endsWith('_advanced') ? '_advanced' : '';
                        if (perTargetBases.includes(base)) {
                            return withApiRoot(`/user-visualizations/${base}_${selectedImage}${suffix}.png?t=${Date.now()}${resultQuery()}`);
                        }
                        let filename = selectedVisual;
                        if (!filename.includes('.png')) {
                            filename = filename.endsWith('_advanced') ? `${filename}.png` : `${filename}.png`;
                        }
                        return withApiRoot(`/user-visualizations/${filename}?t=${Date.now()}${resultQuery()}`);
                    };

                    const updateRegressionGraphic = (panel) => {
                        const sel = panel === 1 ? regressionVisualSelector : regressionVisualSelector2;
                        const imgSel = panel === 1 ? imageSelector : imageSelector2;
                        const img = panel === 1 ? targetGraphic : targetGraphic2;
                        if (!img) return;
                        const selectedVisual = sel ? sel.value : 'target_plot';
                        const selectedImage = imgSel ? imgSel.value : '1';
                        img.src = buildRegressionGraphicUrl(selectedVisual, selectedImage);
                        img.alt = resultGraphicText(sel, run, imgSel && imgSel.selectedIndex >= 0 ? imgSel.options[imgSel.selectedIndex].text : '');
                    };
                    if (targetGraphic) targetGraphic.onerror = function() { console.error('Failed to load graphic:', this.src); };
                    if (targetGraphic2) targetGraphic2.onerror = function() { console.error('Failed to load graphic:', this.src); };

                    const defaultPa = regressionVisualsClean.find(v => v.label.includes('Predicted vs Actual') && !v.label.includes('combined'))?.file;
                    const defaultRes = regressionVisualsClean.find(v => v.label.includes('Test Residuals'))?.file;
                    if (defaultPa && regressionVisualSelector) regressionVisualSelector.value = defaultPa;
                    if (defaultRes && regressionVisualSelector2) regressionVisualSelector2.value = defaultRes;
                    if (imageSelector) imageSelector.addEventListener("change", () => updateRegressionGraphic(1));
                    if (regressionVisualSelector) regressionVisualSelector.addEventListener("change", () => updateRegressionGraphic(1));
                    if (imageSelector2) imageSelector2.addEventListener("change", () => updateRegressionGraphic(2));
                    if (regressionVisualSelector2) regressionVisualSelector2.addEventListener("change", () => updateRegressionGraphic(2));
                    updateRegressionGraphic(1);
                    updateRegressionGraphic(2);
                }

                //when only one target to display 
                //there is no dropdown to select which target's graphic to display 
                //and SHAP graphic can be displayed
                else{
                    const allRegressionVisualsSingle = data.regression_visuals || [
                        { label: 'Predicted vs Actual + Residuals', file: 'target_plot' },
                    ];
                    
                    // The server lists the graphics of the reported model alone.
                    const regressionVisuals = allRegressionVisualsSingle;
                    // Remove "Baseline" and any combined-view options for Simple Modeling page
                    const regressionVisualsClean = regressionVisuals
                        .filter(v => !/combined/i.test(v.label || ''))
                        .map(v => ({
                            ...v,
                            label: (v.label || '').replace(/\s*-\s*Baseline\s*$/i, '').replace(/\s*-\s*DiGiTerra(\s+(AutoML|Advanced Modeling|Advanced))?\s*$/i, '').trim()
                        }));
                    // Build hyperparameter table HTML for single target using merged hyperparameters (without wrapper for Simple Modeling page)
                    const hyperparameterTableHtmlSingle = Object.keys(allHyperparameters).length > 0 ? `
                        <table class="stats-table model-stats-table">
                            <tr><th>Hyperparameter</th><th>Value</th></tr>
                            ${Object.entries(allHyperparameters).map(hyperparameterRowHtml).join('')}
                        </table>` : '<p>No hyperparameters to display</p>';
                    
                    // Build hyperparameter table HTML for single target with wrapper for Advanced Modeling page
                    const hyperparameterTableHtmlSingleWithWrapper = Object.keys(allHyperparameters).length > 0 ? `
                        <div class="model-stats-table-wrapper">
                            <table class="stats-table model-stats-table">
                                <tr><th>Hyperparameter</th><th>Value</th></tr>
                                ${Object.entries(allHyperparameters).map(hyperparameterRowHtml).join('')}
                            </table>
                        </div>` : '<p>No hyperparameters to display</p>';
                    
                    // Build cross validation table HTML for single target
                    const cvTableHtmlSingle = data.cross_validation_summary && data.cross_validation_summary.length > 0 ? `
                        <div class="model-stats-table-wrapper">
                            <table class="stats-table model-stats-table">
                                <tr><th>Metric</th><th>Mean</th><th>Std</th></tr>
                                ${crossValidationRowsHtml(data)}
                            </table>
                        </div>` : '<p>No cross-validation data available</p>';
                    
                    // Build feature selection table HTML for single target
                    const featureSelectionTableHtmlSingle = data.feature_selection_info ? `
                        <div class="model-stats-table-wrapper">
                            <table class="stats-table model-stats-table">
                                <tr><th>Property</th><th>Value</th></tr>
                                <tr><td>Method</td><td>${data.feature_selection_info.method || 'N/A'}</td></tr>
                                ${data.feature_selection_info.targets ? `<tr><td>Targets</td><td>${escapeHtml(data.feature_selection_info.targets)}</td></tr>` : ''}
                                ${data.feature_selection_info.k_requested ? `<tr><td>K Requested</td><td>${data.feature_selection_info.k_requested}</td></tr>` : ''}
                                <tr><td>Original Features</td><td>${data.feature_selection_info.original_count ?? 'N/A'}</td></tr>
                                <tr><td>Selected Features</td><td>${data.feature_selection_info.selected_count ?? 'N/A'}</td></tr>
                                ${data.feature_selection_info.selected_features && data.feature_selection_info.selected_features.length > 0 ? 
                                    `<tr><td colspan="2"><strong>Selected Feature Names:</strong><br>${escapeHtml(data.feature_selection_info.selected_features.join(', '))}</td></tr>` : ''}
                            </table>
                        </div>` : (Array.isArray(data.skipped_options) && data.skipped_options.length > 0 ? `<p class="field-note">${escapeHtml(data.skipped_options.map(o => `${o.option}: ${o.reason}`).join('. '))}.</p>` : '<p>No feature selection data available</p>');
                    
                    // Build outlier handling table HTML for single target
                    const outlierHandlingTableHtmlSingle = data.outlier_info ? `
                        <div class="model-stats-table-wrapper">
                            <table class="stats-table model-stats-table">
                                <tr><th>Property</th><th>Value</th></tr>
                                <tr><td>Method</td><td>${data.outlier_info.method || 'N/A'}</td></tr>
                                <tr><td>Action</td><td>${data.outlier_info.action || 'N/A'}</td></tr>
                                <tr><td>Outliers Detected</td><td>${data.outlier_info.n_outliers || 0}</td></tr>
                                <tr><td>Original Samples</td><td>${data.outlier_info.original_samples ?? 'N/A'}</td></tr>
                                <tr><td>Remaining Samples</td><td>${data.outlier_info.remaining_samples ?? 'N/A'}</td></tr>
                            </table>
                        </div>` : '<p>No outlier handling data available</p>';
                    
                    NumericResultDiv.innerHTML = `
                ${renderRunNotes(data)}
                <div class="resultValues">
                    <div style="display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start;">
                        <div style="flex: 1; min-width: 300px;">
                            ${performanceHead('Performance', data)}
                            ${allDownloadsLine(data)}
                            <div class="download-buttons download-row">
                                <a class="downloadperformanceButton export-button" href="/download/model_performance.xlsx?download_name=${encodeURIComponent(performanceDownloadName)}${resultQuery()}" onclick="return downloadFile('model_performance.xlsx', '${performanceDownloadName}')">Performance XLSX</a>
                                <a class="export-button" href="/download/visualizations.pdf?download_name=${encodeURIComponent(visualizationsDownloadName)}${resultQuery()}" onclick="return downloadFile('visualizations.pdf', '${visualizationsDownloadName}')">Graphics PDF</a>
                                ${runFileButtons(data)}
                                ${crossValidationButton}
                            </div>
                            <div class="model-stats-table-wrapper">
                                <table class="stats-table model-stats-table performance-table">
                                    <tr><th>Value</th><th>Training</th><th>Test</th><th class="delta-col">Δ (Training − Test)</th></tr>
                                    <tr> <td>n</td> <td>${data.train_n != null ? data.train_n : 'N/A'}</td> <td>${data.test_n != null ? data.test_n : 'N/A'}</td> <td class="delta-col"></td> </tr>
                                    <tr> <td>R²</td> <td>${minusSign(data.trainscore)}</td> <td>${minusSign(data.valscore)}</td> <td class="delta-col">${formatDelta(data.trainscore, data.valscore)}</td> </tr>
                                    <tr> <td>RMSE</td> <td>${data.trainrmse} ${unitStr}</td> <td>${data.valrmse}  ${unitStr}</td> <td class="delta-col">${formatDelta(data.trainrmse, data.valrmse, unitStr)}</td> </tr>
                                    ${data.trainrmsestd && data.trainrmsestd !== 'N/A' && data.valrmsestd && data.valrmsestd !== 'N/A' ? `<tr> <td>RMSE σ</td> <td>${data.trainrmsestd} ${unitStr}</td> <td>${data.valrmsestd}  ${unitStr}</td> <td class="delta-col">${formatDelta(data.trainrmsestd, data.valrmsestd, unitStr)}</td> </tr>` : ''}
                                    <tr> <td>MAE</td> <td>${data.trainmae} ${unitStr}</td> <td>${data.valmae} ${unitStr}</td> <td class="delta-col">${formatDelta(data.trainmae, data.valmae, unitStr)}</td> </tr>
                                    ${data.trainmaestd && data.trainmaestd !== 'N/A' && data.valmaestd && data.valmaestd !== 'N/A' ? `<tr> <td>MAE σ</td> <td>${data.trainmaestd} ${unitStr}</td> <td>${data.valmaestd} ${unitStr}</td> <td class="delta-col">${formatDelta(data.trainmaestd, data.valmaestd, unitStr)}</td> </tr>` : ''}
                                </table>
                            </div>
                        </div>
                        <div style="flex: 1; min-width: 300px;">
                            ${currentMode === 'simple' ? `
                            <h3 style="margin: 0; margin-bottom: 10px;">Hyperparameters</h3>
                            <div class="model-stats-table-wrapper">
                                ${hyperparameterTableHtmlSingle}
                            </div>
                            ` : `
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; gap: 12px;">
                                <h3 style="margin: 0;">Additional Information</h3>
                                <div style="display: flex; align-items: center; gap: 8px;">
                                    <label for="${currentMode === 'advanced' ? 'advancedAdditionalTableToggleSingle' : 'automlAdditionalTableToggleSingle'}" style="margin: 0; white-space: nowrap;">Select:</label>
                                    <select id="${currentMode === 'advanced' ? 'advancedAdditionalTableToggleSingle' : 'automlAdditionalTableToggleSingle'}" style="margin: 0; width: 200px; padding: 4px 8px;">
                                        <option value="hyperparameters">Hyperparameters</option>
                                        <option value="crossvalidation" ${data.cross_validation_summary && data.cross_validation_summary.length > 0 ? '' : 'disabled'}>Cross Validation</option>
                                        <option value="featureselection" ${data.feature_selection_info ? '' : 'disabled'}>Feature Selection</option>
                                        <option value="outlierhandling" ${data.outlier_info ? '' : 'disabled'}>Outlier Handling</option>
                                    </select>
                                </div>
                            </div>
                            <div id="${currentMode === 'advanced' ? 'advancedAdditionalTableContentSingle' : 'automlAdditionalTableContentSingle'}">
                                ${hyperparameterTableHtmlSingleWithWrapper}
                            </div>
                            `}
                        </div>
                    </div>
                        <br>
                        <br>
                    </div>

                    <div class="result-graphic-row-train-test" style="display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start;">
                        <div class="result-graphic-box" style="flex: 1; min-width: 320px;">
                            <h4 style="margin: 0 0 8px 0; font-size: 1.1rem;">Visualization 1</h4>
                            <label class="sr-only" for="regressionVisualSelector">Select visualization</label>
                            <select id="regressionVisualSelector" style="max-width: 360px;">
                                ${regressionVisualsClean
                                    .map((visual) => `<option value="${visual.file}">${visual.label}</option>`)
                                    .join('')}
                            </select>
                            <br><br>
                            <img id="targetGraphic" class="result-graphic" src='/user-visualizations/target_plot_1.png?t=${new Date().getTime()}${resultQuery()}' alt="">
                        </div>
                        <div class="result-graphic-box" style="flex: 1; min-width: 320px;">
                            <h4 style="margin: 0 0 8px 0; font-size: 1.1rem;">Visualization 2</h4>
                            <label class="sr-only" for="regressionVisualSelector2">Select visualization</label>
                            <select id="regressionVisualSelector2" style="max-width: 360px;">
                                ${regressionVisualsClean
                                    .map((visual) => `<option value="${visual.file}">${visual.label}</option>`)
                                    .join('')}
                            </select>
                            <br><br>
                            <img id="targetGraphic2" class="result-graphic" src='/user-visualizations/target_plot_1.png?t=${new Date().getTime()}${resultQuery()}' alt="">
                        </div>
                    </div>
                    <div><br></div>
                </div>


                `;
                // No table toggle needed for Simple Modeling page - hyperparameters are displayed directly
                
                // Set up table toggle event listeners for advanced/automl modes (single target)
                if (currentMode === 'advanced' || currentMode === 'automl') {
                    // Store HTML strings for table switching (closure to preserve access)
                    const tableHtmlsSingle = {
                        hyperparameters: hyperparameterTableHtmlSingleWithWrapper,
                        crossvalidation: cvTableHtmlSingle,
                        featureselection: featureSelectionTableHtmlSingle,
                        outlierhandling: outlierHandlingTableHtmlSingle
                    };
                    
                    // Set up event listeners immediately after HTML is inserted
                    const toggleId = currentMode === 'advanced' ? 'advancedAdditionalTableToggleSingle' : 'automlAdditionalTableToggleSingle';
                    const contentId = currentMode === 'advanced' ? 'advancedAdditionalTableContentSingle' : 'automlAdditionalTableContentSingle';
                    
                    const tableToggle = document.getElementById(toggleId);
                    const tableContent = document.getElementById(contentId);
                    if (tableToggle && tableContent) {
                        tableToggle.addEventListener('change', function() {
                            const selectedValue = this.value;
                            if (tableHtmlsSingle[selectedValue]) {
                                tableContent.innerHTML = tableHtmlsSingle[selectedValue];
                            }
                        });
                    }
                }
                
                const regressionVisualSelector = document.getElementById("regressionVisualSelector");
                const regressionVisualSelector2 = document.getElementById("regressionVisualSelector2");
                const targetGraphic = document.getElementById("targetGraphic");
                const targetGraphic2 = document.getElementById("targetGraphic2");
                const buildSingleTargetUrl = (selectedVisual) => {
                    const perTargetBases = ['target_plot', 'target_plot_pred_actual', 'target_plot_residuals'];
                    const base = selectedVisual.replace(/_advanced$/, '');
                    const suffix = selectedVisual.endsWith('_advanced') ? '_advanced' : '';
                    if (perTargetBases.includes(base)) {
                        return withApiRoot(`/user-visualizations/${base}_1${suffix}.png?t=${Date.now()}${resultQuery()}`);
                    }
                    let filename = selectedVisual;
                    if (!filename.includes('.png')) {
                        filename = filename.endsWith('_advanced') ? `${filename}.png` : `${filename}.png`;
                    }
                    return withApiRoot(`/user-visualizations/${filename}?t=${Date.now()}${resultQuery()}`);
                };
                const updateSingleTargetGraphic = (panel) => {
                    const sel = panel === 1 ? regressionVisualSelector : regressionVisualSelector2;
                    const img = panel === 1 ? targetGraphic : targetGraphic2;
                    if (!sel || !img) return;
                    img.src = buildSingleTargetUrl(sel.value);
                    img.alt = resultGraphicText(sel, run, targetNameOf(data));
                };
                const defaultPaSingle = regressionVisualsClean.find(v => v.label.includes('Predicted vs Actual') && !v.label.includes('combined'))?.file;
                const defaultResSingle = regressionVisualsClean.find(v => v.label.includes('Test Residuals'))?.file;
                if (defaultPaSingle && regressionVisualSelector) regressionVisualSelector.value = defaultPaSingle;
                if (defaultResSingle && regressionVisualSelector2) regressionVisualSelector2.value = defaultResSingle;
                if (regressionVisualSelector) regressionVisualSelector.addEventListener("change", () => updateSingleTargetGraphic(1));
                if (regressionVisualSelector2) regressionVisualSelector2.addEventListener("change", () => updateSingleTargetGraphic(2));
                if (targetGraphic) targetGraphic.onerror = function() { console.error('Failed to load graphic:', this.src); };
                if (targetGraphic2) targetGraphic2.onerror = function() { console.error('Failed to load graphic:', this.src); };
                updateSingleTargetGraphic(1);
                updateSingleTargetGraphic(2);
                }

                // <img src='${data.ActVpredval}?t=${new Date().getTime()}' style="width: 70%; height: auto;">
                //     <div><br></div>
            }

            //Classifier Output
            else if (selectedOutputType === 'Classifier'){
                // Ensure results container is visible (using mode-specific container already defined)
                if (resultsContainer) {
                    resultsContainer.style.display = 'block';
                    resultsContainer.style.visibility = 'visible';
                    resultsContainer.classList.remove('hidden');
                }
                // Hide placeholder and show results (using mode-specific placeholder already defined)
                if (resultsPlaceholder) resultsPlaceholder.style.display = 'none';
                if (ClassifierResultDiv) ClassifierResultDiv.classList.remove('hidden')
                
                // Build hyperparameter table HTML
                const hyperparameterTableHtml = Object.keys(allHyperparameters).length > 0 ? `
                    <table class="stats-table model-stats-table">
                        <tr><th>Hyperparameter</th><th>Value</th></tr>
                        ${Object.entries(allHyperparameters).map(hyperparameterRowHtml).join('')}
                    </table>` : '<p>No hyperparameters to display</p>';
                
                // Build cross validation table HTML
                const cvTableHtml = data.cross_validation_summary && data.cross_validation_summary.length > 0 ? `
                    <div class="model-stats-table-wrapper">
                        <table class="stats-table model-stats-table">
                            <tr><th>Metric</th><th>Mean</th><th>Std</th></tr>
                            ${crossValidationRowsHtml(data)}
                        </table>
                    </div>` : '<p>No cross-validation data available</p>';
                
                // Build feature selection table HTML
                const featureSelectionTableHtml = data.feature_selection_info ? `
                    <div class="model-stats-table-wrapper">
                        <table class="stats-table model-stats-table">
                            <tr><th>Property</th><th>Value</th></tr>
                            <tr><td>Method</td><td>${data.feature_selection_info.method || 'N/A'}</td></tr>
                            ${data.feature_selection_info.targets ? `<tr><td>Targets</td><td>${escapeHtml(data.feature_selection_info.targets)}</td></tr>` : ''}
                            ${data.feature_selection_info.k_requested ? `<tr><td>K Requested</td><td>${data.feature_selection_info.k_requested}</td></tr>` : ''}
                            <tr><td>Original Features</td><td>${data.feature_selection_info.original_count ?? 'N/A'}</td></tr>
                            <tr><td>Selected Features</td><td>${data.feature_selection_info.selected_count ?? 'N/A'}</td></tr>
                            ${data.feature_selection_info.selected_features && data.feature_selection_info.selected_features.length > 0 ? 
                                `<tr><td colspan="2"><strong>Selected Feature Names:</strong><br>${escapeHtml(data.feature_selection_info.selected_features.join(', '))}</td></tr>` : ''}
                        </table>
                    </div>` : (Array.isArray(data.skipped_options) && data.skipped_options.length > 0 ? `<p class="field-note">${escapeHtml(data.skipped_options.map(o => `${o.option}: ${o.reason}`).join('. '))}.</p>` : '<p>No feature selection data available</p>');
                
                // Build outlier handling table HTML
                const outlierHandlingTableHtml = data.outlier_info ? `
                    <div class="model-stats-table-wrapper">
                        <table class="stats-table model-stats-table">
                            <tr><th>Property</th><th>Value</th></tr>
                            <tr><td>Method</td><td>${data.outlier_info.method || 'N/A'}</td></tr>
                            <tr><td>Action</td><td>${data.outlier_info.action || 'N/A'}</td></tr>
                            <tr><td>Outliers Detected</td><td>${data.outlier_info.n_outliers || 0}</td></tr>
                            <tr><td>Original Samples</td><td>${data.outlier_info.original_samples ?? 'N/A'}</td></tr>
                            <tr><td>Remaining Samples</td><td>${data.outlier_info.remaining_samples ?? 'N/A'}</td></tr>
                        </table>
                    </div>` : '<p>No outlier handling data available</p>';
                
                // Check if advanced options were used
                const _hasAdvancedOptions = data.feature_selection_info || data.outlier_info;
                
                ClassifierResultDiv.innerHTML = ` 
                ${renderRunNotes(data)}
                <div class="resultValues">
                    <div style="display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start;">
                        <div style="flex: 1; min-width: 300px;">
                            ${performanceHead('Performance', data)}
                            ${allDownloadsLine(data)}
                            <div class="download-buttons download-row">
                                <a class="downloadperformanceButton export-button" href="/download/model_performance.xlsx?download_name=${encodeURIComponent(performanceDownloadName)}${resultQuery()}" onclick="return downloadFile('model_performance.xlsx', '${performanceDownloadName}')">Performance XLSX</a>
                                <a class="export-button" href="/download/visualizations.pdf?download_name=${encodeURIComponent(visualizationsDownloadName)}${resultQuery()}" onclick="return downloadFile('visualizations.pdf', '${visualizationsDownloadName}')">Graphics PDF</a>
                                ${runFileButtons(data)}
                            </div>
                            <div class="model-stats-table-wrapper">
                                <table class="stats-table model-stats-table performance-table">
                                    <tr><th>Value</th><th>Average</th></tr>
                                    <tr> <td>Precision (weighted)</td> <td>${data.precision}</td> </tr>
                                    <tr> <td>Recall (weighted)</td> <td>${data.recall}</td> </tr>
                                    <tr> <td>F1 (weighted)</td> <td>${data.f1score}</td> </tr>
                                    <tr> <td>Error Rate (1 − Recall)</td> <td>${Number.isFinite(parseFloat(data.recall)) ? (1 - parseFloat(data.recall)).toFixed(3) : ''}</td> </tr>
                                    <tr> <td>Support (weighted)</td> <td>${data.support}</td> </tr>
                                    <tr> <td>Precision (macro)</td> <td>${data.macro_precision}</td> </tr>
                                    <tr> <td>Recall (macro)</td> <td>${data.macro_recall}</td> </tr>
                                    <tr> <td>F1 (macro)</td> <td>${data.macro_f1score}</td> </tr>
                                    <tr> <td>Support (macro)</td> <td>${data.macro_support}</td> </tr>
                                    <tr> <td>Accuracy</td> <td>${data.accuracy}</td> </tr>
                                </table>
                            </div>
                        </div>
                        <div style="flex: 1; min-width: 300px;">
                            ${currentMode === 'simple' ? `
                            <h3 style="margin: 0; margin-bottom: 10px;">Hyperparameters</h3>
                            <div class="model-stats-table-wrapper">
                                ${hyperparameterTableHtml}
                            </div>
                            ` : `
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; gap: 12px;">
                                <h3 style="margin: 0;">Additional Information</h3>
                                <div style="display: flex; align-items: center; gap: 8px;">
                                    <label for="${currentMode === 'advanced' ? 'advancedClassifierAdditionalTableToggle' : 'automlClassifierAdditionalTableToggle'}" style="margin: 0; white-space: nowrap;">Select:</label>
                                    <select id="${currentMode === 'advanced' ? 'advancedClassifierAdditionalTableToggle' : 'automlClassifierAdditionalTableToggle'}" style="margin: 0; width: 200px; padding: 4px 8px;">
                                        <option value="hyperparameters">Hyperparameters</option>
                                        <option value="crossvalidation" ${data.cross_validation_summary && data.cross_validation_summary.length > 0 ? '' : 'disabled'}>Cross Validation</option>
                                        <option value="featureselection" ${data.feature_selection_info ? '' : 'disabled'}>Feature Selection</option>
                                        <option value="outlierhandling" ${data.outlier_info ? '' : 'disabled'}>Outlier Handling</option>
                                    </select>
                                </div>
                            </div>
                            <div id="${currentMode === 'advanced' ? 'advancedClassifierAdditionalTableContent' : 'automlClassifierAdditionalTableContent'}">
                                <div class="model-stats-table-wrapper">
                                    ${hyperparameterTableHtml}
                                </div>
                            </div>
                            `}
                        </div>
                    </div>
                    <br>
                    <br>
                </div>

                <h3>Graphics</h3>
                <div class="result-graphic-row-train-test" style="display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start;">
                    <div class="result-graphic-box" style="flex: 1; min-width: 320px;">
                        <h4 style="margin: 0 0 8px 0; font-size: 1.1rem;">Visualization 1</h4>
                        <label class="sr-only" for="classifierImageSelector">Select visualization</label>
                        <select id="classifierImageSelector">
                            <option value="confusion_matrix">Confusion Matrix (Test)</option>
                            <option value="roc_curve">ROC Curve (micro)</option>
                            <option value="roc_curve_per_class">ROC Curve (per class)</option>
                            <option value="precision_recall_curve">Precision-Recall Curve</option>
                            <option value="calibration_curve">Calibration Curve</option>
                            <option value="shap_summary">SHAP Feature Importance</option>
                        </select>
                        <br><br>
                        <img id="classifierGraphic" class="result-graphic" alt="">
                    </div>
                    <div class="result-graphic-box" style="flex: 1; min-width: 320px;">
                        <h4 style="margin: 0 0 8px 0; font-size: 1.1rem;">Visualization 2</h4>
                        <label class="sr-only" for="classifierImageSelector2">Select visualization</label>
                        <select id="classifierImageSelector2">
                            <option value="roc_curve">ROC Curve (micro)</option>
                            <option value="roc_curve_per_class">ROC Curve (per class)</option>
                            <option value="confusion_matrix">Confusion Matrix (Test)</option>
                            <option value="precision_recall_curve">Precision-Recall Curve</option>
                            <option value="calibration_curve">Calibration Curve</option>
                            <option value="shap_summary">SHAP Feature Importance</option>
                        </select>
                        <br><br>
                        <img id="classifierGraphic2" class="result-graphic" alt="">
                    </div>
                </div>
                <div><br></div>
                </div>
                `
                
                // Set up table toggle event listeners for advanced/automl modes
                if (currentMode === 'advanced' || currentMode === 'automl') {
                    const tableHtmls = {
                        hyperparameters: `<div class="model-stats-table-wrapper">${hyperparameterTableHtml}</div>`,
                        crossvalidation: cvTableHtml,
                        featureselection: featureSelectionTableHtml,
                        outlierhandling: outlierHandlingTableHtml
                    };
                    
                    const toggleId = currentMode === 'advanced' ? 'advancedClassifierAdditionalTableToggle' : 'automlClassifierAdditionalTableToggle';
                    const contentId = currentMode === 'advanced' ? 'advancedClassifierAdditionalTableContent' : 'automlClassifierAdditionalTableContent';
                    
                    const tableToggle = document.getElementById(toggleId);
                    const tableContent = document.getElementById(contentId);
                    if (tableToggle && tableContent) {
                        tableToggle.addEventListener('change', function() {
                            const selectedValue = this.value;
                            if (tableHtmls[selectedValue]) {
                                tableContent.innerHTML = tableHtmls[selectedValue];
                            }
                        });
                    }
                }
                
                const classifierImageSelector = document.getElementById('classifierImageSelector');
                const classifierImageSelector2 = document.getElementById('classifierImageSelector2');
                offerGraphicsOfTheRun(data.graphics, classifierImageSelector, classifierImageSelector2);
                // The candidate comparison exists only for an AutoML run with no model named.
                if (data.model_comparison && data.model_comparison.figure) {
                    [classifierImageSelector, classifierImageSelector2].forEach((sel, i) => {
                        if (!sel) return;
                        const o = document.createElement('option');
                        o.value = 'model_comparison'; o.textContent = 'Candidate model comparison';
                        sel.insertBefore(o, sel.firstChild);
                        if (i === 1) sel.value = 'model_comparison';
                    });
                }
                const classifierGraphic = document.getElementById('classifierGraphic');
                const classifierGraphic2 = document.getElementById('classifierGraphic2');
                const classifierGraphicUrl = (value) => withApiRoot(`/user-visualizations/${value}.png?t=${Date.now()}${resultQuery()}`);
                const updateClassifierGraphic = (panel) => {
                    const sel = panel === 1 ? classifierImageSelector : classifierImageSelector2;
                    const img = panel === 1 ? classifierGraphic : classifierGraphic2;
                    if (!sel || !img) return;
                    img.src = classifierGraphicUrl(sel.value);
                    img.alt = resultGraphicText(sel, run, targetNameOf(data));
                };
                if (classifierImageSelector) classifierImageSelector.addEventListener('change', () => updateClassifierGraphic(1));
                if (classifierImageSelector2) classifierImageSelector2.addEventListener('change', () => updateClassifierGraphic(2));
                updateClassifierGraphic(1);
                updateClassifierGraphic(2);
            }

            //Cluster Output
            else if (selectedOutputType === 'Cluster'){
                // Ensure results container is visible (using mode-specific container already defined)
                if (resultsContainer) {
                    resultsContainer.style.display = 'block';
                    resultsContainer.style.visibility = 'visible';
                    resultsContainer.classList.remove('hidden');
                }
                // Hide placeholder and show results (using mode-specific placeholder already defined)
                if (resultsPlaceholder) resultsPlaceholder.style.display = 'none';
                if (ClusterResultDiv) ClusterResultDiv.classList.remove('hidden')
                
                // Build hyperparameter table HTML
                const hyperparameterTableHtml = Object.keys(allHyperparameters).length > 0 ? `
                    <table class="stats-table model-stats-table">
                        <tr><th>Hyperparameter</th><th>Value</th></tr>
                        ${Object.entries(allHyperparameters).map(hyperparameterRowHtml).join('')}
                    </table>` : '<p>No hyperparameters to display</p>';
                
                if (ClusterResultDiv) ClusterResultDiv.innerHTML = ` 
                    ${renderRunNotes(data)}
                    <div class="resultValues">
                        <div style="display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start;">
                            <div style="flex: 1; min-width: 300px;">
                                ${performanceHead('Cluster Performance', data)}
                                ${allDownloadsLine(data)}
                                <div class="download-buttons download-row">
                                    <a class="downloadperformanceButton export-button" href="${withApiRoot('/download/model_performance.xlsx')}?download_name=${encodeURIComponent(performanceDownloadName)}${resultQuery()}" onclick="return downloadFile('model_performance.xlsx', '${performanceDownloadName}')">Performance XLSX</a>
                                    <a class="export-button" href="${withApiRoot('/download/visualizations.pdf')}?download_name=${encodeURIComponent(visualizationsDownloadName)}${resultQuery()}" onclick="return downloadFile('visualizations.pdf', '${visualizationsDownloadName}')">Graphics PDF</a>
                                    ${runFileButtons(data)}
                                </div>
                                <div class="model-stats-table-wrapper">
                                    <table class="stats-table model-stats-table performance-table">
                                        <tr><th>Value</th><th>Training</th><th>Test</th><th class="delta-col">Δ (Training − Test)</th></tr>
                                        <tr> <td>Silhouette</td> <td>${minusSign(data.train_silhouette)}</td> <td>${minusSign(data.test_silhouette)}</td> <td class="delta-col">${formatDelta(data.train_silhouette, data.test_silhouette)}</td> </tr>
                                        <tr> <td>Calinski-Harabasz</td> <td>${data.train_calinski_harabasz}</td> <td>${data.test_calinski_harabasz}</td> <td class="delta-col">${formatDelta(data.train_calinski_harabasz, data.test_calinski_harabasz)}</td> </tr>
                                        <tr> <td>Davies-Bouldin</td> <td>${data.train_davies_bouldin}</td> <td>${data.test_davies_bouldin}</td> <td class="delta-col">${formatDelta(data.train_davies_bouldin, data.test_davies_bouldin)}</td> </tr>
                                    </table>
                                </div>
                                <p style="margin-top: 12px;"><strong>Best K:</strong> ${data.best_k}</p>
                            </div>
                            <div style="flex: 1; min-width: 300px;">
                                <h3 style="margin: 0; margin-bottom: 10px;">Hyperparameters</h3>
                                <div class="model-stats-table-wrapper">
                                    ${hyperparameterTableHtml}
                                </div>
                            </div>
                        </div>
                        <br>
                        <br>
                    </div>

                    <h3>Graphics</h3>
                    <div class="result-graphic-row-train-test" style="display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start;">
                        <div class="result-graphic-box" style="flex: 1; min-width: 320px;">
                            <h4 style="margin: 0 0 8px 0; font-size: 1.1rem;">Visualization 1</h4>
                            <label class="sr-only" for="clusterImageSelector">Select visualization</label>
                            <select id="clusterImageSelector">
                                <option value="cluster_pca_train">PCA (Train)</option>
                                <option value="cluster_pca_test">PCA (Test)</option>
                                <option value="cluster_silhouette">Silhouette (Train)</option>
                                <option value="cluster_sizes">Cluster sizes (Train)</option>
                            </select>
                            <br><br>
                            <img id="clusterGraphic" class="result-graphic" alt="">
                        </div>
                        <div class="result-graphic-box" style="flex: 1; min-width: 320px;">
                            <h4 style="margin: 0 0 8px 0; font-size: 1.1rem;">Visualization 2</h4>
                            <label class="sr-only" for="clusterImageSelector2">Select visualization</label>
                            <select id="clusterImageSelector2">
                                <option value="cluster_pca_train">PCA (Train)</option>
                                <option value="cluster_pca_test">PCA (Test)</option>
                                <option value="cluster_silhouette">Silhouette (Train)</option>
                                <option value="cluster_sizes">Cluster sizes (Train)</option>
                            </select>
                            <br><br>
                            <img id="clusterGraphic2" class="result-graphic" alt="">
                        </div>
                    </div>
                    <div><br></div>
                </div> `
                const clusterImageSelector = document.getElementById('clusterImageSelector');
                const clusterImageSelector2 = document.getElementById('clusterImageSelector2');
                const clusterGraphic = document.getElementById('clusterGraphic');
                const clusterGraphic2 = document.getElementById('clusterGraphic2');
                offerGraphicsOfTheRun(data.graphics, clusterImageSelector, clusterImageSelector2);
                if (clusterImageSelector2.value !== 'cluster_pca_test') chooseAnother(clusterImageSelector2, clusterImageSelector);
                const clusterGraphicUrl = (value) => withApiRoot(`/user-visualizations/${value}.png?t=${Date.now()}${resultQuery()}`);
                const updateClusterGraphic = (panel) => {
                    const sel = panel === 1 ? clusterImageSelector : clusterImageSelector2;
                    const img = panel === 1 ? clusterGraphic : clusterGraphic2;
                    if (!sel || !img) return;
                    img.src = clusterGraphicUrl(sel.value);
                    img.alt = resultGraphicText(sel, run, '');
                };
                if (clusterImageSelector) clusterImageSelector.addEventListener('change', () => updateClusterGraphic(1));
                if (clusterImageSelector2) clusterImageSelector2.addEventListener('change', () => updateClusterGraphic(2));
                updateClusterGraphic(1);
                updateClusterGraphic(2);
            }
            


        //if backend failed then show error div
        else {
            if (errorDiv) showError(errorDiv, `Error: ${data.error}`);
            hideElement(NumericResultDiv);
            hideElement(ClassifierResultDiv);
            hideElement(ClusterResultDiv);
        }
    } catch (error) {
        console.error('Error processing result:', error);
        const errDiv = getCachedElement('errorDiv');
        if (errDiv) showError(errDiv, 'DiGiTerra cannot process the result. Open the browser console for the details.');
    }
}



/* Put "Continue to Inference on New Data" in the results panel of the visible mode.
   It appears only after a run has finished, because before that there is no model to
   apply and the button would lead to a page that refuses. */
function showInferenceForward() {
    // The Simple, Advanced and AutoML modes each have their own result panels.
    const panels = ['', 'Advanced', 'AutoML'].flatMap(
        (mode) => ['NumericResultDiv', 'ClusterResultDiv', 'ClassifierResultDiv'].map((name) => mode + name))
    for (const id of panels) {
        const panel = document.getElementById(id)
        // The panel itself, not the page around it: a result can arrive while another tab is open.
        if (!panel || panel.classList.contains('hidden') || !panel.innerHTML.trim()) continue
        if (panel.querySelector('.results-forward')) return
        // One button on the page: a button of an earlier run in another panel is removed.
        document.querySelectorAll('.results-forward').forEach((old) => old.remove())
        const wrap = document.createElement('div')
        wrap.className = 'results-forward'
        const button = document.createElement('button')
        button.type = 'button'
        button.className = 'success-button'
        button.id = 'continueToInferenceButton'
        button.textContent = 'Continue to Inference on New Data'
        button.addEventListener('click', () => {
            if (typeof showTab === 'function') showTab('historic')
        })
        wrap.appendChild(button)
        panel.appendChild(wrap)
        return
    }
}


// --- Settings read from the estimator -----------------------------------------
// These models have no fixed fields on the Advanced form. Their parameter names and
// defaults come from /model-defaults/<name>, as on the guided page, and a changed
// value goes to the route as estimatorParams under its scikit-learn name. The seed,
// the core count and the log level are set elsewhere and are left out.
const ESTIMATOR_FIELD_MODELS = [
    'ARDRegression', 'BayesianRidge', 'ExtraTrees', 'LassoLars',
    'ExtraTrees_classifier', 'GaussianNB_classifier', 'SGD_classifier',
    'dbscan', 'birch', 'spectral',
    'LightGBM', 'CatBoost', 'LightGBM_classifier', 'CatBoost_classifier',
];
const ESTIMATOR_FIELD_SKIP = ['random_state', 'n_jobs', 'verbose'];
let estimatorFieldModel = '';
let estimatorFieldEdits = {};

/** The model selected on the Advanced form: the select of the task that is on show. */
function advancedSelectedModel() {
    const pairs = [['advancedNumericModels', 'advancedNModels'], ['advancedClusterModels', 'advancedClModels'], ['advancedClassifierModels', 'advancedClassModels']];
    for (const [wrapId, selectId] of pairs) {
        const wrap = document.getElementById(wrapId);
        const select = document.getElementById(selectId);
        if (wrap && select && !wrap.classList.contains('hidden')) return select.value || '';
    }
    return '';
}

/** Values typed into the drawn fields, for the model they were drawn for. */
function estimatorFieldValues(model) {
    return model && model === estimatorFieldModel ? Object.assign({}, estimatorFieldEdits) : {};
}

async function drawEstimatorFields() {
    const host = document.getElementById('advancedEstimatorFields');
    if (!host) return;
    const model = advancedSelectedModel();
    if (model === estimatorFieldModel) return;
    estimatorFieldModel = model;
    estimatorFieldEdits = {};
    host.innerHTML = '';
    host.classList.add('hidden');
    if (!ESTIMATOR_FIELD_MODELS.includes(model)) return;
    let info = null;
    try {
        const response = await fetch(`${API_ROOT}/model-defaults/${encodeURIComponent(model)}`);
        info = response.ok ? await response.json() : null;
    } catch (e) {
        info = null;
    }
    // A later choice has taken over; that call draws the fields.
    if (model !== estimatorFieldModel || !info || !info.editable) return;
    const note = document.createElement('p');
    note.className = 'field-note';
    const library = info.library || 'scikit-learn';
    if (info.note) {
        note.textContent = info.note;
    } else if (library === 'DiGiTerra') {
        note.textContent = 'The network trains on the CPU. Default values are in gray.';
    } else if (library === 'scikit-learn') {
        note.textContent = 'Default values are shown in gray.';
    } else {
        note.textContent = `Settings have their ${library} names. Default values are in gray.`;
    }
    host.appendChild(note);
    const grid = document.createElement('div');
    grid.className = 'estimator-field-grid';
    info.params.filter((p) => !ESTIMATOR_FIELD_SKIP.includes(p.name)).forEach((p) => {
        const id = `advancedEstimator_${p.name}`;
        const label = document.createElement('label');
        label.htmlFor = id;
        label.textContent = p.name;
        // JavaScript writes 1.0 as 1, and scikit-learn reads the two differently in max_features.
        const whole = p.kind === 'float' && Number.isInteger(p.default);
        const shown = p.default === null ? 'None' : whole ? p.default.toFixed(1) : String(p.default);
        let input;
        if (p.kind === 'bool') {
            input = document.createElement('select');
            [['', `${shown === 'true' ? 'True' : 'False'}`], ['true', 'True'], ['false', 'False']].forEach(([value, text], index) => {
                const option = document.createElement('option');
                option.value = value;
                option.textContent = index === 0 ? `Default, ${text}` : text;
                input.appendChild(option);
            });
        } else {
            input = document.createElement('input');
            input.type = p.kind === 'int' || p.kind === 'float' ? 'number' : 'text';
            if (input.type === 'number') input.step = 'any';
            input.placeholder = shown;
        }
        input.id = id;
        input.name = id;
        input.addEventListener('change', () => {
            const raw = String(input.value).trim();
            if (raw === '') { delete estimatorFieldEdits[p.name]; return; }
            if (p.kind === 'bool') estimatorFieldEdits[p.name] = raw === 'true';
            else if (input.type === 'number') estimatorFieldEdits[p.name] = Number(raw);
            else estimatorFieldEdits[p.name] = raw;
        });
        // The label has its own cell, because the explanation is inserted after the label.
        const cell = document.createElement('div');
        cell.appendChild(label);
        grid.appendChild(cell);
        grid.appendChild(input);
        if (window.attachParameterHelp) {
            window.attachParameterHelp(label, p.help ? '' : p.name, input, p.help ? `${p.help} The default is ${shown}.` : `Parameter ${p.name} of ${info.estimator}. The default is ${shown}.`);
        }
    });
    host.appendChild(grid);
    host.classList.remove('hidden');
}

// --- Models of the boosting add-on ---------------------------------------------
// LightGBM and CatBoost are in the Advanced lists only when the library is installed
// (requirements/boost.txt). The server states which are, and the page adds one group
// to the regression list and one to the classification list.
async function addAddonModels() {
    let listed = [];
    try {
        const response = await fetch(`${API_ROOT}/addon-models`);
        listed = response.ok ? ((await response.json()).models || []) : [];
    } catch (e) {
        listed = [];
    }
    const selects = { regression: 'advancedNModels', classification: 'advancedClassModels' };
    Object.entries(selects).forEach(([task, selectId]) => {
        const select = document.getElementById(selectId);
        const models = listed.filter((m) => m.installed && m.task === task);
        if (!select || !models.length || select.querySelector('optgroup[data-addon="boosting"]')) return;
        const group = document.createElement('optgroup');
        group.label = 'Boosting Add-on';
        group.dataset.addon = 'boosting';
        models.forEach((m) => {
            const option = document.createElement('option');
            option.value = m.name;
            option.textContent = m.label;
            group.appendChild(option);
        });
        select.appendChild(group);
    });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', addAddonModels);
else addAddonModels();

// A change of the model, the task or the mode can change the selected model, so one
// listener on the page covers them. The draw returns at once when the model is the same.
document.addEventListener('change', () => { setTimeout(drawEstimatorFields, 0); });
document.addEventListener('click', (ev) => {
    if (ev.target.closest && ev.target.closest('[data-tab], .tab-button, input[name="modelingMode"], #narrativeNext')) setTimeout(drawEstimatorFields, 50);
});


// --- Optional neural network models -------------------------------------------
// An installation with PyTorch (requirements/nn.txt) lists its network models at
// /nn-models. They are added to the Advanced model lists for regression and
// classification, and their settings are drawn from /model-defaults like the
// models above. Without PyTorch the lists are unchanged.
async function loadNetworkModels() {
    let info = null;
    try {
        const response = await fetch(`${API_ROOT}/nn-models`);
        info = response.ok ? await response.json() : null;
    } catch (e) {
        info = null;
    }
    if (!info || !info.installed || !Array.isArray(info.models)) return;
    const selects = { regression: 'advancedNModels', classification: 'advancedClassModels' };
    Object.keys(selects).forEach((task) => {
        const select = document.getElementById(selects[task]);
        const models = info.models.filter((m) => m.task === task);
        if (!select || !models.length || select.querySelector('optgroup[data-nn-models]')) return;
        const group = document.createElement('optgroup');
        group.label = models.some((m) => m.pretrained)
            ? 'Neural Networks and TabICL (optional install)'
            : 'Neural Networks (optional install)';
        group.setAttribute('data-nn-models', 'true');
        models.forEach((m) => {
            const option = document.createElement('option');
            option.value = m.name;
            option.textContent = m.label;
            group.appendChild(option);
            if (!ESTIMATOR_FIELD_MODELS.includes(m.name)) ESTIMATOR_FIELD_MODELS.push(m.name);
        });
        select.appendChild(group);
    });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', loadNetworkModels);
else loadNetworkModels();
