/**
 * DiGiTerra front-end logic. Handoff note: All API calls, uploads, progress polling,
 * and result rendering live here. UI structure is in templates/index.html.
 * See HANDOFF.md for repo overview.
 */
const _uploadForm = document.getElementById('uploadForm');
const _corrForm = document.getElementById('corrForm');
const _preprocessform = document.getElementById('preprocessform');
const _file = document.getElementById('file');
const columnSelection = document.getElementById('columnSelection');
const _indicatorsSelect = document.getElementById('indicators');
const predictorsSelect = document.getElementById('predictors');
const _processForm = document.getElementById('processForm');
const _errorDiv = document.getElementById('errorDiv');
const _NumericResultDiv = document.getElementById('NumericResultDiv');
const _ClusterResultDiv = document.getElementById('ClusterResultDiv');
const _ClassifierResultDiv = document.getElementById('ClassifierResultDiv');
const fileUpload = document.getElementById('fileuploaddiv');
const _runMatrices = document.getElementById('runMatrices');
const predictionDiv = document.getElementById('predictionDiv');
const _predictionForm = document.getElementById('uploadPredictDf');
const _predictionResultsDiv = document.getElementById('predictionResults');
const _loading = document.getElementById('loading');
const _processButton = document.getElementById('processButton');
const appTabs = document.getElementById('appTabs');
const tabButtons = document.querySelectorAll('.tab-button');
const userInputSection = document.getElementById('userInputSection');
const trainSizeInput = document.getElementById('trainSize');
const testSizeInput = document.getElementById('testSize');
const backToExplorationButton = document.getElementById('backToExploration');
const backToModelPreprocessButton = document.getElementById('backToModelPreprocess');
const backToModelingFromAdvancedButton = document.getElementById('backToModelingFromAdvanced');
const documentationSection = document.getElementById('documentation');
/* eslint-disable-next-line no-unused-vars */
let pywebviewReady = false;
let headerResizeObserver = null;

let uploadedFileName = '';
// Rows and columns of the uploaded file, as the server counted them. Read by the
// Data panel of the modeling page; written by upload.js.
/* eslint-disable-next-line no-unused-vars */
let uploadedShape = { rows: null, columns: null };
// Names of the files joined to the uploaded file, in order; written by upload.js and join.js.
/* eslint-disable-next-line no-unused-vars */
let uploadedJoinedFiles = [];
const API_ROOT = (window.API_ROOT || '').replace(/\/+$/, '');

// The server sets a CSRF cookie that script can read; every request the page makes
// echoes it in a header. A cross-site form can cause the cookie to be sent but
// cannot read it, so it cannot set the header. On a desktop build the server does
// not check the header, and sending it costs nothing.
function csrfToken() {
    // The desktop app names the cookie after its port, so two copies of the app on
    // one computer do not read each other's token.
    const own = location.port ? `digiterra_csrf_${location.port}` : 'digiterra_csrf';
    const match = document.cookie.match(new RegExp(`(?:^|;\\s*)${own}=([^;]*)`))
        || document.cookie.match(/(?:^|;\s*)digiterra_csrf=([^;]*)/);
    return match ? decodeURIComponent(match[1]) : '';
}

// fetch is wrapped once, so no call site has to remember the header.
(function addCsrfHeaderToFetch() {
    const original = window.fetch;
    // The name of the table that this page read. The server refuses a column selection that
    // was made from an earlier table, for example after another tab opened another file.
    let tableOfPage = '';
    window.fetch = function (input, init) {
        const options = init ? { ...init } : {};
        const method = (options.method || (typeof input === 'object' && input && input.method) || 'GET').toUpperCase();
        const url = typeof input === 'string' ? input : (input && input.url) || '';
        const sameOrigin = !/^https?:\/\//i.test(url) || url.startsWith(window.location.origin);
        if (sameOrigin && method !== 'GET' && method !== 'HEAD') {
            const token = csrfToken();
            const headers = new Headers(options.headers || (typeof input === 'object' && input ? input.headers : undefined));
            if (token) headers.set('X-DiGiTerra-CSRF', token);
            if (tableOfPage) headers.set('X-DiGiTerra-Table', tableOfPage);
            options.headers = headers;
        }
        return original.call(this, input, options).then((response) => {
            if (sameOrigin) tableOfPage = response.headers.get('X-DiGiTerra-Table') || tableOfPage;
            return response;
        });
    };
})();

function withApiRoot(path) {
    if (!path) return API_ROOT || '';
    if (/^https?:\/\//i.test(path) || path.startsWith('//')) return path;
    if (!path.startsWith('/')) return `${API_ROOT}/${path}`;
    // The fetch of this page adds the prefix too, so a path that has it stays as it is.
    if (API_ROOT && path.startsWith(`${API_ROOT}/`)) return path;
    return `${API_ROOT}${path}`;
}

/* The run whose results are on the page, and the run whose model Predict and What If use. All
   tabs of a browser share one session with one model. The server refuses a request that names
   an earlier run, so a page never shows a file or a prediction of the model of another tab. */
const runsOfPage = { results: '', model: '', own: false };

/** The page trained this model or opened it from a file. */
/* eslint-disable-next-line no-unused-vars */
function pageHasModel(run) {
    runsOfPage.model = run || '';
    runsOfPage.own = true;
}

/** A page with no model of its own uses the model that the session has. */
/* eslint-disable-next-line no-unused-vars */
function pageUsesSessionModel(state) {
    if (!runsOfPage.own) runsOfPage.model = (state && state.run) || '';
}

/* eslint-disable-next-line no-unused-vars */
const runHeader = (run) => (run ? { 'X-DiGiTerra-Run': run } : {});

/* The time at which the server wrote each file that an answer named. A file that a later
   request wrote again under the same name is refused. */
const fileMarks = {};
/* eslint-disable-next-line no-unused-vars */
const keepFileMarks = (answer) => Object.assign(fileMarks, (answer && answer.file_marks) || {});

/** The end of the address of a file: the run of its page and the mark of the file. */
function fileQuery(name, run = '') {
    const made = fileMarks[name];
    return (run ? `&run=${encodeURIComponent(run)}` : '') + (made ? `&made=${encodeURIComponent(made)}` : '');
}
/* eslint-disable-next-line no-unused-vars */
const resultQuery = () => fileQuery('', runsOfPage.results);

/** Add the address prefix to the links and images of root, and to root itself. */
function rewritePrefixedAssetUrls(root = document) {
    const rewrite = (selector, attribute) => {
        const found = [...root.querySelectorAll(selector)];
        if (root instanceof Element && root.matches(selector)) found.push(root);
        found.forEach((element) => element.setAttribute(attribute, withApiRoot(element.getAttribute(attribute))));
    };
    rewrite(['/download/', '/user-visualizations/', '/export-bundle', '/model-template.csv']
        .map((path) => `a[href^="${path}"]`).join(', '), 'href');
    rewrite('img[src^="/user-visualizations/"]', 'src');
}

/* The browser checks every field of a form, also the fields in the panels of other models. A value
   that it refuses in a hidden field stopped the run with no message. The page therefore checks the
   fields that the person can reach, and opens the closed region of a field that needs a change. */
function firstRefusedField(form) {
    return [...form.elements].find((field) => {
        if (!field.willValidate || field.checkValidity()) return false;
        const closed = [];
        for (let node = field.parentElement; node && node !== form; node = node.parentElement) {
            if (node.tagName === 'DETAILS' && !node.open) closed.push(node);
        }
        closed.forEach((node) => { node.open = true; });
        const reachable = field.getClientRects().length > 0;
        if (!reachable) closed.forEach((node) => { node.open = false; });
        return reachable;
    });
}

document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('form').forEach((form) => { form.noValidate = true; });
});

document.addEventListener('submit', (event) => {
    const refused = event.target instanceof HTMLFormElement && firstRefusedField(event.target);
    if (!refused) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    refused.reportValidity();
}, true);

const nativeFetch = window.fetch.bind(window);
window.fetch = (resource, init) => {
    if (typeof resource === 'string') {
        resource = withApiRoot(resource);
    } else if (resource instanceof Request) {
        resource = new Request(withApiRoot(resource.url), resource);
    }
    return nativeFetch(resource, init);
};

const NativeEventSource = window.EventSource;
window.EventSource = function eventSourceWithPrefix(url, config) {
    return new NativeEventSource(withApiRoot(url), config);
};
window.EventSource.prototype = NativeEventSource.prototype;

const prefixedAssetObserver = new MutationObserver((mutations) => {
    mutations.forEach((mutation) => {
        mutation.addedNodes.forEach((node) => {
            if (node.nodeType === Node.ELEMENT_NODE) {
                rewritePrefixedAssetUrls(node);
            }
        });
    });
});

document.addEventListener('DOMContentLoaded', () => {
    rewritePrefixedAssetUrls(document);
    prefixedAssetObserver.observe(document.body, { childList: true, subtree: true });
});

// ============================================================================
// Utility Functions
// ============================================================================

/* A number of a result with a minus sign in place of a hyphen, as in the report. Other text stays. */
function minusSign(text) {
    return String(text ?? '').replace(/^-(?=\d|\.\d|inf$)/, '\u2212');
}

const _formatDelta = (trainValue, validationValue, unit = '') => {
    const trainNum = parseFloat(trainValue);
    const validationNum = parseFloat(validationValue);
    if (!Number.isFinite(trainNum) || !Number.isFinite(validationNum)) {
        return '';
    }
    const delta = minusSign((trainNum - validationNum).toFixed(3));
    return unit ? `${delta} ${unit}` : delta;
};

/** Exposed for modeling.js / template strings (same file scope is not shared across script tags). */
window.formatDelta = _formatDelta;

// DOM utility functions
const _queryOne = (selector) => document.querySelector(selector);
const _queryAll = (selector) => document.querySelectorAll(selector);
const $id = (id) => document.getElementById(id);

// Element visibility utilities
const showElement = (element) => {
    if (element) element.classList.remove('hidden');
};

const hideElement = (element) => {
    if (element) element.classList.add('hidden');
};

const _toggleElement = (element, show) => {
    if (element) {
        if (show) {
            showElement(element);
        } else {
            hideElement(element);
        }
    }
};

// Keep content offset synced with fixed header height so sections are not hidden
function updateHeaderOffset() {
    const header = document.querySelector('.header');
    if (!header) return;
    const headerHeight = Math.ceil(header.getBoundingClientRect().height);
    document.documentElement.style.setProperty('--header-offset', `${headerHeight + 16}px`);
}

function initHeaderOffsetSync() {
    updateHeaderOffset();
    window.addEventListener('resize', updateHeaderOffset);
    window.addEventListener('orientationchange', updateHeaderOffset);

    const header = document.querySelector('.header');
    if (header && 'ResizeObserver' in window) {
        headerResizeObserver = new ResizeObserver(updateHeaderOffset);
        headerResizeObserver.observe(header);
    }
}

// Firefox-safe styling for modeling mode labels
function updateModelingModeSelection() {
    const radios = document.querySelectorAll('input[type="radio"][name="modelingMode"]');
    radios.forEach((radio) => {
        const label = radio.closest('.modeling-mode-option');
        if (!label) return;
        label.classList.toggle('is-selected', radio.checked);
    });
}

function initModelingModeSelectionSync() {
    updateModelingModeSelection();
    document.addEventListener('change', (event) => {
        const target = event.target;
        if (target && target.matches('input[type="radio"][name="modelingMode"]')) {
            updateModelingModeSelection();
        }
    });
}

// HTML escape utility. Escapes the five characters that matter in both text and
// attribute position, so the result is safe inside value="..." as well.
/* eslint-disable-next-line no-unused-vars */
function escapeHtml(text) {
    return String(text ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

// Error display utility
// The shared errorDiv is in the Simple section. In AutoML or Advanced mode
// that section is hidden, so the message goes to the error box under the run
// button of the mode that is shown.
const _modeErrorTarget = (element) => {
    if (!element || element.id !== 'errorDiv') return element;
    const simple = document.getElementById('simpleModelingSection');
    if (!simple || !simple.classList.contains('hidden')) return element;
    const mode = document.querySelector('input[name="modelingMode"]:checked')?.value;
    return document.getElementById(`${mode}ErrorDiv`) || element;
};

const clearModeErrors = () => {
    ['advancedErrorDiv', 'automlErrorDiv'].forEach((id) => {
        const box = document.getElementById(id);
        if (box) box.innerHTML = '';
    });
};

const _showError = (target, message, useErrorClass = true) => {
    const element = _modeErrorTarget(target);
    if (element) {
        showElement(element);
        const className = useErrorClass ? 'error-message' : '';
        // columnNamesHtml escapes the message, and draws the column names as badges.
        const sanitizedMessage = columnNamesHtml(String(message));
        element.innerHTML = `<div class="${className}"><p class="error-text">${sanitizedMessage}</p></div>`;
        // Announce to screen readers (use original message for screen reader, but sanitized for display)
        announceToScreenReader(String(message), 'assertive');
        // Set ARIA attributes
        element.setAttribute('role', 'alert');
        element.setAttribute('aria-live', 'assertive');
        element.setAttribute('aria-atomic', 'true');
        if (element !== target) element.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    return element;
};

// Screen reader announcement utility
function announceToScreenReader(message, priority = 'polite') {
    const announcement = document.createElement('div');
    announcement.setAttribute('role', 'status');
    announcement.setAttribute('aria-live', priority);
    announcement.setAttribute('aria-atomic', 'true');
    announcement.className = 'sr-only';
    announcement.textContent = message;
    document.body.appendChild(announcement);
    setTimeout(() => announcement.remove(), 1000);
}

/** Tab goes round inside an open window that is not a dialog element, and not to the page behind it. */
function keepTabInside(box) {
    document.addEventListener('keydown', (event) => {
        if (event.key !== 'Tab' || !box.getClientRects().length) return;
        const stops = [...box.querySelectorAll('a[href], button, input, select, textarea, summary, [tabindex="0"]')]
            .filter((el) => !el.disabled && el.getClientRects().length);
        if (!stops.length) return;
        const first = stops[0];
        const last = stops[stops.length - 1];
        const at = document.activeElement;
        if (!box.contains(at) || at === (event.shiftKey ? first : last)) {
            event.preventDefault();
            (event.shiftKey ? last : first).focus();
        }
    });
}

// Focus management utility
function _manageFocus(element) {
    if (element) {
        element.focus();
        element.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
}

// Enhance toggle switches with ARIA labels if missing
function enhanceToggleAccessibility() {
    // Find all checkboxes - no invalid selector, we check each one individually
    document.querySelectorAll('input[type="checkbox"]').forEach(toggle => {
        // Skip if already has aria-label or aria-labelledby
        if (toggle.getAttribute('aria-label') || toggle.getAttribute('aria-labelledby')) {
            return;
        }
        
        // Check if it's a toggle switch by looking at its parent structure
        // Toggle switches are typically inside a .switch label or .toggle-container
        const switchParent = toggle.closest('.switch');
        const toggleContainer = toggle.closest('.toggle-container');
        const isToggleSwitch = switchParent !== null || toggleContainer !== null;
        
        // Also include checkboxes with "Slider" or "Toggle" in their ID (like unitToggle)
        const hasToggleId = toggle.id && (toggle.id.includes('Slider') || toggle.id.includes('Toggle'));
        
        // Process if it's a toggle switch or has a toggle-like ID
        if (isToggleSwitch || hasToggleId) {
            let labelText = null;
            
            // First, try to find label in the toggle-container (most common case)
            if (toggleContainer) {
                const h3Label = toggleContainer.querySelector('h3');
                const spanLabel = toggleContainer.querySelector('span');
                if (h3Label) {
                    labelText = h3Label.textContent.trim();
                } else if (spanLabel) {
                    labelText = spanLabel.textContent.trim();
                }
            }
            
            // If not found, try the switch label's parent or siblings
            if (!labelText && switchParent) {
                const parentContainer = switchParent.parentElement;
                if (parentContainer) {
                    const h3Label = parentContainer.querySelector('h3');
                    const spanLabel = parentContainer.querySelector('span');
                    if (h3Label) {
                        labelText = h3Label.textContent.trim();
                    } else if (spanLabel) {
                        labelText = spanLabel.textContent.trim();
                    } else if (parentContainer.previousElementSibling) {
                        // Check previous sibling for label text
                        const prevSibling = parentContainer.previousElementSibling;
                        if (prevSibling.tagName === 'H3' || prevSibling.tagName === 'SPAN') {
                            labelText = prevSibling.textContent.trim();
                        }
                    }
                }
            }
            
            // If still no label found, try to find associated label element
            if (!labelText) {
                const labelElement = document.querySelector(`label[for="${toggle.id}"]`);
                if (labelElement) {
                    labelText = labelElement.textContent.trim();
                }
            }
            
            // Fallback: create descriptive label from ID
            if (!labelText && toggle.id) {
                labelText = toggle.id
                    .replace(/([A-Z])/g, ' $1')
                    .replace(/^./, str => str.toUpperCase())
                    .replace(/\b(Slider|Toggle)\b/gi, '')
                    .trim();
            }
            
            // Set the aria-label if we found or created one
            if (labelText) {
                toggle.setAttribute('aria-label', labelText);
            }
        }
    });
}

// Initialize accessibility enhancements when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        enhanceToggleAccessibility();
        initHeaderOffsetSync();
        initModelingModeSelectionSync();
    });
} else {
    enhanceToggleAccessibility();
    initHeaderOffsetSync();
    initModelingModeSelectionSync();
}

// Modeling mode switching handler
function switchModelingMode(mode) {
    clearModeErrors();
    // Hide all mode sections
    const simpleSection = document.getElementById('simpleModelingSection');
    const advancedSection = document.getElementById('advancedModelingSection');
    const automlSection = document.getElementById('automlSection');
    const oldAdvancedContainer = document.getElementById('advancedOptimization');
    
    if (simpleSection) simpleSection.classList.add('hidden');
    if (advancedSection) advancedSection.classList.add('hidden');
    if (automlSection) automlSection.classList.add('hidden');
    
    // Show selected mode section
    if (mode === 'simple' && simpleSection) {
        simpleSection.classList.remove('hidden');
        // Hide old Advanced container
        if (oldAdvancedContainer) oldAdvancedContainer.classList.add('hidden');
    } else if (mode === 'advanced' && advancedSection) {
        advancedSection.classList.remove('hidden');
        // Clone hyperparameter fields from old container if not already present
        ensureAdvancedHyperparametersAvailable();
        // Keep old Advanced container hidden
        if (oldAdvancedContainer) oldAdvancedContainer.classList.add('hidden');
    } else if (mode === 'automl' && automlSection) {
        automlSection.classList.remove('hidden');
        // Hide old Advanced container
        if (oldAdvancedContainer) oldAdvancedContainer.classList.add('hidden');
    }
    
    // Ensure results container is always visible for the current mode
    let resultsContainer = null;
    if (mode === 'simple') {
        resultsContainer = document.getElementById('simpleModelingResults');
    } else if (mode === 'advanced') {
        resultsContainer = document.getElementById('advancedModelingResults');
    } else if (mode === 'automl') {
        resultsContainer = document.getElementById('automlModelingResults');
    }
    
    if (resultsContainer) {
        resultsContainer.style.display = 'block';
        resultsContainer.style.visibility = 'visible';
        resultsContainer.classList.remove('hidden');
    }
    
    // Update header model selection visibility based on output type
    const outputType = document.getElementById("outputType1");
    if (outputType) {
        updateOutputTypeDisplay(outputType.value);
    }
    
    // Update AutoML settings display when AutoML mode is selected
    if (mode === 'automl') {
        updateAutomlSettingsDisplay();
    }
    
    // Note: Descriptive text is now updated directly when column selection changes
    // No need to sync here since each mode has its own note element
}


/**
 * Resolve a hyperparameter control for the modeling mode in use.
 *
 * The Simple and Advanced sections offer the same optional parameters. The
 * Advanced copies have an "advanced" prefix so the document has unique ids;
 * this returns the Advanced node while Advanced or AutoML mode is selected and
 * the plain node otherwise.
 */
function getModeScopedElement(id) {
    const advanced = document.getElementById('advancedMode');
    const automl = document.getElementById('automlMode');
    const useAdvanced = (advanced && advanced.checked) || (automl && automl.checked);
    if (useAdvanced) {
        const scoped = document.getElementById('advanced' + id.charAt(0).toUpperCase() + id.slice(1));
        if (scoped) return scoped;
    }
    return document.getElementById(id);
}
window.getModeScopedElement = getModeScopedElement;

// The Advanced section has its own hyperparameter fields, so nothing is cloned
// at runtime any more. Kept as a no-op because switchModelingMode still calls it.
function ensureAdvancedHyperparametersAvailable() {}

// Initialize modeling mode selector
const modelingModeRadios = document.querySelectorAll('input[name="modelingMode"]');
modelingModeRadios.forEach(radio => {
    radio.addEventListener('change', function() {
        switchModelingMode(this.value);
    });
});

// Sync header model selectors with section model selectors
function setupHeaderModelSelectorSync() {
    // Simple mode - Numeric (using new mode-specific IDs)
    // Note: No sync needed since header dropdowns are hidden
    // The change events will be handled by existing model selection listeners
    const _simpleNModels = document.getElementById('simpleNModels');
    // No recursive event dispatch needed - existing listeners handle model changes
    
    // Simple mode - Cluster
    const _simpleClModels = document.getElementById('simpleClModels');
    // No recursive event dispatch needed - existing listeners handle model changes
    
    // Simple mode - Classifier
    const _simpleClassModels = document.getElementById('simpleClassModels');
    // No recursive event dispatch needed - existing listeners handle model changes
    
    // Advanced mode - Numeric
    const headerAdvancedNModels = document.getElementById('headerAdvancedNModels');
    const advancedNModels = document.getElementById('advancedNModels');
    if (headerAdvancedNModels && advancedNModels) {
        headerAdvancedNModels.addEventListener('change', function() {
            advancedNModels.value = this.value;
            advancedNModels.dispatchEvent(new Event('change'));
        });
        advancedNModels.addEventListener('change', function() {
            headerAdvancedNModels.value = this.value;
        });
    }
    
    // Advanced mode - Cluster
    const headerAdvancedClModels = document.getElementById('headerAdvancedClModels');
    const advancedClModels = document.getElementById('advancedClModels');
    if (headerAdvancedClModels && advancedClModels) {
        headerAdvancedClModels.addEventListener('change', function() {
            advancedClModels.value = this.value;
            advancedClModels.dispatchEvent(new Event('change'));
        });
        advancedClModels.addEventListener('change', function() {
            headerAdvancedClModels.value = this.value;
        });
    }
    
    // Advanced mode - Classifier
    const headerAdvancedClassModels = document.getElementById('headerAdvancedClassModels');
    const advancedClassModels = document.getElementById('advancedClassModels');
    if (headerAdvancedClassModels && advancedClassModels) {
        headerAdvancedClassModels.addEventListener('change', function() {
            advancedClassModels.value = this.value;
            advancedClassModels.dispatchEvent(new Event('change'));
        });
        advancedClassModels.addEventListener('change', function() {
            headerAdvancedClassModels.value = this.value;
        });
    }
    
    // AutoML mode - Numeric
    const headerAutomlNModels = document.getElementById('headerAutomlNModels');
    const automlNModels = document.getElementById('automlNModels');
    if (headerAutomlNModels && automlNModels) {
        headerAutomlNModels.addEventListener('change', function() {
            automlNModels.value = this.value;
            automlNModels.dispatchEvent(new Event('change'));
            updateAutomlSettingsDisplay();
        });
        automlNModels.addEventListener('change', function() {
            headerAutomlNModels.value = this.value;
            updateAutomlSettingsDisplay();
        });
    }
    
    // AutoML mode - Cluster
    const headerAutomlClModels = document.getElementById('headerAutomlClModels');
    const automlClModels = document.getElementById('automlClModels');
    if (headerAutomlClModels && automlClModels) {
        headerAutomlClModels.addEventListener('change', function() {
            automlClModels.value = this.value;
            automlClModels.dispatchEvent(new Event('change'));
            updateAutomlSettingsDisplay();
        });
        automlClModels.addEventListener('change', function() {
            headerAutomlClModels.value = this.value;
            updateAutomlSettingsDisplay();
        });
    }
    
    // AutoML mode - Classifier
    const headerAutomlClassModels = document.getElementById('headerAutomlClassModels');
    const automlClassModels = document.getElementById('automlClassModels');
    if (headerAutomlClassModels && automlClassModels) {
        headerAutomlClassModels.addEventListener('change', function() {
            automlClassModels.value = this.value;
            automlClassModels.dispatchEvent(new Event('change'));
            updateAutomlSettingsDisplay();
        });
        automlClassModels.addEventListener('change', function() {
            headerAutomlClassModels.value = this.value;
            updateAutomlSettingsDisplay();
        });
    }
    
    // AutoML intensity level selector
    const automlIntensity = document.getElementById('automlIntensity');
    if (automlIntensity) {
        automlIntensity.addEventListener('change', function() {
            updateAutomlSettingsDisplay();
        });
    }
    const automlOutliers = document.getElementById('automlOutlierMethod');
    if (automlOutliers) automlOutliers.addEventListener('change', updateAutomlSettingsDisplay);
}

// Initialize header model selector sync when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', setupHeaderModelSelectorSync);
} else {
    setupHeaderModelSelectorSync();
}

// Ensure results container is visible when page loads (if on modeling tab)
function ensureResultsContainerVisible() {
    const columnSelection = document.getElementById('columnSelection');
    if (columnSelection && columnSelection.style.display !== 'none' && !columnSelection.classList.contains('hidden')) {
        // Determine which mode is active
        const simpleMode = document.getElementById('simpleMode');
        const advancedMode = document.getElementById('advancedMode');
        const automlMode = document.getElementById('automlMode');
        
        let resultsContainer = null;
        if (simpleMode && simpleMode.checked) {
            resultsContainer = document.getElementById('simpleModelingResults');
        } else if (advancedMode && advancedMode.checked) {
            resultsContainer = document.getElementById('advancedModelingResults');
        } else if (automlMode && automlMode.checked) {
            resultsContainer = document.getElementById('automlModelingResults');
        }
        
        if (resultsContainer) {
            resultsContainer.style.display = 'block';
            resultsContainer.style.visibility = 'visible';
            resultsContainer.classList.remove('hidden');
        }
    }
}

// Initialize results container visibility
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', ensureResultsContainerVisible);
} else {
    ensureResultsContainerVisible();
}

// Set initial mode (Simple is checked by default)
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        const simpleMode = document.getElementById('simpleMode');
        if (simpleMode && simpleMode.checked) {
            switchModelingMode('simple');
        }
    });
} else {
    const simpleMode = document.getElementById('simpleMode');
    if (simpleMode && simpleMode.checked) {
        switchModelingMode('simple');
    }
}

const _clearError = (element) => {
    if (element) {
        element.innerHTML = '';
        hideElement(element);
        // Also clear any aria-invalid attributes from form fields when error is cleared
        const formFields = [
            'specificVariableSelect', 'quantiles', 'bins', 'binsLabel', 
            'quantileBins', 'predictors', 'modelingType', 'indicators'
        ];
        formFields.forEach(fieldId => {
            const field = document.getElementById(fieldId);
            if (field) {
                field.removeAttribute('aria-invalid');
            }
        });
    }
};

// Safe element getter with caching
const getCachedElement = (() => {
    const cache = new Map();
    return (id) => {
        if (!cache.has(id)) {
            const element = $id(id);
            if (element) cache.set(id, element);
            return element;
        }
        return cache.get(id);
    };
})();

/**
 * Unified Advanced tab uses #advancedLoading; legacy #advancedOptimization panel uses #advancedOptimizationLegacyLoading.
 */
function getAdvancedLoadingDiv() {
    const legacyPanel = document.getElementById('advancedOptimization');
    if (legacyPanel && !legacyPanel.classList.contains('hidden')) {
        return document.getElementById('advancedOptimizationLegacyLoading')
            || document.getElementById('advancedLoading');
    }
    return document.getElementById('advancedLoading');
}
window.getAdvancedLoadingDiv = getAdvancedLoadingDiv;

/**
 * Advanced run button: unified Modeling tab (#advancedModelingSection) uses #advancedOptimizationSubmitButton;
 * standalone legacy panel #advancedOptimization uses #advancedOptimizationLegacySubmitButton.
 */
function getAdvancedRunSubmitButton() {
    const legacyPanel = document.getElementById('advancedOptimization');
    if (legacyPanel && !legacyPanel.classList.contains('hidden')) {
        return document.getElementById('advancedOptimizationLegacySubmitButton')
            || document.getElementById('advancedOptimizationSubmitButton');
    }
    return document.getElementById('advancedOptimizationSubmitButton');
}
window.getAdvancedRunSubmitButton = getAdvancedRunSubmitButton;

// Safely check for pywebview API with error handling
function safeCheckPywebviewAPI() {
    try {
        if (window.pywebview?.api) {
            console.log('pywebview API detected');
            if (window.pywebview.api.save_file) {
                console.log('save_file method is available');
            } else {
                console.warn('save_file method is NOT available');
            }
            return true;
        }
        return false;
    } catch (error) {
        console.error('Error checking pywebview API:', error);
        return false;
    }
}

window.addEventListener('pywebviewready', () => {
    console.log('pywebview ready event fired');
    // Mark API as ready, but don't test it immediately to avoid crashes
    // The API will be tested when actually needed (e.g., when downloading files)
    pywebviewReady = true;
    console.log('pywebview API marked as ready');
});

// Check for API after DOM is fully loaded, with delay to ensure pywebview is ready
// Use a longer delay to avoid crashes during page load
// Only check if we're in a desktop app context (not in regular browser)
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        // Delay check to avoid interfering with page load
        setTimeout(() => {
            try {
                safeCheckPywebviewAPI();
            } catch (error) {
                console.error('Error checking pywebview API (non-fatal):', error);
            }
        }, 1000);
    });
} else {
    // DOM already loaded, check after a delay
    setTimeout(() => {
        try {
            safeCheckPywebviewAPI();
        } catch (error) {
            console.error('Error checking pywebview API (non-fatal):', error);
        }
    }, 1000);
}

// A short message about a save in the desktop app, at the lower edge of the window.
// A failed save stays until it is closed; a note on the saved name goes after 8 seconds.
function showSaveNotice(text, isError) {
    let box = document.getElementById('saveNotice');
    if (!box) {
        box = document.createElement('div');
        box.id = 'saveNotice';
        box.className = 'save-notice';
        box.setAttribute('role', 'status');
        box.setAttribute('aria-live', 'polite');
        const words = document.createElement('span');
        words.className = 'save-notice-text';
        const close = document.createElement('button');
        close.type = 'button';
        close.className = 'save-notice-close';
        close.textContent = 'Close';
        close.addEventListener('click', () => { box.hidden = true; });
        box.append(words, close);
        document.body.appendChild(box);
    }
    box.querySelector('.save-notice-text').textContent = text;
    box.classList.toggle('is-error', Boolean(isError));
    box.hidden = false;
    clearTimeout(showSaveNotice.timer);
    if (!isError) showSaveNotice.timer = setTimeout(() => { box.hidden = true; }, 8000);
}

/* Links whose file the server makes when the link is opened, and the name of the file in
   the session folder. */
const MADE_FILES = {
    '/export-bundle': 'model_bundle.zip',
    '/model-template.csv': 'model_template.csv',
    '/download/results.zip': 'results.zip',
};

/** Let the server make a file, then save it with the Save dialog of the desktop app.
    The desktop window does not tell the page when a download has ended, and Windows opens
    a download panel of its own. The Save dialog answers whether the file was saved. */
async function saveMadeFile(href, sourceName) {
    const run = new URL(href, window.location.origin).searchParams.get('run') || '';
    const response = await fetch(withApiRoot(href), { credentials: 'same-origin' });
    if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        return { saved: false, cancelled: false, message: body.error || 'The file could not be written.' };
    }
    const named = /filename="?([^";]+)/.exec(response.headers.get('Content-Disposition') || '');
    return window.pywebview.api.save_file(sourceName, named ? named[1] : sourceName, { run });
}

/* The marks of the link that is opened now, for the Save dialog of the desktop application. */
let marksOfClick = null;

/** The sentence of the server for a file that it does not give, or '' when it gives the file. */
async function fileRefusal(href) {
    const asked = await fetch(href, { method: 'HEAD', credentials: 'same-origin' });
    if (asked.ok) return '';
    const answer = await fetch(href, { credentials: 'same-origin' });
    if (answer.ok) return '';
    const body = await answer.json().catch(() => ({}));
    return body.error || 'DiGiTerra could not give the file.';
}

/* A link to a file asks the server first. A refused file would replace the page with the answer
   of the server, and the results on the page would be gone. A link that opens a tab of its own
   shows the sentence there. */
document.addEventListener('click', (event) => {
    if (marksOfClick || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest ? event.target.closest('a[href]') : null;
    if (!link || link.target === '_blank') return;
    const url = new URL(link.href, window.location.origin);
    if (url.origin !== window.location.origin
        || !/\/(download\/[^/]+|export-bundle|model-template\.csv)$/.test(url.pathname)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    fileRefusal(url.href).catch(() => '').then((refusal) => {
        if (refusal) {
            showSaveNotice(refusal, true);
            return;
        }
        marksOfClick = { run: url.searchParams.get('run') || '', made: url.searchParams.get('made') || '' };
        // The page can remove the link while the server answers. A click counts only in the page.
        const removed = !link.isConnected;
        if (removed) document.body.appendChild(link);
        try {
            link.click();
        } finally {
            marksOfClick = null;
            if (removed) link.remove();
        }
    });
}, true);

/* A graphic that the server refuses leaves an empty place, so the reason is shown. */
document.addEventListener('error', (event) => {
    const image = event.target;
    if (!(image instanceof HTMLImageElement) || !image.src.includes('/user-visualizations/')) return;
    const address = image.src;
    // A graphic that the run did not draw has no file (404), which is no news of another model.
    fetch(address, { method: 'HEAD', credentials: 'same-origin' }).then((asked) => (asked.status === 409 ? fileRefusal(address) : '')).then((refusal) => {
        if (refusal && image.isConnected && image.src === address) showSaveNotice(refusal, true);
    }).catch(() => {});
}, true);

document.addEventListener('click', (event) => {
    if (event.defaultPrevented || !window.pywebview?.api?.save_file) return;
    const link = event.target.closest('a[href]');
    if (!link) return;
    const href = link.getAttribute('href');
    const path = href.split('?')[0];
    const route = Object.keys(MADE_FILES).find((r) => path === r || path === `${API_ROOT}${r}`);
    if (!route) return;
    event.preventDefault();
    saveMadeFile(href, MADE_FILES[route])
        .then(showSaveAnswer)
        .catch((error) => {
            console.error('Error saving the file:', error);
            showSaveAnswer({ saved: false });
        });
});

document.addEventListener('click', (event) => {
    if (event.defaultPrevented) {
        return;
    }
    const link = event.target.closest('a');
    if (!link) {
        return;
    }
    const href = link.getAttribute('href');
    const relativeDownloadPrefix = '/download/';
    const prefixedDownloadPrefix = `${API_ROOT}/download/`;
    if (!href || (!href.startsWith(relativeDownloadPrefix) && !href.startsWith(prefixedDownloadPrefix))) {
        return;
    }
    // Check if pywebview API is available
    try {
        if (window.pywebview?.api?.save_file) {
            event.preventDefault();
            pywebviewReady = true;
            const downloadUrl = new URL(href, window.location.origin);
            const requestedName = downloadUrl.searchParams.get('download_name');
            const sourceFilename = decodeURIComponent(downloadUrl.pathname.replace(/^.*\/download\//, ''));
            const downloadName = requestedName ? decodeURIComponent(requestedName) : sourceFilename;
            console.log('Intercepting download link, calling pywebview API:', sourceFilename, downloadName);
            window.pywebview.api.save_file(sourceFilename, downloadName, marksOfClick)
            .then(showSaveAnswer)
            .catch((error) => {
                console.error('Error saving file via pywebview API:', error);
                // If API fails, navigate directly to the download URL to trigger server-side download
                // This avoids the infinite loop that would occur with link.click()
                console.log('API failed, falling back to server-side download');
                window.location.href = href;
            });
        } else {
            // Log when API is not available (for debugging)
            if (window.location.protocol === 'http:' || window.location.protocol === 'https:') {
                console.log('pywebview API not available, using regular download');
            }
        }
    } catch (error) {
        console.error('Error accessing pywebview API:', error);
        // Fallback to regular download
        window.location.href = href;
    }
});

if (backToExplorationButton) {
    backToExplorationButton.addEventListener('click', () => {
        showTab('processing');
    });
}

if (backToModelPreprocessButton) {
    backToModelPreprocessButton.addEventListener('click', () => {
        showTab('model-preprocessing');
    });
}

if (backToModelingFromAdvancedButton) {
    backToModelingFromAdvancedButton.addEventListener('click', () => {
        showTab('model-preprocessing');
    });
}

// helpers for getting the column index / letter (reserved for future use)
/* eslint-disable-next-line no-unused-vars */
function getColumnLetter(index) {
        let column = "";
        while (index >= 0) {
            column = String.fromCharCode((index % 26) + 65) + column;
            index = Math.floor(index / 26) - 1;
        }
        return column;
    }
// Column letters: single letters or ranges joined by a hyphen, separated by commas.
// Any other character (a colon, a digit, a space inside a letter) is refused here
// so the server never receives an index computed from the wrong character.
const COLUMN_SPEC = /^[A-Z]+(-[A-Z]+)?(,[A-Z]+(-[A-Z]+)?)*$/;

/* eslint-disable-next-line no-unused-vars */
function isValidColumnSpec(input) {
    return COLUMN_SPEC.test((input || '').toUpperCase().replace(/\s/g, ''));
}

/* eslint-disable-next-line no-unused-vars */
function getColumnIndices(input) {
    const columns = [];
    // An invalid selection yields no columns rather than an index computed from
    // the wrong character; the submit handlers check isValidColumnSpec first.
    if (!COLUMN_SPEC.test(input)) {
        return columns;
    }
    input.split(',').forEach(part => {
        if (part.includes('-')) {
            const [start, end] = part.split('-').map(c => columnToIndex(c.trim()));
            for (let i = start; i <= end; i++) {
                columns.push(i);
            }
        } else {
            columns.push(columnToIndex(part.trim()));
        }
    });
    // A column that is typed twice counts once.
    return [...new Set(columns)];
}

function columnToIndex(column) {
    let index = 0;
    for (let i = 0; i < column.length; i++) {
        index = index * 26 + (column.charCodeAt(i) - 65 + 1);
    }
    return index - 1;
}

function setActiveTab(tabName) {
    tabButtons.forEach((button) => {
        if (button.dataset.tab === tabName) {
            button.classList.add('active');
        } else {
            button.classList.remove('active');
        }
    });
}

// Helper function to check if data exists for Data Exploration page
function checkHasDataForExploration() {
    const columnList = document.getElementById('columnList');
    // Check if columnList has actual table content (not just placeholder)
    const columnListHasContent = columnList && 
                                 columnList.innerHTML.trim() !== '' && 
                                 !columnList.innerHTML.includes('<!-- Column headers will be displayed here -->') &&
                                 (columnList.innerHTML.includes('<table') || columnList.innerHTML.includes('<tr'));
    // Note: memStorage is server-side only, not available in client-side JavaScript
    // Only check client-side accessible data: uploadedFileName and columnList content
    return uploadedFileName || columnListHasContent;
}

function showTab(tabName) {
    // Always show the app tabs toolbar when switching tabs
    if (appTabs) {
        appTabs.classList.remove('hidden');
    }
    
    // Hide welcome page if visible
    const welcomeDiv = document.getElementById('welcome');
    if (welcomeDiv && !welcomeDiv.classList.contains('hidden')) {
        welcomeDiv.classList.add('hidden');
    }
    
    // Check for data BEFORE hiding sections - need to know if we should keep fileUpload visible
    const columnDiv = document.getElementById('columnsection');
    const goingToProcessing = tabName === 'processing';
    
    const hasDataForProcessing = goingToProcessing && checkHasDataForExploration();
    
    // Hide ALL main sections first to prevent header carryover
    // BUT: Don't hide fileUpload if we're going to processing tab and data exists
    if (fileUpload && !hasDataForProcessing) {
        fileUpload.classList.add('hidden');
    }
    if (documentationSection) {
        documentationSection.classList.add('hidden');
    }
    if (userInputSection) {
        userInputSection.classList.add('hidden');
    }
    if (predictionDiv) {
        predictionDiv.classList.add('hidden');
    }
    if (columnSelection) {
        columnSelection.style.display = 'none';
    }
    const advancedOptimization = document.getElementById('advancedOptimization');
    if (advancedOptimization) {
        advancedOptimization.classList.add('hidden');
    }
    
    // Hide nested sections within fileUpload to prevent header carryover
    // BUT: Don't hide columnDiv if we're going to processing tab and data exists
    if (columnDiv && !hasDataForProcessing) {
        columnDiv.classList.add('hidden');
    }
    // The upload area and the sheet belong to Upload and View File alone.
    const uploadCard = document.querySelector('#fileuploaddiv .upload-card');
    if (uploadCard) uploadCard.classList.toggle('hidden', tabName !== 'upload');
    showSheet(tabName === 'upload' && checkHasDataForExploration());
    const redobutton = document.getElementById('redobutton');
    // Don't hide redobutton here - it will be shown/hidden based on tab and data state below

    // Show the appropriate section for the selected tab - no workflow enforcement
    if (tabName === 'documentation') {
        if (documentationSection) {
            documentationSection.classList.remove('hidden');
        }
        // Hide redobutton on documentation tab
        if (redobutton) {
            redobutton.classList.add('hidden');
        }
    } else if (tabName === 'processing') {
        // Data Exploration - show fileUpload with columnDiv if data exists
        // Re-check for data using the same helper function
        const hasData = checkHasDataForExploration();
        const columnList = document.getElementById('columnList');
        
        // Debug logging (removed memStorage check - it's server-side only)
        console.log('Data Exploration tab - hasData:', hasData, 'uploadedFileName:', uploadedFileName, 'columnList exists:', !!columnList, 'columnList has content:', columnList ? columnList.innerHTML.trim().length > 0 : false);
        
        // Always show fileUpload first (parent container) - this is critical!
        if (fileUpload) {
            fileUpload.classList.remove('hidden');
            fileUpload.style.display = ''; // Force display
        }
        
        // Always show columnDiv if data exists, regardless of previous state
        if (hasData) {
            console.log('Showing Data Exploration content - data exists');
            if (columnDiv) {
                columnDiv.classList.remove('hidden');
                columnDiv.style.display = ''; // Ensure it's visible
            }
            // Show navigation buttons when data exists
            if (redobutton) {
                redobutton.classList.remove('hidden');
            }
            // Ensure the exploration-panel is visible first (parent container)
            const explorationPanel = columnDiv ? columnDiv.querySelector('.exploration-panel') : null;
            if (explorationPanel) {
                explorationPanel.style.display = '';
                explorationPanel.classList.remove('hidden');
            }
            // Ensure columnList is visible if it has content
            if (columnList) {
                columnList.style.display = '';
                columnList.classList.remove('hidden');
            }
            // Ensure all exploration elements are visible when columnDiv is shown
            const corrForm = document.getElementById('corrForm');
            if (corrForm) {
                corrForm.classList.remove('hidden');
                corrForm.style.display = '';
            }
            const explorationOutput = document.getElementById('explorationOutput');
            const explorationResults = explorationOutput ? explorationOutput.closest('.exploration-results') : null;
            // Always show exploration-results section if data exists (even if empty, user can run exploration)
            if (explorationResults) {
                explorationResults.classList.remove('hidden');
                explorationResults.style.display = '';
            }
            // Show explorationOutput if it has content OR if data exists (so user can see the section)
            if (explorationOutput) {
                explorationOutput.classList.remove('hidden');
                explorationOutput.style.display = '';
            }
            // Also ensure dataExploration div is visible
            const dataExploration = document.getElementById('dataExploration');
            if (dataExploration) {
                dataExploration.classList.remove('hidden');
                dataExploration.style.display = '';
            }
        } else {
            console.log('Hiding Data Exploration content - no data found');
            if (columnDiv && !hasData) {
                columnDiv.classList.add('hidden');
            }
            // Hide navigation buttons when no data
            if (redobutton) {
                redobutton.classList.add('hidden');
            }
        }
    } else if (tabName === 'upload') {
        if (fileUpload) {
            fileUpload.classList.remove('hidden');
        }
        if (columnDiv) {
            columnDiv.classList.add('hidden');
        }
        // Hide redobutton on upload tab
        if (redobutton) {
            redobutton.classList.add('hidden');
        }
    } else if (tabName === 'model-preprocessing') {
        // Re-query in case refs were null at load (e.g. script ran before DOM ready)
        const modelPreprocessSection = document.getElementById('userInputSection');
        const uploadSection = document.getElementById('fileuploaddiv');
        if (modelPreprocessSection) {
            modelPreprocessSection.classList.remove('hidden');
            modelPreprocessSection.style.display = '';
        }
        if (uploadSection) {
            uploadSection.classList.add('hidden');
        }
        // Hide redobutton on model-preprocessing tab
        if (redobutton) {
            redobutton.classList.add('hidden');
        }
    } else if (tabName === 'modeling') {
        // Update multi-output model availability when modeling tab is shown
        if (typeof updateMultiOutputModelAvailability === 'function') {
            setTimeout(updateMultiOutputModelAvailability, 100); // Small delay to ensure DOM is ready
        }
        // Hide redobutton on modeling tab
        if (redobutton) {
            redobutton.classList.add('hidden');
        }
        if (columnSelection) {
            columnSelection.style.display = 'block';
            columnSelection.classList.remove('hidden'); // Ensure it's not hidden
            refreshModelSelections();
        }
        // Ensure results container is always visible - use setTimeout to ensure DOM is ready
        setTimeout(() => {
            // Determine which mode is active and show the corresponding results container
            const simpleMode = document.getElementById('simpleMode');
            const advancedMode = document.getElementById('advancedMode');
            const automlMode = document.getElementById('automlMode');
            
            let resultsContainer = null;
            let resultsPlaceholder = null;
            let hasResults = false;
            
            if (simpleMode && simpleMode.checked) {
                resultsContainer = document.getElementById('simpleModelingResults');
                resultsPlaceholder = document.getElementById('resultsPlaceholder');
                if (resultsPlaceholder) {
                    const numericDiv = document.getElementById('NumericResultDiv');
                    const clusterDiv = document.getElementById('ClusterResultDiv');
                    const classifierDiv = document.getElementById('ClassifierResultDiv');
                    // Add explicit null checks before calling classList.contains to prevent runtime errors
                    hasResults = (numericDiv !== null && !numericDiv.classList.contains('hidden')) ||
                                 (clusterDiv !== null && !clusterDiv.classList.contains('hidden')) ||
                                 (classifierDiv !== null && !classifierDiv.classList.contains('hidden'));
                }
            } else if (advancedMode && advancedMode.checked) {
                resultsContainer = document.getElementById('advancedModelingResults');
                resultsPlaceholder = document.getElementById('advancedResultsPlaceholder');
                if (resultsPlaceholder) {
                    const numericDiv = document.getElementById('AdvancedNumericResultDiv');
                    const clusterDiv = document.getElementById('AdvancedClusterResultDiv');
                    const classifierDiv = document.getElementById('AdvancedClassifierResultDiv');
                    // Add explicit null checks before calling classList.contains to prevent runtime errors
                    hasResults = (numericDiv !== null && !numericDiv.classList.contains('hidden')) ||
                                 (clusterDiv !== null && !clusterDiv.classList.contains('hidden')) ||
                                 (classifierDiv !== null && !classifierDiv.classList.contains('hidden'));
                }
            } else if (automlMode && automlMode.checked) {
                resultsContainer = document.getElementById('automlModelingResults');
                resultsPlaceholder = document.getElementById('automlResultsPlaceholder');
                if (resultsPlaceholder) {
                    const numericDiv = document.getElementById('AutoMLNumericResultDiv');
                    const clusterDiv = document.getElementById('AutoMLClusterResultDiv');
                    const classifierDiv = document.getElementById('AutoMLClassifierResultDiv');
                    // Add explicit null checks before calling classList.contains to prevent runtime errors
                    hasResults = (numericDiv !== null && !numericDiv.classList.contains('hidden')) ||
                                 (clusterDiv !== null && !clusterDiv.classList.contains('hidden')) ||
                                 (classifierDiv !== null && !classifierDiv.classList.contains('hidden'));
                }
            }
            
            if (resultsContainer) {
                resultsContainer.style.display = 'block';
                resultsContainer.style.visibility = 'visible';
                resultsContainer.classList.remove('hidden');
            }
            
            if (resultsPlaceholder) {
                if (!hasResults) {
                    resultsPlaceholder.style.display = 'block';
                } else {
                    resultsPlaceholder.style.display = 'none';
                }
            }
        }, 0);
    } else if (tabName === 'advanced-optimization') {
        // Redirect to unified Modeling page and switch to Advanced mode
        // First switch to modeling tab
        if (modelingSection) {
            modelingSection.classList.remove('hidden');
        }
        // Then switch to Advanced mode within the unified page
        const advancedModeRadio = document.getElementById('advancedMode');
        if (advancedModeRadio) {
            advancedModeRadio.checked = true;
            switchModelingMode('advanced');
        }
        // Hide redobutton on advanced-optimization tab
        if (redobutton) {
            redobutton.classList.add('hidden');
        }
    } else if (tabName === 'historic') {
        if (predictionDiv) {
            predictionDiv.classList.remove('hidden');
        }
        // Reset Inference UI so user can upload a new dataset when returning to this tab
        resetInferenceUI();
        // Hide redobutton on historic tab
        if (redobutton) {
            redobutton.classList.add('hidden');
        }
    }

    setActiveTab(tabName);
}

function updateOutputTypeDisplay(outputType) {
    // Get current mode
    const simpleMode = document.getElementById('simpleMode');
    const advancedMode = document.getElementById('advancedMode');
    const automlMode = document.getElementById('automlMode');
    const currentMode = simpleMode?.checked ? 'simple' : (advancedMode?.checked ? 'advanced' : (automlMode?.checked ? 'automl' : 'simple'));
    
    // Simple model selectors (new mode-specific dropdowns)
    let numericModels = document.getElementById('simpleNumericModels');
    let clusterModels = document.getElementById("simpleClusterModels");
    let classifierModels = document.getElementById("simpleClassifierModels");
    let clusterTargetMessage = document.getElementById('clusterTargetMessage');
    
    // Advanced model selectors
    let advancedNumericModels = document.getElementById('advancedNumericModels');
    let advancedClusterModels = document.getElementById("advancedClusterModels");
    let advancedClassifierModels = document.getElementById("advancedClassifierModels");
    
    // AutoML model selectors
    let automlNumericModels = document.getElementById('automlNumericModels');
    let automlClusterModels = document.getElementById("automlClusterModels");
    let automlClassifierModels = document.getElementById("automlClassifierModels");
    
    // Header model selectors
    let headerNumericModels = document.getElementById('headerNumericModels');
    let headerClusterModels = document.getElementById('headerClusterModels');
    let headerClassifierModels = document.getElementById('headerClassifierModels');
    let headerAdvancedNumericModels = document.getElementById('headerAdvancedNumericModels');
    let headerAdvancedClusterModels = document.getElementById('headerAdvancedClusterModels');
    let headerAdvancedClassifierModels = document.getElementById('headerAdvancedClassifierModels');
    let headerAutomlNumericModels = document.getElementById('headerAutomlNumericModels');
    let headerAutomlClusterModels = document.getElementById('headerAutomlClusterModels');
    let headerAutomlClassifierModels = document.getElementById('headerAutomlClassifierModels');

    // Hide all model selectors (both section and header) based on current mode
    if (currentMode === 'simple') {
        // Hide advanced and AutoML selectors (section)
        if (advancedNumericModels) advancedNumericModels.classList.add("hidden");
        if (advancedClusterModels) advancedClusterModels.classList.add("hidden");
        if (advancedClassifierModels) advancedClassifierModels.classList.add("hidden");
        if (automlNumericModels) automlNumericModels.classList.add("hidden");
        if (automlClusterModels) automlClusterModels.classList.add("hidden");
        if (automlClassifierModels) automlClassifierModels.classList.add("hidden");
        
        // Hide advanced and AutoML selectors (header)
        if (headerAdvancedNumericModels) headerAdvancedNumericModels.classList.add("hidden");
        if (headerAdvancedClusterModels) headerAdvancedClusterModels.classList.add("hidden");
        if (headerAdvancedClassifierModels) headerAdvancedClassifierModels.classList.add("hidden");
        if (headerAutomlNumericModels) headerAutomlNumericModels.classList.add("hidden");
        if (headerAutomlClusterModels) headerAutomlClusterModels.classList.add("hidden");
        if (headerAutomlClassifierModels) headerAutomlClassifierModels.classList.add("hidden");
        
        // Show/hide simple selectors based on output type
        if (numericModels) numericModels.classList.add("hidden");
        if (clusterModels) clusterModels.classList.add("hidden");
        if (classifierModels) classifierModels.classList.add("hidden");
        if (headerNumericModels) headerNumericModels.classList.add("hidden");
        if (headerClusterModels) headerClusterModels.classList.add("hidden");
        if (headerClassifierModels) headerClassifierModels.classList.add("hidden");
    } else if (currentMode === 'advanced') {
        // Hide simple and AutoML selectors (section)
        if (numericModels) numericModels.classList.add("hidden");
        if (clusterModels) clusterModels.classList.add("hidden");
        if (classifierModels) classifierModels.classList.add("hidden");
        if (automlNumericModels) automlNumericModels.classList.add("hidden");
        if (automlClusterModels) automlClusterModels.classList.add("hidden");
        if (automlClassifierModels) automlClassifierModels.classList.add("hidden");
        
        // Hide simple and AutoML selectors (header)
        if (headerNumericModels) headerNumericModels.classList.add("hidden");
        if (headerClusterModels) headerClusterModels.classList.add("hidden");
        if (headerClassifierModels) headerClassifierModels.classList.add("hidden");
        if (headerAutomlNumericModels) headerAutomlNumericModels.classList.add("hidden");
        if (headerAutomlClusterModels) headerAutomlClusterModels.classList.add("hidden");
        if (headerAutomlClassifierModels) headerAutomlClassifierModels.classList.add("hidden");
        
        // Show/hide advanced selectors based on output type
        if (advancedNumericModels) advancedNumericModels.classList.add("hidden");
        if (advancedClusterModels) advancedClusterModels.classList.add("hidden");
        if (advancedClassifierModels) advancedClassifierModels.classList.add("hidden");
        if (headerAdvancedNumericModels) headerAdvancedNumericModels.classList.add("hidden");
        if (headerAdvancedClusterModels) headerAdvancedClusterModels.classList.add("hidden");
        if (headerAdvancedClassifierModels) headerAdvancedClassifierModels.classList.add("hidden");
    } else if (currentMode === 'automl') {
        // Hide simple and advanced selectors (section)
        if (numericModels) numericModels.classList.add("hidden");
        if (clusterModels) clusterModels.classList.add("hidden");
        if (classifierModels) classifierModels.classList.add("hidden");
        if (advancedNumericModels) advancedNumericModels.classList.add("hidden");
        if (advancedClusterModels) advancedClusterModels.classList.add("hidden");
        if (advancedClassifierModels) advancedClassifierModels.classList.add("hidden");
        
        // Hide simple and advanced selectors (header)
        if (headerNumericModels) headerNumericModels.classList.add("hidden");
        if (headerClusterModels) headerClusterModels.classList.add("hidden");
        if (headerClassifierModels) headerClassifierModels.classList.add("hidden");
        if (headerAdvancedNumericModels) headerAdvancedNumericModels.classList.add("hidden");
        if (headerAdvancedClusterModels) headerAdvancedClusterModels.classList.add("hidden");
        if (headerAdvancedClassifierModels) headerAdvancedClassifierModels.classList.add("hidden");
        
        // Show/hide AutoML selectors based on output type
        if (automlNumericModels) automlNumericModels.classList.add("hidden");
        if (automlClusterModels) automlClusterModels.classList.add("hidden");
        if (automlClassifierModels) automlClassifierModels.classList.add("hidden");
        if (headerAutomlNumericModels) headerAutomlNumericModels.classList.add("hidden");
        if (headerAutomlClusterModels) headerAutomlClusterModels.classList.add("hidden");
        if (headerAutomlClassifierModels) headerAutomlClassifierModels.classList.add("hidden");
    }

    if (outputType === 'Numeric') {
        if (currentMode === 'simple' && numericModels) numericModels.classList.remove("hidden");
        if (currentMode === 'advanced' && advancedNumericModels) advancedNumericModels.classList.remove("hidden");
        if (currentMode === 'automl' && automlNumericModels) automlNumericModels.classList.remove("hidden");
        if (clusterTargetMessage) clusterTargetMessage.classList.add('hidden');
        if (predictorsSelect) predictorsSelect.disabled = false;
    } else if (outputType === 'Cluster') {
        if (currentMode === 'simple' && clusterModels) clusterModels.classList.remove("hidden");
        if (currentMode === 'advanced' && advancedClusterModels) advancedClusterModels.classList.remove("hidden");
        if (currentMode === 'automl' && automlClusterModels) automlClusterModels.classList.remove("hidden");
        if (clusterTargetMessage) clusterTargetMessage.classList.remove('hidden');
        if (predictorsSelect) {
            predictorsSelect.value = '';
            predictorsSelect.disabled = true;
        }
    } else if (outputType === 'Classifier') {
        if (currentMode === 'simple' && classifierModels) classifierModels.classList.remove("hidden");
        if (currentMode === 'advanced' && advancedClassifierModels) advancedClassifierModels.classList.remove("hidden");
        if (currentMode === 'automl' && automlClassifierModels) automlClassifierModels.classList.remove("hidden");
        if (clusterTargetMessage) clusterTargetMessage.classList.add('hidden');
        if (predictorsSelect) predictorsSelect.disabled = false;
    }

    if (typeof window.updateDataCleaningScopeForOutputType === 'function') {
        window.updateDataCleaningScopeForOutputType(outputType);
    }
}

function updateAutomlSettingsDisplay() {
    // Only update if we're in AutoML mode
    const simpleMode = document.getElementById('simpleMode');
    const advancedMode = document.getElementById('advancedMode');
    const automlMode = document.getElementById('automlMode');
    const currentMode = simpleMode?.checked ? 'simple' : (advancedMode?.checked ? 'advanced' : (automlMode?.checked ? 'automl' : 'simple'));
    
    if (currentMode !== 'automl') {
        return;
    }
    
    const outputType = document.getElementById("outputType1");
    if (!outputType) return;
    
    // Get model selection
    let modelName = 'Let AutoML choose';
    if (outputType.value === 'Numeric') {
        const modelSelect = document.getElementById('automlNModels');
        if (modelSelect && modelSelect.value) {
            modelName = modelSelect.options[modelSelect.selectedIndex].text;
        }
    } else if (outputType.value === 'Cluster') {
        const modelSelect = document.getElementById('automlClModels');
        if (modelSelect && modelSelect.value) {
            modelName = modelSelect.options[modelSelect.selectedIndex].text;
        }
    } else if (outputType.value === 'Classifier') {
        const modelSelect = document.getElementById('automlClassModels');
        if (modelSelect && modelSelect.value) {
            modelName = modelSelect.options[modelSelect.selectedIndex].text;
        }
    }
    
    // Get scaler
    const scalerSelect = getCachedElement('scaler');
    let scalerName = 'Standard';
    if (scalerSelect && scalerSelect.value) {
        scalerName = scalerSelect.options[scalerSelect.selectedIndex].text;
    }
    
    // Get AutoML intensity level
    const intensitySelect = document.getElementById('automlIntensity');
    const intensity = intensitySelect ? intensitySelect.value : 'medium';
    
    // AutoML settings based on intensity level
    // Rationale: AutoML should focus on core optimization (hyperparameters, model selection)
    // Feature selection and outlier detection are optional and may not always help
    let cvFolds, featureSelection, hyperparameterSearch, crossValidation;
    
    if (intensity === 'quick') {
        // Quick: Minimal preprocessing, focus on fast hyperparameter search
        cvFolds = '3';
        featureSelection = 'None (let model handle features)';
        hyperparameterSearch = 'Randomized (20 iterations, 3 CV folds)';
        crossValidation = `KFold (${cvFolds} folds, inside the search)`;
    } else if (intensity === 'long') {
        // Long: Comprehensive preprocessing + thorough search
        cvFolds = '10';
        featureSelection = 'RFE (10 features at most)';
        hyperparameterSearch = 'Grid Search (exhaustive, 10 CV folds)';
        crossValidation = `KFold (${cvFolds} folds, inside the search)`;
    } else {
        // Medium: Balanced approach with moderate preprocessing
        cvFolds = '5';
        featureSelection = 'RFE (10 features at most)';
        hyperparameterSearch = 'Randomized (50 iterations, 5 CV folds)';
        crossValidation = `KFold (${cvFolds} folds, inside the search)`;
    }
    
    const outlierHandling = automlOutlierMethod() === 'none' ? 'None' : 'Isolation Forest (remove)';

    // Clustering has no target, so these three have nothing to score against.
    if (outputType.value === 'Cluster') {
        featureSelection = 'Not used for clustering';
        hyperparameterSearch = 'Not used for clustering';
        crossValidation = 'Not used for clustering';
    }

    // Update display elements
    const modelDisplay = document.getElementById('automlDisplayModel');
    const scalerDisplay = document.getElementById('automlDisplayScaler');
    const featureDisplay = document.getElementById('automlDisplayFeatureSelection');
    const outlierDisplay = document.getElementById('automlDisplayOutlier');
    const hyperparameterDisplay = document.getElementById('automlDisplayHyperparameter');
    const cvDisplay = document.getElementById('automlDisplayCrossValidation');
    
    setSettingDetail(modelDisplay, modelName);
    setSettingDetail(scalerDisplay, scalerName);
    setSettingDetail(featureDisplay, featureSelection);
    setSettingDetail(outlierDisplay, outlierHandling);
    setSettingDetail(hyperparameterDisplay, hyperparameterSearch);
    // A run with a group column uses grouped folds in the search and in the cross-validation.
    const groupColumn = ((document.getElementById('groupSplitColumn') || {}).value || '').trim().toUpperCase();
    if (groupColumn && outputType.value !== 'Cluster') {
        hyperparameterSearch += `, grouped by column ${groupColumn}`;
        crossValidation = crossValidation.replace('KFold', `Grouped by column ${groupColumn}`);
    }
    setSettingDetail(hyperparameterDisplay, hyperparameterSearch);
    setSettingDetail(cvDisplay, crossValidation);
    updateSelectionTargets();
}

/* AutoML keeps every training row unless the person selects outlier removal. An extreme
   row can be the event of interest, such as a flood in a record of river flow. */
function automlOutlierMethod() {
    return (document.getElementById('automlOutlierMethod') || {}).value || 'none';
}

/* Feature selection with several regression targets reads all of them or the first one.
   Each mode has its own field, shown only when the run has a use for the choice. */
const SELECTION_TARGETS_FIELDS = {
    advanced: { select: 'featureSelectionTargets', row: 'featureSelectionTargetsRow',
        selects: () => (document.getElementById('featureSelectionMethod') || {}).value !== 'none' },
    automl: { select: 'automlFeatureSelectionTargets', row: 'automlFeatureSelectionTargetsRow',
        selects: () => (document.getElementById('automlIntensity') || {}).value !== 'quick' },
};

function selectionTargetColumns() {
    if ((document.getElementById('outputType1') || {}).value !== 'Numeric') return [];
    const typed = ((document.getElementById('predictors') || {}).value || '').toUpperCase().replace(/\s/g, '');
    return typed ? getColumnIndices(typed) : [];
}

function updateSelectionTargets() {
    const targets = selectionTargetColumns();
    const name = (window.uploadedColumnNames || [])[targets[0]];
    Object.values(SELECTION_TARGETS_FIELDS).forEach((field) => {
        const select = document.getElementById(field.select);
        const row = document.getElementById(field.row);
        if (!select || !row) return;
        row.classList.toggle('hidden', targets.length < 2 || !field.selects());
        select.options[1].textContent = name === undefined ? 'First target only' : `First target only (${name})`;
    });
}

/* The value for the request: 'all' when the field has no use for the run. */
/* eslint-disable-next-line no-unused-vars */
function selectionTargetsChoice(mode) {
    const field = SELECTION_TARGETS_FIELDS[mode];
    if (!field || selectionTargetColumns().length < 2 || !field.selects()) return 'all';
    return (document.getElementById(field.select) || {}).value || 'all';
}

document.addEventListener('change', updateSelectionTargets);
document.addEventListener('input', updateSelectionTargets);

// Writes a setting value with any part in parentheses as indented sub-points:
// "Randomized (20 iterations, 3 CV folds)" shows "Randomized" over two bullets.
function setSettingDetail(el, text) {
    if (!el) return;
    const m = String(text).match(/^(.*?)\s*\(([^)]*)\)(.*)$/);
    el.textContent = m ? m[1] : String(text);
    if (!m) return;
    const items = m[2].split(/,\s*/);
    const rest = m[3].replace(/^,\s*/, '').trim();
    if (rest) items.push(rest);
    const ul = document.createElement('ul');
    ul.className = 'settings-list__details';
    items.filter(Boolean).forEach((t) => {
        const li = document.createElement('li');
        li.textContent = t;
        ul.appendChild(li);
    });
    el.appendChild(ul);
}

function refreshModelSelections() {
    const outputType = document.getElementById("outputType1");
    if (!outputType) {
        return;
    }
    updateOutputTypeDisplay(outputType.value);

    // Sync header dropdowns with section dropdowns
    const simpleMode = document.getElementById('simpleMode');
    const advancedMode = document.getElementById('advancedMode');
    const automlMode = document.getElementById('automlMode');
    const currentMode = simpleMode?.checked ? 'simple' : (advancedMode?.checked ? 'advanced' : (automlMode?.checked ? 'automl' : 'simple'));

    if (outputType.value === 'Numeric') {
        if (currentMode === 'simple') {
            const nModels = document.getElementById("simpleNModels");
            if (nModels) nModels.dispatchEvent(new Event("change"));
        } else if (currentMode === 'advanced') {
            const advancedNModels = document.getElementById("advancedNModels");
            if (advancedNModels) advancedNModels.dispatchEvent(new Event("change"));
        } else if (currentMode === 'automl') {
            const automlNModels = document.getElementById("automlNModels");
            if (automlNModels) automlNModels.dispatchEvent(new Event("change"));
        }
    } else if (outputType.value === 'Cluster') {
        if (currentMode === 'simple') {
            const clModels = document.getElementById("simpleClModels");
            if (clModels) clModels.dispatchEvent(new Event("change"));
        } else if (currentMode === 'advanced') {
            const advancedClModels = document.getElementById("advancedClModels");
            if (advancedClModels) advancedClModels.dispatchEvent(new Event("change"));
        } else if (currentMode === 'automl') {
            const automlClModels = document.getElementById("automlClModels");
            if (automlClModels) automlClModels.dispatchEvent(new Event("change"));
        }
    } else if (outputType.value === 'Classifier') {
        if (currentMode === 'simple') {
            const classModels = document.getElementById("simpleClassModels");
            if (classModels) classModels.dispatchEvent(new Event("change"));
        } else if (currentMode === 'advanced') {
            const advancedClassModels = document.getElementById("advancedClassModels");
            if (advancedClassModels) advancedClassModels.dispatchEvent(new Event("change"));
        } else if (currentMode === 'automl') {
            const automlClassModels = document.getElementById("automlClassModels");
            if (automlClassModels) automlClassModels.dispatchEvent(new Event("change"));
        }
    }

    const kernel = document.getElementById("kernel");
    if (kernel) {
        kernel.dispatchEvent(new Event("change"));
    }
    
    // Update AutoML settings display
    updateAutomlSettingsDisplay();
}

function clampSizeValue(value) {
    if (Number.isNaN(value)) {
        return 0;
    }
    return Math.min(1, Math.max(0, value));
}

function formatSizeValue(value) {
    return clampSizeValue(value).toFixed(2);
}

function syncTrainTest(changedInput) {
    if (!trainSizeInput || !testSizeInput) {
        return;
    }
    const value = clampSizeValue(parseFloat(changedInput.value));
    const otherValue = clampSizeValue(1 - value);
    if (changedInput === trainSizeInput) {
        trainSizeInput.value = formatSizeValue(value);
        testSizeInput.value = formatSizeValue(otherValue);
    } else {
        testSizeInput.value = formatSizeValue(value);
        trainSizeInput.value = formatSizeValue(otherValue);
    }
}

if (trainSizeInput && testSizeInput) {
    // Use 'change' and 'blur' events instead of 'input' to allow full typing before syncing
    trainSizeInput.addEventListener('change', () => syncTrainTest(trainSizeInput));
    trainSizeInput.addEventListener('blur', () => syncTrainTest(trainSizeInput));
    testSizeInput.addEventListener('change', () => syncTrainTest(testSizeInput));
    testSizeInput.addEventListener('blur', () => syncTrainTest(testSizeInput));
}

// "Continue to Modeling" waits for a task type. The select is #outputType1 (an
// earlier #modelingType never existed on the page, so this ran for nothing and the
// form went to the server empty, to be refused there).
const modelingTypeSelect = document.getElementById('outputType1');
const continueToModelingButton = document.getElementById('continueToModelingButton');
if (modelingTypeSelect && continueToModelingButton) {
    const gate = () => {
        const ready = Boolean(modelingTypeSelect.value);
        continueToModelingButton.disabled = !ready;
        if (ready) continueToModelingButton.removeAttribute('title');
        else continueToModelingButton.setAttribute('title', 'Choose a modeling task type first.');
    };
    gate();
    modelingTypeSelect.addEventListener('change', gate);
}

// Initialize tab button event listeners
if (tabButtons && tabButtons.length > 0) {
    tabButtons.forEach((button) => {
        button.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            showTab(button.dataset.tab);
        });
    });
}

// Shared helpers used by upload, modeling, inference (no bundler)
function formatDateTimeForFilename(date = new Date()) {
    const pad = (value) => String(value).padStart(2, '0');
    const year = date.getFullYear();
    const month = pad(date.getMonth() + 1);
    const day = pad(date.getDate());
    const hours = pad(date.getHours());
    const minutes = pad(date.getMinutes());
    const seconds = pad(date.getSeconds());
    return `${year}${month}${day}_${hours}${minutes}${seconds}`;
}

// The desktop app answers a save with an object. An older build answered true or false.
function showSaveAnswer(answer) {
    const result = (answer && typeof answer === 'object') ? answer : { saved: Boolean(answer), cancelled: !answer };
    if (result.message) {
        showSaveNotice(result.message, !result.saved);
    } else if (!result.saved && !result.cancelled) {
        showSaveNotice('DiGiTerra could not save the file. Select another folder and save again.', true);
    }
}

function downloadFile(filename, downloadName = filename) {
    try {
        if (window.pywebview?.api?.save_file) {
            pywebviewReady = true;
            window.pywebview.api.save_file(filename, downloadName, marksOfClick)
                .then(showSaveAnswer)
                .catch((error) => { console.error('Error saving file via pywebview API:', error); });
            return false;
        }
    } catch (error) {
        console.error('Error accessing pywebview API:', error);
    }
    return true;
}

/* eslint-disable-next-line no-unused-vars */
function showCrossValidationUnavailable() {
    const errDiv = getCachedElement('errorDiv');
    if (errDiv) {
        showError(errDiv, 'DiGiTerra has no cross-validation results, because the run did not use cross-validation.');
        errDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    return false;
}

/* eslint-disable-next-line no-unused-vars */
function downloadAdditionalInfoTable(tableData, sheetName, timestamp) {
    const ts = timestamp || formatDateTimeForFilename();
    fetch(withApiRoot('/downloadAdditionalInfo'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ table_data: tableData, sheet_name: sheetName }),
    })
        .then(response => response.json())
        .then(data => {
            if (data.error) {
                const errDiv = getCachedElement('errorDiv');
                if (errDiv) { showError(errDiv, 'DiGiTerra cannot make the download. ' + data.error); }
                return;
            }
            const downloadName = `additional_info_${sheetName.toLowerCase().replace(/\s+/g, '_')}_${ts}.xlsx`;
            const href = withApiRoot(`/download/${data.filename}?download_name=${encodeURIComponent(downloadName)}`);
            const link = document.createElement('a');
            link.href = href;
            link.click();
            downloadFile(data.filename, downloadName);
        })
        .catch(error => {
            console.error('Error downloading additional information:', error);
            const errDiv = getCachedElement('errorDiv');
            if (errDiv) { showError(errDiv, 'The file download failed.'); }
        });
}

// Expose refs and helpers for app.js and feature modules (no bundler)
window.uploadForm = document.getElementById('uploadForm');
window.corrForm = document.getElementById('corrForm');
window.preprocessform = document.getElementById('preprocessform');
window.indicatorsSelect = document.getElementById('indicators');
window.processForm = document.getElementById('processForm');
window.advancedOptimizationForm = document.getElementById('advancedOptimizationForm');
window.advancedOptimizationLegacyForm = document.getElementById('advancedOptimizationLegacyForm');
window.errorDiv = document.getElementById('errorDiv');
window.NumericResultDiv = document.getElementById('NumericResultDiv');
window.ClusterResultDiv = document.getElementById('ClusterResultDiv');
window.ClassifierResultDiv = document.getElementById('ClassifierResultDiv');
window.runMatrices = document.getElementById('runMatrices');
window.predictionForm = document.getElementById('uploadPredictDf');
window.predictionResultsDiv = document.getElementById('predictionResults');
window.processButton = document.getElementById('processButton');
window.showError = _showError;
window.clearModeErrors = clearModeErrors;
window.manageFocus = _manageFocus;


/* An anchor into a closed <details> lands nowhere, because the target has no box.
   Each Contents entry opens its section first, then scrolls to it. */
function initDocContents() {
    const toc = document.querySelector('.doc-toc');
    if (!toc) return;
    toc.addEventListener('click', (e) => {
        const link = e.target.closest('a[href^="#"]');
        if (!link) return;
        const card = document.getElementById(link.getAttribute('href').slice(1));
        if (!card) return;
        e.preventDefault();
        const section = card.querySelector('details.doc-section') || card.closest('details.doc-section');
        if (section) section.open = true;
        card.scrollIntoView({ behavior: 'smooth', block: 'start' });
        // Move the reading position as well as the viewport, so a keyboard or screen
        // reader user arrives where the pointer user does.
        const summary = section ? section.querySelector('summary') : null;
        if (summary) summary.focus({ preventScroll: true });
    });
}

/* The banner's Tutorial entry opens the documentation and goes to that section. */
function initTutorialEntry() {
    const button = document.getElementById('tutorialButton');
    if (!button) return;
    button.addEventListener('click', (e) => {
        e.preventDefault();
        if (typeof showTab === 'function') showTab('documentation');
        const card = document.getElementById('doc-tutorial');
        if (!card) return;
        const section = card.querySelector('details.doc-section');
        if (section) section.open = true;
        window.setTimeout(() => card.scrollIntoView({ behavior: 'smooth', block: 'start' }), 60);
    });
}

/* The settings the tutorial tells a reader to enter, applied once for them.
   A person who uploads their own file gets none of this: the values only make sense
   for the columns penguins.csv has. Every field stays editable. */
const EXAMPLE_PREFILL = {
    outputType1: 'Classifier',
    indicators: 'B-G',
    predictors: 'A',
    imputeStrategy: 'none',
    useTransformer: 'Yes',
    transformerColumn: 'B, G',
    scalingYesNo: 'Yes',
    specificVariableSelect: 'A',
    seedValue: '33',
    corrCols: 'C-F',
    model: 'RF_classifier',
};

/* The three examples on the welcome screen, one per task. The regression and
   clustering files are numeric and complete, so they need only the task, the
   columns, the seed and the model. Each has a held-out file of new rows for the
   Inference page; the regression file carries the measured value beside it. */
const EXAMPLES = {
    penguins: {
        file: 'penguins.csv',
        newRows: 'penguins_new.csv',
        rowsNote: '22 rows made from the values of the three species, with no blanks.',
        prefill: EXAMPLE_PREFILL,
        modelSelect: 'simpleClassModels',
    },
    diabetes: {
        file: 'diabetes_example.csv',
        newRows: 'diabetes_new.csv',
        rowsNote: '20 patients held out of the training file, with the measured progression beside them.',
        modelSelect: 'simpleNModels',
        prefill: { outputType1: 'Numeric', indicators: 'A-J', predictors: 'K', corrCols: 'A-K', seedValue: '33', model: 'RF' },
    },
    iris: {
        file: 'iris_clustering_example.csv',
        newRows: 'iris_clustering_new.csv',
        rowsNote: '15 flowers held out of the training file.',
        modelSelect: 'simpleClModels',
        prefill: { outputType1: 'Cluster', indicators: 'A-D', corrCols: 'A-D', seedValue: '33', model: 'kmeans', fields: { Kmeansn_clusters: '3' } },
    },
};


/* Set a value and tell the page, so a section that opens on change opens now. */
function setExampleField(id, value) {
    const el = document.getElementById(id);
    if (!el) return;
    if (el.type === 'checkbox') el.checked = Boolean(value);
    else el.value = value;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
}

/* Fill the preprocessing form with the tutorial's run.
   The order matters: the select that reveals a section is set before the field
   inside it, or the field is written into a section that is still closed. */
function applyExamplePrefill(key = 'penguins') {
    const example = EXAMPLES[key] || EXAMPLES.penguins;
    const prefill = example.prefill;
    setExampleField('outputType1', prefill.outputType1);
    setExampleField('indicators', prefill.indicators);
    if (prefill.predictors) setExampleField('predictors', prefill.predictors);
    setExampleField('corrCols', prefill.corrCols);

    if (key === 'penguins') {
        // Remove the rows with a blank: the scope first, then the action.
        setExampleField('missScopeInd', true);
        setExampleField('missScopeTgt', true);
        setExampleField('imputeStrategy', prefill.imputeStrategy);

        // island and sex are text, so the transformer section has to open first.
        setExampleField('useTransformer', prefill.useTransformer);
        setExampleField('transformerColumn', prefill.transformerColumn);

        // Stratify on the species column, which is what the tutorial's step 5 asks for.
        setExampleField('scalingYesNo', prefill.scalingYesNo);
        setExampleField('specificVariableSelect', prefill.specificVariableSelect);
    }

    setExampleField('seedValue', prefill.seedValue);
    prefillExampleModel(example);
}

/* Choose the tutorial's model once the Modeling view opens, so the example run is
   one click from there. The view is revealed by a class change after preprocessing,
   so the choice waits for that; it is made once, and only into an empty select, so a
   person's own choice is never overwritten. */
function prefillExampleModel(example = EXAMPLES.penguins) {
    const host = document.getElementById('columnSelection');
    const select = document.getElementById(example.modelSelect);
    if (!host || !select) return;
    const fill = () => {
        if (host.classList.contains('hidden')) return false;
        if (!select.value) {
            setExampleField(example.modelSelect, example.prefill.model);
            Object.entries(example.prefill.fields || {}).forEach(([id, value]) => setExampleField(id, value));
        }
        return true;
    };
    if (fill()) return;
    const watch = new MutationObserver(() => {
        if (fill()) watch.disconnect();
    });
    watch.observe(host, { attributes: true, attributeFilter: ['class'] });
}

/* Load an example through the ordinary upload, so it meets the same parse, the same
   limits and the same data checks a chosen file meets. The file is fetched from the
   server and handed to the existing form rather than a second code path being built. */
/* The welcome screen has one Try an Example button. The button opens a short menu
   with the two examples, Penguins and Mine drainage. */
function initExampleMenu() {
    const toggle = document.getElementById('tryExampleMenu');
    const menu = document.getElementById('exampleMenu');
    if (!toggle || !menu) return;
    const setOpen = (open, refocus) => {
        menu.hidden = !open;
        toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
        if (open) {
            const first = menu.querySelector('button');
            if (first) first.focus();
        } else if (refocus) {
            toggle.focus();
        }
    };
    toggle.addEventListener('click', () => setOpen(menu.hidden, false));
    menu.addEventListener('click', (event) => {
        if (event.target.closest('button')) setOpen(false, false);
    });
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && !menu.hidden) setOpen(false, true);
    });
    document.addEventListener('click', (event) => {
        if (!menu.hidden && !menu.contains(event.target) && event.target !== toggle) setOpen(false, false);
    });
}

function initTryExample() {
    document.querySelectorAll('#exampleMenu [data-example]').forEach((button) => {
        button.addEventListener('click', () => loadExample(button.dataset.example, button));
    });
}

async function loadExample(key, button) {
    const example = EXAMPLES[key];
    const input = document.getElementById('file');
    const form = document.getElementById('uploadForm');
    if (!example || !input || !form) return;
    // The menu closes on the choice, so the progress text is shown on the menu button.
    const label = document.getElementById('tryExampleMenu') || button;
    const original = label.textContent;
    label.disabled = true;
    label.textContent = 'Loading the example...';
    try {
        const response = await fetch(`${API_ROOT}/example-data/${example.file}`);
        if (!response.ok) throw new Error('status ' + response.status);
        const blob = await response.blob();
        const transfer = new DataTransfer();
        transfer.items.add(new File([blob], example.file, { type: 'text/csv' }));
        input.files = transfer.files;
        if (typeof showTab === 'function') showTab('upload');
        // The prefill runs on the upload's own response rather than on a timer,
        // so the fields are set once the columns the app read are on the page.
        const fill = (event) => {
            if (!event || !event.detail || event.detail.ok !== false) applyExamplePrefill(key);
        };
        document.addEventListener('digiterra:upload-complete', fill, { once: true });
        form.requestSubmit();
        label.disabled = false;
        label.textContent = original;
    } catch (err) {
        console.error('Example not loaded:', err);
        label.disabled = false;
        label.textContent = original;
        const box = document.getElementById('uploadErrorDiv') || document.getElementById('errorDiv');
        if (box && typeof showError === 'function') {
            showError(box, 'DiGiTerra cannot load the example file. Choose a file instead.');
        }
    }
}


/* ==========================================================================
   Presets recognized from a file's header (2026-09-27).

   A second worked example is a mine-drainage table that is not distributed with
   the application: the person uploads it, and the header row says which preset
   applies. The presets set the task, the columns, the seed and the model the
   same way the penguins example does. A header that matches nothing changes
   nothing. The regression table predicts log10 of the rare earth sum from pH
   and the log10 concentrations of Fe, Mn, SO4 and Al (micrograms per liter);
   the class table predicts a five-class bin of the same quantity.
   ========================================================================== */
const HEADER_PRESETS = [
    {
        name: 'rare earth regression',
        columns: ['Study', 'Site', 'pH', 'log10_Fe_ugL', 'log10_Mn_ugL', 'log10_SO4_ugL', 'log10_Al_ugL', 'log10_REE_ugL'],
        fields: { outputType1: 'Numeric', indicators: 'C-G', predictors: 'H', corrCols: 'C-H', seedValue: '42', scaler: 'none' },
        model: { select: 'simpleNModels', value: 'ExtraTrees' },
        inferenceNote: 'For inference, upload AMD_REE_backvalidation_inflow_2026-09-27.csv: the 36 field inflow samples with the same five columns and the measured value.',
    },
    {
        name: 'rare earth classes',
        columns: ['Study', 'Site', 'pH', 'log10_Fe_ugL', 'log10_Mn_ugL', 'log10_SO4_ugL', 'log10_Al_ugL', 'REE_class'],
        fields: { outputType1: 'Classifier', indicators: 'C-G', predictors: 'H', corrCols: 'C-G', seedValue: '42', scaler: 'none', scalingYesNo: 'Yes', specificVariableSelect: 'H' },
        model: { select: 'simpleClassModels', value: 'RF_classifier' },
        inferenceNote: 'For inference, upload AMD_REE_backvalidation_inflow_classes_2026-09-27.csv: the 36 field inflow samples with the measured class.',
    },
];

function headerPresetFor(columns) {
    if (!Array.isArray(columns)) return null;
    const head = columns.map((c) => String(c).trim());
    return HEADER_PRESETS.find((p) => p.columns.length === head.length && p.columns.every((c, i) => c === head[i])) || null;
}

function applyHeaderPreset(preset) {
    Object.entries(preset.fields).forEach(([id, value]) => setExampleField(id, value));
    const host = document.getElementById('columnSelection');
    const select = document.getElementById(preset.model.select);
    if (host && select) {
        const fill = () => {
            if (host.classList.contains('hidden')) return false;
            if (!select.value) setExampleField(preset.model.select, preset.model.value);
            return true;
        };
        if (!fill()) {
            const watch = new MutationObserver(() => { if (fill()) watch.disconnect(); });
            watch.observe(host, { attributes: true, attributeFilter: ['class'] });
        }
    }
    window.activeHeaderPreset = preset;
    updatePresetInferenceNote();
}

/* The inference page names the matching back-validation file for a preset. */
function updatePresetInferenceNote() {
    const form = document.getElementById('uploadPredictDf');
    if (!form) return;
    let note = document.getElementById('presetInferenceNote');
    const preset = window.activeHeaderPreset;
    if (!preset) { if (note) note.remove(); return; }
    if (!note) {
        note = document.createElement('p');
        note.id = 'presetInferenceNote';
        note.className = 'field-note';
        form.appendChild(note);
    }
    note.textContent = preset.inferenceNote;
}

function initHeaderPresets() {
    document.addEventListener('digiterra:upload-complete', (event) => {
        if (event && event.detail && event.detail.ok === false) return;
        window.activeHeaderPreset = null;
        const preset = headerPresetFor(window.uploadedColumnNames);
        if (preset) applyHeaderPreset(preset);
        else updatePresetInferenceNote();
    });
    // The welcome button opens the file chooser; the header does the rest.
    const button = document.getElementById('tryPresetButton');
    const input = document.getElementById('file');
    if (button && input) {
        button.addEventListener('click', () => {
            if (typeof showTab === 'function') showTab('upload');
            input.click();
        });
    }
}

/* The example rows for the inference page.
   Shown only for a session that loaded penguins.csv, because the file holds that
   file's six indicator columns and nothing else would accept them. */
function loadedExample() {
    if (typeof uploadedFileName !== 'string') return null;
    return Object.values(EXAMPLES).find((example) => example.file === uploadedFileName) || null;
}

function penguinsIsLoaded() {
    return loadedExample() !== null;
}

function updateExampleRowsVisibility() {
    const button = document.getElementById('usePenguinRowsButton');
    const note = document.getElementById('usePenguinRowsNote');
    const show = penguinsIsLoaded();
    const example = loadedExample();
    if (note && example) note.textContent = `${example.rowsNote} Nothing is uploaded from this computer.`;
    if (button) button.classList.toggle('hidden', !show);
    if (note) note.classList.toggle('hidden', !show);
}

function initUsePenguinRows() {
    const button = document.getElementById('usePenguinRowsButton');
    if (!button) return;
    updateExampleRowsVisibility();
    // The button appears with the view, and the view is revealed by a class change.
    const host = document.getElementById('predictionDiv');
    if (host) {
        new MutationObserver(updateExampleRowsVisibility).observe(host, {
            attributes: true,
            attributeFilter: ['class'],
        });
    }
    button.addEventListener('click', async () => {
        const input = document.getElementById('predictFile');
        const form = document.getElementById('uploadPredictDf');
        if (!input || !form) return;
        const original = button.textContent;
        button.disabled = true;
        button.textContent = 'Loading the rows...';
        try {
            const rowsFile = (loadedExample() || EXAMPLES.penguins).newRows;
            const response = await fetch(`${API_ROOT}/example-data/${rowsFile}`);
            if (!response.ok) throw new Error('status ' + response.status);
            const blob = await response.blob();
            const transfer = new DataTransfer();
            transfer.items.add(new File([blob], rowsFile, { type: 'text/csv' }));
            input.files = transfer.files;
            window.digiterraExampleRows = rowsFile === 'penguins_new.csv';
            form.requestSubmit();
        } catch (err) {
            console.error('Example rows not loaded:', err);
            button.disabled = false;
            button.textContent = original;
        }
    });
}

document.addEventListener('DOMContentLoaded', () => {
    initDocContents();
    initTutorialEntry();
    initExampleMenu();
    initTryExample();
    initHeaderPresets();
    initUsePenguinRows();
});

/* Full-size view of a plot (2026-12-18). A click on a plot in Data Exploration, the model
   results or the inference results opens the image at its own size in a dialog. Escape, the close
   button or a click outside the image closes the dialog. */
function initPlotViewer() {
    const selector = '.exploration-graphic img, .pairplot-graphic img, .model-graphic img, .graphic-container img, #explorationOutput img, .result-graphic img, #predictionResults img';
    let dialog = null;
    const close = () => { if (dialog && dialog.open) dialog.close(); };
    document.addEventListener('click', (event) => {
        const img = event.target.closest && event.target.closest(selector);
        if (!img || !img.src || typeof HTMLDialogElement === 'undefined') return;
        if (!dialog) {
            dialog = document.createElement('dialog');
            dialog.className = 'plot-viewer';
            dialog.innerHTML = '<button type="button" class="plot-viewer-close" aria-label="Close the full-size view">Close</button><img alt="">';
            document.body.appendChild(dialog);
            dialog.querySelector('.plot-viewer-close').addEventListener('click', close);
            dialog.addEventListener('click', (e) => { if (e.target === dialog) close(); });
        }
        const big = dialog.querySelector('img');
        big.src = img.src;
        big.alt = img.alt || 'Plot';
        dialog.showModal();
    });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initPlotViewer);
else initPlotViewer();

// Scrollable tables: mark a table wrapper that has rows below the visible area, so
// the stylesheet can fade the last visible row. Updated on scroll, on resize and
// whenever results are drawn into the page.
const SCROLL_HINT_SELECTOR = '.stats-table-wrapper, .model-stats-table-wrapper, .run-rows__scroll';
// The heading above a table names its scrolling box.
function headingAbove(el) {
    return [...document.querySelectorAll('h2, h3, h4')].filter((h) => h.getClientRects().length
        && h.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING).pop();
}
// Safari and the macOS window give a scrolling box no keyboard focus of its own.
function letKeyboardScroll(el) {
    const scrolls = el.scrollHeight - el.clientHeight > 2 || el.scrollWidth - el.clientWidth > 2;
    if (!scrolls) {
        ['tabindex', 'role', 'aria-label'].forEach((name) => el.removeAttribute(name));
        return;
    }
    if (el.tabIndex === 0 && el.hasAttribute('aria-label')) return;
    // A table in a closed region has the name of the region.
    const region = el.closest('details');
    const heading = (region && region.querySelector(':scope > summary')) || headingAbove(el);
    el.tabIndex = 0;
    el.setAttribute('role', 'region');
    el.setAttribute('aria-label', `${heading ? heading.textContent.trim() : 'Results'}, table`);
}
function updateScrollHint(el) {
    letKeyboardScroll(el);
    const more = el.scrollHeight - el.clientHeight - el.scrollTop > 2;
    el.classList.toggle('has-more-below', more);
}
function updateAllScrollHints() {
    document.querySelectorAll(SCROLL_HINT_SELECTOR).forEach(updateScrollHint);
}
let scrollHintFrame = 0;
function queueScrollHints() {
    if (scrollHintFrame) return;
    scrollHintFrame = window.requestAnimationFrame(() => {
        scrollHintFrame = 0;
        updateAllScrollHints();
    });
}
document.addEventListener('scroll', (e) => {
    const t = e.target;
    if (t && t.matches && t.matches(SCROLL_HINT_SELECTOR)) updateScrollHint(t);
}, true);
window.addEventListener('resize', queueScrollHints);
document.addEventListener('DOMContentLoaded', () => {
    new MutationObserver(queueScrollHints).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['class', 'open'] });
    queueScrollHints();
});

// Graphics open large inside the app window. Each result, exploration and inference
// graphic gets a corner button; the viewer shows the graphic's current image at up
// to 90 percent of the window and closes on Esc, the close button or a click outside.
const EXPANDABLE_GRAPHIC_SELECTOR = 'img.result-graphic, #correlationMatrixImage, #pairplotImage, #sampleMapImage, #inferenceGraphic';
function graphicViewer() {
    let viewer = document.getElementById('graphicViewer');
    if (viewer) return viewer;
    viewer = document.createElement('div');
    viewer.id = 'graphicViewer';
    viewer.className = 'graphic-viewer hidden';
    viewer.setAttribute('role', 'dialog');
    viewer.setAttribute('aria-modal', 'true');
    viewer.setAttribute('aria-label', 'Enlarged graphic');
    viewer.innerHTML = '<div class="graphic-viewer__frame"><button type="button" class="graphic-viewer__close" aria-label="Close the enlarged graphic">&times;</button><img alt=""></div>';
    document.body.appendChild(viewer);
    keepTabInside(viewer);
    const close = () => {
        viewer.classList.add('hidden');
        if (viewer.returnFocus) viewer.returnFocus.focus();
    };
    viewer.querySelector('.graphic-viewer__close').addEventListener('click', close);
    viewer.addEventListener('click', (e) => { if (e.target === viewer) close(); });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !viewer.classList.contains('hidden')) close();
    });
    return viewer;
}
function openGraphicViewer(img, opener) {
    const viewer = graphicViewer();
    const big = viewer.querySelector('img');
    big.src = img.currentSrc || img.src;
    big.alt = img.alt || 'Graphic';
    viewer.returnFocus = opener;
    viewer.classList.remove('hidden');
    viewer.querySelector('.graphic-viewer__close').focus();
}
function addGraphicExpandButtons() {
    document.querySelectorAll(EXPANDABLE_GRAPHIC_SELECTOR).forEach((img) => {
        const parent = img.parentElement;
        if (!parent || parent.classList.contains('graphic-expandable')) return;
        // A frame the size of the image, so the button sits on the graphic's own
        // corner rather than on the corner of the card around it.
        const holder = document.createElement('span');
        holder.className = 'graphic-expandable';
        parent.insertBefore(holder, img);
        holder.appendChild(img);
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'graphic-expand';
        btn.setAttribute('aria-label', 'Enlarge this graphic');
        btn.title = 'Enlarge';
        btn.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M1 6V1h5M10 1h5v5M15 10v5h-5M6 15H1v-5" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>';
        btn.addEventListener('click', () => openGraphicViewer(img, btn));
        holder.appendChild(btn);
    });
}
document.addEventListener('DOMContentLoaded', () => {
    new MutationObserver(() => window.requestAnimationFrame(addGraphicExpandButtons))
        .observe(document.body, { childList: true, subtree: true });
    addGraphicExpandButtons();
});

/* The AutoML settings list is titled with the intensity it describes. */
function updateAutomlSettingsTitle() {
    const select = document.getElementById('automlIntensity');
    const title = document.getElementById('automlSettingsTitle');
    if (!select || !title) return;
    const label = select.options[select.selectedIndex]?.text || '';
    title.textContent = `Parameters for AutoML ${label}`;
}
document.addEventListener('DOMContentLoaded', () => {
    const select = document.getElementById('automlIntensity');
    if (select) select.addEventListener('change', updateAutomlSettingsTitle);
    updateAutomlSettingsTitle();
});
