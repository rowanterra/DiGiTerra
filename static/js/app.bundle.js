// === init.js ===
/**
 * DiGiTerra init: theme and fallback helpers. Load early (e.g. in head) for theme; sets goToModelPreprocessing for body.
 */
(function() {
    'use strict';
    // Theme: light by default; dark only when the toggle stored "dark".
    // The class goes on html at once (before first paint) and on body when it exists.
    var KEY = 'digiterra-theme';
    function stored() {
        try { return window.localStorage.getItem(KEY); } catch (e) { return null; }
    }
    function apply(dark) {
        document.documentElement.classList.toggle('dark-mode', dark);
        if (document.body) document.body.classList.toggle('dark-mode', dark);
        var btn = document.getElementById('themeToggle');
        if (btn) {
            btn.setAttribute('aria-pressed', dark ? 'true' : 'false');
            // A sun in the dark theme and a moon in the light one: each shows the
            // theme a click switches to. The label carries the words.
            btn.textContent = dark ? '\u2600\uFE0E' : '\u263E\uFE0E';
            btn.title = dark ? 'Switch to the light theme' : 'Switch to the dark theme';
            btn.setAttribute('aria-label', btn.title);
        }
    }
    apply(stored() === 'dark');
    document.addEventListener('DOMContentLoaded', function() {
        apply(stored() === 'dark');
        var btn = document.getElementById('themeToggle');
        if (!btn) return;
        btn.addEventListener('click', function() {
            var dark = !document.body.classList.contains('dark-mode');
            try { window.localStorage.setItem(KEY, dark ? 'dark' : 'light'); } catch (e) { /* storage blocked */ }
            apply(dark);
        });
    });
})();

// Fallback so "Continue to Model Preprocessing" works even if main script fails or is cached
window.goToModelPreprocessing = window.goToModelPreprocessing || function() {
    var s = document.getElementById('userInputSection');
    var u = document.getElementById('fileuploaddiv');
    if (s) {
        s.classList.remove('hidden');
        s.style.display = '';
    }
    if (u) {
        u.classList.add('hidden');
    }
    var tabs = document.querySelectorAll('.tab-button[data-tab]');
    if (tabs && tabs.forEach) {
        tabs.forEach(function(b) {
            b.classList.toggle('active', b.dataset.tab === 'model-preprocessing');
        });
    }
    window.scrollTo(0, 0);
};


// === column_names.js ===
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


// === core.js ===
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


// === upload.js ===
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

/** The charts, tables and downloads of Data Exploration describe the table before a change. */
function clearDataExploration() {
    ['explorationOutput', 'dataExploration'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.innerHTML = '';
    });
}

/* The column selections that a person types. The fields for categories are not in the list,
   because the page fills them. */
const TYPED_COLUMN_FIELDS = COLUMN_LETTER_FIELDS.filter((id) => !['transformerColumn', 'specificVariableSelect'].includes(id));

// The selections that an example or a known header row filled in, which are nobody's work.
let filledInSelections = {};

const typedSelections = () => Object.fromEntries(TYPED_COLUMN_FIELDS.map((id) => {
    const field = document.getElementById(id);
    return [id, field ? field.value.trim() : ''];
}));

/** What a new file removes from the page, in words. An empty list needs no question. */
function workOnTheTable() {
    if (!window.uploadSerial || !window.uploadedColumnNames) return [];
    const work = [];
    const selections = typedSelections();
    const types = categoryChoicesOfTheTable().size > 0 || categoryChoices.skipped.size > 0
        || Boolean(sheet && sheet.serial === window.uploadSerial && sheet.columns.some((c) => c.read_as_number));
    if (types) work.push('the changed column types');
    if (TYPED_COLUMN_FIELDS.some((id) => selections[id] && selections[id] !== filledInSelections[id])) work.push('the selected columns (unless the new file has the same column names)');
    if (uploadedJoinedFiles.length) work.push('the joined file');
    if (window.pastValuesTimeColumn !== null) work.push('the past-value columns');
    if (['explorationOutput', 'dataExploration'].some((id) => (document.getElementById(id) || {}).innerHTML)) work.push('the graphics and tables of Data Exploration');
    if (runsOfPage.results) work.push('the model results');
    return work;
}

/** Ask before a new file removes work. The answer is true when the new file can replace the table. */
function mayReplaceTable(newName) {
    const work = workOnTheTable();
    const dialog = document.getElementById('replaceDialog');
    if (!work.length || !dialog) return Promise.resolve(true);
    const last = work.pop();
    const list = work.length ? `${work.join(', ')}${work.length > 1 ? ',' : ''} and ${last}` : last;
    document.getElementById('replaceDialogText').innerHTML = `The file ${columnNameHtml(newName)} replaces `
        + `${columnNameHtml(uploadedFileName)} and removes ${list}.`;
    document.getElementById('replaceDialogSave').classList.toggle('hidden', !runsOfPage.results);
    return new Promise((resolve) => {
        dialog.returnValue = '';
        // Escape closes the dialog without a value, so the table stays.
        dialog.addEventListener('close', () => resolve(dialog.returnValue === 'replace'), { once: true });
        dialog.showModal();
        document.getElementById('replaceDialogKeep').focus();
    });
}

// A file that is dropped beside a file field would open in place of the page, and the work
// would be gone. A drop on the field selects the file, and Upload asks as for a chosen file.
['dragover', 'drop'].forEach((type) => window.addEventListener(type, (event) => {
    const files = event.dataTransfer && [...event.dataTransfer.types].includes('Files');
    if (!files || (event.target.closest && event.target.closest('input[type="file"]'))) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'none';
}));

document.getElementById('replaceDialogZip').addEventListener('click', () => downloadResultsSoFar());

/* A column with values such as <0.5 is text until a rule replaces the values, so the graphics
   and tables of Data Exploration leave it out. The line on that page names these columns. */
let columnsWithLimits = {};
window.showColumnsWithLimits = (columns, rule = '') => {
    if (columns) columnsWithLimits = columns;
    const note = document.getElementById('exploreLimitNote');
    if (!note) return;
    // The order of the file. The answer of the server has the names in alphabetical order.
    const names = (window.uploadedColumnNames || []).filter((n) => Object.hasOwn(columnsWithLimits, n));
    const one = names.length === 1;
    const hide = !names.length || (rule !== '' && rule !== 'text');
    const kinds = ['below', 'above'].filter((k) => names.some((n) => columnsWithLimits[n][`${k}_limit`]));
    // The sheet marks each of the columns, so a long list is cut here.
    const list = names.length > 8
        ? `${names.slice(0, 7).map(columnNameHtml).join(', ')}, and ${names.length - 7} more`
        : columnListHtml(names);
    note.innerHTML = hide ? '' : `<p class="run-note run-note-warn">The ${one ? 'column' : 'columns'} ${list} ${one ? 'has' : 'have'} values ${kinds.join(' or ') || 'below'} a detection limit, and this page leaves ${one ? 'it' : 'them'} out until a rule on Model Preprocessing replaces the values.</p>`;
    note.classList.toggle('hidden', hide);
};

/**
 * Put a table that the server read on the page: the file name, the shape, the column
 * names and the notes. An upload and a join both end here.
 */
function applyUploadedTable(data, fileName) {
    uploadedFileName = fileName;
    clearDataExploration();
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
    window.showColumnsWithLimits(data.detection_limit_columns || {});

    // show the divs for preprocessing and selecting targets, indicators, output type, etc
    let columnDiv = document.getElementById('columnsection');
    columnDiv.classList.remove('hidden');

    columnSelection.dataset.ready = 'false';
    columnSelection.style.display = 'none';
    // Anything that has to run once the columns are on the page listens for this.
    const selectionsBefore = typedSelections();
    document.dispatchEvent(new CustomEvent('digiterra:upload-complete', { detail: { ok: true, joined: uploadedJoinedFiles.length > 0 } }));
    const selectionsAfter = typedSelections();
    TYPED_COLUMN_FIELDS.forEach((id) => {
        if (selectionsAfter[id] !== selectionsBefore[id]) filledInSelections[id] = selectionsAfter[id];
    });

    // getting names of the first and last columns and their letter index
    indicatorsSelect.innerHTML = '';
    predictorsSelect.innerHTML = '';
    let lastColVal = getColumnLetter(data.numcols - 1)
    const columnList = document.getElementById('columnList');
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

    // The card of #columnList is not drawn, so the notes have a block of their own. After an
    // upload the block is above the sheet, and the sheet itself marks the columns that a note
    // of one column would name. After a join the block is on Data Exploration.
    const joined = uploadedJoinedFiles.length > 0;
    ['uploadNotes', 'sheetNotes'].forEach((id) => {
        const uploadNotes = document.getElementById(id);
        if (!uploadNotes) return;
        const notes = [];
        // The columns that wait for a rule have their own line on Data Exploration.
        const waiting = joined && window.uploadDetectionLimitCount > 0;
        if (joined && !waiting && data.detection_limits_note) notes.push(String(data.detection_limits_note));
        const shown = waiting ? [data.detection_limits_note] : joined ? [] : [data.detection_limits_note, data.missing_codes_note, data.zeros_in_front_note, data.number_codes_note].filter(Boolean);
        (Array.isArray(data.warnings) ? data.warnings : []).forEach((w) => {
            const text = String(w || '').trim();
            if (text && !notes.includes(text) && !shown.some((s) => text.startsWith(s))) notes.push(text);
        });
        if (joined !== (id === 'uploadNotes')) notes.length = 0;
        uploadNotes.innerHTML = notes.map((n) => `<p class="run-note run-note-warn">${columnNamesHtml(n)}</p>`).join('');
        uploadNotes.classList.toggle('hidden', notes.length === 0);
    });

    // After an upload the page stays and shows the sheet. A join starts and ends on Data Exploration.
    showTab(joined ? 'processing' : 'upload');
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

    // A form that is sent again behind the open question has the same answer.
    if (document.getElementById('replaceDialog').open) return;
    if (!await mayReplaceTable(fileInput.files[0].name)) {
        // The field no longer names the refused file, and an example fills in nothing.
        fileInput.value = '';
        document.dispatchEvent(new CustomEvent('digiterra:upload-complete', { detail: { ok: false } }));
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

        // The results on the page are of the earlier file, and the page would show them beside the name of the new one.
        clearModelResults();
        runsOfPage.results = '';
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
    clearDataExploration();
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
        ...exploreCleaning(),
    };

    const uploadAtStart = window.uploadSerial;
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
        // The table changed while the server calculated, so the answer is of the earlier table.
        if (window.uploadSerial !== uploadAtStart) return;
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
            <a class="export-button" href="${pdfHref}" onclick="return downloadFile('correlation_matrices.pdf', '${pdfDownloadName}')">Graphics PDF</a>
            <a class="export-button" href="${xlsxHref}" onclick="return downloadFile('correlation_matrices.xlsx', '${xlsxDownloadName}')">Stats XLSX</a>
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
        // The descriptions of the two graphics, for a screen reader.
        const correlationText = (key) => {
            const option = correlationOptions.find((o) => o.key === key);
            return `${option ? `${option.label} correlation` : 'Correlation'} matrix of ${numericColumns.length} columns${numericColumns.length <= 12 ? `: ${numericColumns.join(', ')}` : ''}`;
        };
        const pairplotText = (x, y) => (x && y ? `Pairplot of ${x} and ${y}: a histogram of each column and scatter plots of the two` : 'Pairplot');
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
                    <img id="correlationMatrixImage" src="${withCacheBust(initialSrc)}" alt="${escapeHtml(correlationText(initialKey))}">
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
                    <img id="pairplotImage" src="${withCacheBust(pairplotImage)}" alt="${escapeHtml(pairplotText(numericColumns[0], numericColumns[1]))}">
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
                matrixImage.alt = correlationText(selectedKey)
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
                const drawn = { x: pairplotXSelect.value, y: pairplotYSelect.value };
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
                            ...drawn,
                            colsIgnore: colsIgnore,
                            ...exploreCleaning(),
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
                                currentImg.alt = pairplotText(drawn.x, drawn.y);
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

/** The choices of Blanks and zeros as the server reads them: "none" keeps the blanks or the zeros. */
function exploreCleaning() {
    const value = (id, other) => document.getElementById(id)?.value || other;
    const blanks = value('exploreImputeStrategy', 'keep');
    const zeros = value('exploreZeroHandle', 'keep');
    return {
        dropMissing: blanks === 'keep' ? 'none' : value('exploreDropMissing', 'indicator'),
        imputeStrategy: blanks === 'keep' ? 'none' : blanks,
        dropZero: zeros === 'keep' ? 'none' : value('exploreDrop0', 'indicator'),
        zeroHandle: zeros === 'keep' ? 'drop' : zeros,
    };
}


// === sheet.js ===
/**
 * The uploaded table as a sheet on Upload and View File. Depends on core.js, column_names.js
 * and the category choices of preprocess.js.
 *
 * The page has the rows and columns that are in view, with empty space for the others, so a
 * table with many cells scrolls without delay. The cells come from the server in blocks.
 */
const SHEET_ROW_HEIGHT = 25;
const SHEET_BLOCK_ROWS = 100;
const SHEET_BLOCK_COLUMNS = 50;
const SHEET_BLOCKS_KEPT = 60;
// A browser limits the height of one element, so the sheet ends at this row.
const SHEET_MOST_ROWS = 500000;
const SHEET_ROW_NUMBER_WIDTH = 58;
const SHEET_TYPES = { number: 'Number', category: 'Category', date: 'Date', text: 'Text', true_false: 'True/False', blank: 'Blank' };

const SHEET_WAS = { number: 'a number', category: 'a category', date: 'a date', text: 'text', true_false: 'True and False' };
let sheet = null;

const sheetEl = (id) => document.getElementById(id);

/** Show or hide the sheet. A new table, a join or new columns load the sheet again. */
// eslint-disable-next-line no-unused-vars
function showSheet(shown) {
    const section = sheetEl('sheetSection');
    if (!section) return;
    section.classList.toggle('hidden', !shown);
    if (!shown) return;
    if (!sheet || sheet.serial !== (window.uploadSerial || 0)) loadSheet();
    // The page of the sheet is still hidden here, and a hidden box has no size to draw in.
    else requestAnimationFrame(() => drawSheet(true));
}

async function sheetAnswer(path) {
    const response = await fetch(withApiRoot(path));
    const answer = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(answer.error || `The server returned ${response.status}.`);
    return answer;
}

/** The types of the columns are known. The table of a join is read here too. */
// eslint-disable-next-line no-unused-vars
async function sheetReady() {
    if (!checkHasDataForExploration()) return;
    if (!sheet || sheet.serial !== (window.uploadSerial || 0)) loadSheet();
    await sheet.loading;
}

/** Dates, and text that differs in almost every row. */
// eslint-disable-next-line no-unused-vars
function sheetSkipsByDefault(index) {
    const column = sheet && sheet.serial === (window.uploadSerial || 0) ? sheet.columns[index] : null;
    return Boolean(column) && ['date', 'text'].includes(column.kind);
}

function loadSheet() {
    const mine = { serial: window.uploadSerial || 0, columns: [], rows: 0, blocks: new Map(), picked: null };
    sheet = mine;
    mine.loading = readSheet(mine);
}

async function readSheet(mine) {
    sheetEl('sheetName').textContent = uploadedFileName;
    sheetEl('sheetShape').textContent = '';
    sheetEl('sheetNextOdd').classList.add('hidden');
    sheetEl('sheetBox').innerHTML = '';
    sheetEl('sheetReason').textContent = 'Reading the columns...';
    try {
        const answer = await sheetAnswer('/table-view');
        if (sheet !== mine) return;
        mine.columns = answer.columns;
        mine.rows = answer.rows;
    } catch (error) {
        if (sheet === mine) {
            sheet = null;
            sheetEl('sheetReason').textContent = error.message;
        }
        return;
    }
    mine.lefts = [0];
    mine.columns.forEach((column, i) => {
        const letters = Math.max(column.name.length + 1, column.longest, 11);
        mine.lefts.push(mine.lefts[i] + Math.min(210, Math.round(letters * 7.4) + 22));
    });
    const rows = `${mine.rows.toLocaleString()} ${mine.rows === 1 ? 'row' : 'rows'}`;
    const columns = `${mine.columns.length.toLocaleString()} ${mine.columns.length === 1 ? 'column' : 'columns'}`;
    const cut = mine.rows > SHEET_MOST_ROWS ? ` (the first ${SHEET_MOST_ROWS.toLocaleString()} rows are shown)` : '';
    sheetEl('sheetShape').textContent = `${rows}, ${columns}${cut}`;
    const box = sheetEl('sheetBox');
    box.innerHTML = `<table class="sheet-table" aria-rowcount="${mine.rows + 2}" aria-colcount="${mine.columns.length + 1}"></table>`;
    box.scrollTop = 0;
    box.scrollLeft = 0;
    sheetEl('sheetReason').textContent = '';
    drawSheet(true);
}

/** Whether the column is encoded as categories: the choice of a person, or else the default. */
function sheetEncoded(column) {
    const chosen = categoryChoicesOfTheTable().get(column.index);
    return chosen === undefined ? isSheetText(column) : chosen;
}

const isSheetText = (column) => ['category', 'text', 'date'].includes(column.kind);

/** The type that the menu shows. */
function sheetType(column) {
    if (column.kind === 'blank') return 'blank';
    if (isSkippedFeature(column.index)) return column.kind === 'date' ? 'date' : 'text';
    if (sheetEncoded(column)) return 'category';
    return isSheetText(column) ? 'text' : column.kind;
}

/** A person changed the type, so the reason has its answer. */
const sheetChanged = (column) => sheetType(column) !== column.kind || Boolean(column.read_as_number);
const sheetIsOdd = (column) => Boolean(column.reason) && !sheetChanged(column);

const SHEET_MENUS = {
    number: ['number', 'category', 'text'],
    category: ['number', 'category', 'text'],
    text: ['number', 'category', 'text'],
    true_false: ['true_false', 'category', 'text'],
    date: ['date', 'category'],
    blank: ['blank'],
};

function sheetMenu(column) {
    const now = sheetType(column);
    const options = SHEET_MENUS[column.kind].map((t) => `<option value="${t}"${t === now ? ' selected' : ''}>${SHEET_TYPES[t]}</option>`).join('');
    const label = `Type of column ${getColumnLetter(column.index)}, ${column.name}`;
    return `<select class="sheet-type${sheetChanged(column) ? ' is-changed' : ''}" data-column="${column.index}" aria-label="${escapeHtml(label)}"${now === 'blank' ? ' disabled' : ''}>${options}</select>`;
}

function sheetBlock(row, column) {
    const key = `${row},${column}`;
    const mine = sheet;
    if (!mine.blocks.has(key)) {
        const block = { cells: null, marks: new Set() };
        mine.blocks.set(key, block);
        if (mine.blocks.size > SHEET_BLOCKS_KEPT) mine.blocks.delete(mine.blocks.keys().next().value);
        const part = `row=${row}&rows=${SHEET_BLOCK_ROWS}&column=${column}&columns=${SHEET_BLOCK_COLUMNS}`;
        sheetAnswer(`/table-view/cells?${part}`).then((answer) => {
            block.cells = answer.cells;
            answer.marks.forEach(([r, c]) => block.marks.add(`${r},${c}`));
            if (sheet === mine) drawSheet(true);
        }).catch((error) => {
            if (sheet !== mine) return;
            mine.blocks.delete(key);
            sheetEl('sheetReason').textContent = error.message;
        });
    }
    return mine.blocks.get(key);
}

/** Draw the part of the table that is in view. */
function drawSheet(always) {
    const box = sheetEl('sheetBox');
    const table = box.querySelector('table');
    if (!sheet || !sheet.lefts || !table || !box.clientHeight) return;
    const { columns, lefts } = sheet;
    const rows = Math.min(sheet.rows, SHEET_MOST_ROWS);
    const firstRow = Math.max(0, Math.floor(box.scrollTop / SHEET_ROW_HEIGHT) - 8);
    const lastRow = Math.min(rows, Math.ceil((box.scrollTop + box.clientHeight) / SHEET_ROW_HEIGHT) + 8);
    let first = lefts.findIndex((left, i) => i === columns.length - 1 || lefts[i + 1] > box.scrollLeft);
    let last = lefts.findIndex((left) => left > box.scrollLeft + box.clientWidth);
    first = Math.max(0, first - 2);
    last = last < 0 ? columns.length : Math.min(columns.length, last + 2);
    const part = [firstRow, lastRow, first, last].join();
    if (!always && part === sheet.part) return;
    // A menu that has the focus keeps it when the cells arrive.
    const focused = document.activeElement && document.activeElement.closest('.sheet-type');
    const focusedColumn = focused ? focused.dataset.column : null;
    sheet.part = part;
    const shown = columns.slice(first, last);
    const before = lefts[first];
    const after = lefts[columns.length] - lefts[last];
    const space = (tag) => [before ? `<${tag} class="sheet-space" aria-hidden="true"></${tag}>` : '', after ? `<${tag} class="sheet-space" aria-hidden="true"></${tag}>` : ''];
    const [thBefore, thAfter] = space('th');
    const [tdBefore, tdAfter] = space('td');
    const classOf = (c) => [sheetIsOdd(c) ? 'is-odd' : '', sheet.picked === c.index ? 'is-picked' : ''].join(' ');
    const widths = `<col style="width:${SHEET_ROW_NUMBER_WIDTH}px">${before ? `<col style="width:${before}px">` : ''}`
        + shown.map((c) => `<col style="width:${lefts[c.index + 1] - lefts[c.index]}px">`).join('')
        + (after ? `<col style="width:${after}px">` : '');
    const letters = shown.map((c) => `<th scope="col" class="${classOf(c)}" aria-colindex="${c.index + 2}" data-column="${c.index}">${getColumnLetter(c.index)}</th>`).join('');
    const names = shown.map((c) => `<th scope="col" class="${classOf(c)}" aria-colindex="${c.index + 2}" data-column="${c.index}"><bdi class="sheet-column-name" title="${escapeHtml(c.name)}">${escapeHtml(c.name)}</bdi>${sheetMenu(c)}</th>`).join('');
    let body = '';
    for (let r = firstRow; r < lastRow; r += 1) {
        const blockRow = Math.floor(r / SHEET_BLOCK_ROWS) * SHEET_BLOCK_ROWS;
        const cells = shown.map((c) => {
            const blockColumn = Math.floor(c.index / SHEET_BLOCK_COLUMNS) * SHEET_BLOCK_COLUMNS;
            const block = sheetBlock(blockRow, blockColumn);
            const text = block.cells ? (block.cells[r - blockRow] || [])[c.index - blockColumn] || '' : '';
            const right = !isSheetText(c) && sheetType(c) !== 'category' ? 'is-number' : '';
            const marked = sheetIsOdd(c) && block.marks.has(`${r - blockRow},${c.index - blockColumn}`) ? 'is-odd' : '';
            return `<td class="${right} ${marked}" aria-colindex="${c.index + 2}" title="${escapeHtml(text)}">${escapeHtml(text)}</td>`;
        }).join('');
        body += `<tr aria-rowindex="${r + 3}"><th scope="row">${(r + 1).toLocaleString()}</th>${tdBefore}${cells}${tdAfter}</tr>`;
    }
    const gap = (height) => (height > 0 ? `<tr aria-hidden="true" class="sheet-gap"><td colspan="${shown.length + 3}" style="height:${height}px"></td></tr>` : '');
    table.style.width = `${SHEET_ROW_NUMBER_WIDTH + lefts[columns.length]}px`;
    table.innerHTML = `<colgroup>${widths}</colgroup><thead>`
        + `<tr class="sheet-letters"><th></th>${thBefore}${letters}${thAfter}</tr>`
        + `<tr class="sheet-names"><th></th>${thBefore}${names}${thAfter}</tr></thead>`
        + `<tbody>${gap(firstRow * SHEET_ROW_HEIGHT)}${body}${gap((rows - lastRow) * SHEET_ROW_HEIGHT)}</tbody>`;
    if (focusedColumn !== null) {
        const again = table.querySelector(`.sheet-type[data-column="${focusedColumn}"]`);
        if (again) again.focus({ preventScroll: true });
    }
    const odd = columns.filter(sheetIsOdd).length;
    const next = sheetEl('sheetNextOdd');
    next.classList.toggle('hidden', !odd);
    next.textContent = `${odd} ${odd === 1 ? 'column' : 'columns'} to check ›`;
}

function sheetSay(html) {
    sheetEl('sheetReason').innerHTML = html;
}

function sheetButton(text, action) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'link-button';
    button.textContent = text;
    button.addEventListener('click', action);
    sheetEl('sheetReason').append(' ', button);
}

/** Say why the column is marked, or which type was changed. */
function pickSheetColumn(index, scroll) {
    const column = sheet.columns[index];
    sheet.picked = index;
    const name = columnNameHtml(column.name);
    if (sheetChanged(column)) {
        const now = sheetType(column);
        const was = column.read_as_number ? 'text' : SHEET_WAS[column.kind];
        const blanks = column.blanks_made
            ? ` ${column.blanks_made.toLocaleString()} ${column.blanks_made === 1 ? 'cell with other text is' : 'cells with other text are'} blank.` : '';
        sheetSay(`${name} was read as ${was} and now has the type ${SHEET_TYPES[now]}${now === 'text' ? ', and the models skip the column' : ''}.${blanks}`);
        sheetButton('Undo', () => undoSheetType(index));
    } else if (column.reason) {
        const rule = column.limits || column.codes ? ' The rule for these values is on Model Preprocessing.' : '';
        const skip = isSkippedFeature(index) ? ', and the models skip the column until the type is changed' : '';
        sheetSay(`${name} ${escapeHtml(column.reason)}${skip}.${rule}`);
    } else {
        sheetSay('');
    }
    if (scroll) {
        const box = sheetEl('sheetBox');
        box.scrollLeft = Math.max(0, sheet.lefts[index] - 150);
        if (column.first_row !== null) box.scrollTop = Math.max(0, (column.first_row - 3) * SHEET_ROW_HEIGHT);
    }
    drawSheet(true);
}

async function postColumnType(body) {
    const response = await fetch(withApiRoot('/column-type'), {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    const answer = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(answer.error || `The server returned ${response.status}.`);
    return answer;
}

/** The server read the cells of a column again. The other choices of the page stay. */
async function applyColumnType(index, type) {
    const mine = sheet;
    const answer = await postColumnType({ column: index, type });
    window.uploadDetectionLimitNote = answer.detection_limits_note || '';
    window.uploadDetectionLimitCount = Number(answer.detection_limit_count) || 0;
    if (window.resetDetectionLimitRule) window.resetDetectionLimitRule();
    window.showColumnsWithLimits(answer.detection_limit_columns || {});
    clearDataExploration();
    const view = await sheetAnswer('/table-view');
    if (sheet !== mine) return;
    mine.columns = view.columns;
    mine.blocks.clear();
    chooseColumnType(index, isSheetText(mine.columns[index]), sheetSkipsByDefault(index), isSheetText(mine.columns[index]));
    pickSheetColumn(index, false);
}

function sheetFailed(index) {
    return (error) => {
        sheet.picked = index;
        drawSheet(true);
        sheetSay(columnNamesHtml(error.message));
    };
}

function undoSheetType(index) {
    const column = sheet.columns[index];
    if (column.read_as_number) {
        applyColumnType(index, 'file').catch(sheetFailed(index));
        return;
    }
    chooseColumnType(index, isSheetText(column), sheetSkipsByDefault(index), isSheetText(column));
    pickSheetColumn(index, false);
}

/** Text to Number: say what becomes blank before the table changes. */
async function askForNumbers(index) {
    const column = sheet.columns[index];
    const info = await postColumnType({ column: index, type: 'number', check: true });
    if (!info.blanks) {
        await applyColumnType(index, 'number');
        return;
    }
    sheet.picked = index;
    drawSheet(true);
    const cells = info.blanks === 1 ? '1 cell that is not a number' : `${info.blanks.toLocaleString()} cells that are not numbers`;
    sheetSay(`${columnNameHtml(column.name)} has ${cells}, such as ${escapeHtml(info.codes[0])}. The type Number makes ${info.blanks === 1 ? 'it' : 'them'} blank.`);
    sheetButton('Change to Number', () => applyColumnType(index, 'number').catch(sheetFailed(index)));
    sheetButton('Cancel', () => pickSheetColumn(index, false));
}

function changeSheetType(index, type) {
    const column = sheet.columns[index];
    if (type === 'number' && isSheetText(column)) {
        askForNumbers(index).catch(sheetFailed(index));
        return;
    }
    const text = isSheetText(column);
    const skipped = type === 'text' || type === 'date';
    // A skipped column keeps its default, so a later change back needs no record.
    chooseColumnType(index, skipped ? text : type === 'category', skipped, text);
    pickSheetColumn(index, false);
}

(function wireSheet() {
    const box = sheetEl('sheetBox');
    if (!box) return;
    let waiting = false;
    box.addEventListener('scroll', () => {
        if (waiting) return;
        waiting = true;
        requestAnimationFrame(() => { waiting = false; drawSheet(false); });
    });
    window.addEventListener('resize', () => drawSheet(false));
    box.addEventListener('change', (event) => {
        const menu = event.target.closest('.sheet-type');
        if (menu) changeSheetType(Number(menu.dataset.column), menu.value);
    });
    box.addEventListener('click', (event) => {
        const head = event.target.closest('thead th[data-column]');
        if (head && !event.target.closest('select')) pickSheetColumn(Number(head.dataset.column), false);
    });
    sheetEl('sheetNextOdd').addEventListener('click', () => {
        const odd = sheet.columns.filter(sheetIsOdd).map((c) => c.index);
        const next = odd.find((i) => sheet.picked === null || i > sheet.picked);
        pickSheetColumn(next === undefined ? odd[0] : next, true);
    });
    sheetEl('continueToExplorationButton').addEventListener('click', () => showTab('processing'));
})();


// === sample_map.js ===
// --- Sample map of Data Exploration -------------------------------------------
// The rows of the file as points in two dimensions (/sample-map). PCA shows the two
// directions with the largest variance. t-SNE keeps near neighbors together. The
// server computes the map, draws the figure, and writes the sentences under it.

const SAMPLE_MAP_HELP = {
    sampleMapType: 'PCA plots the two directions with the largest variance. t-SNE plots similar samples close together, and the distance between two groups has no meaning.',
    sampleMapColor: 'Colors the points by the values of one column, and the color does not move a point. The map uses the columns in Columns to explore.',
    sampleMapPerplexity: 'About how many neighbors t-SNE uses for each sample, usually 5 to 50. The value must be less than the number of samples. Empty uses 30, or less for a small table.',
    sampleMapSeed: 'Empty starts t-SNE from the PCA map, and a repeat with this data gives the same map. A whole number starts t-SNE from random positions.',
};

/* eslint-disable-next-line no-unused-vars */
function sampleMapPanelHtml() {
    const names = Array.isArray(window.uploadedColumnNames) ? window.uploadedColumnNames : [];
    const options = names
        .map((name) => `<option value="${escapeHtml(String(name))}">${escapeHtml(String(name))}</option>`)
        .join('');
    return `
        <div class="sample-map-graphic" id="sampleMapPanel">
            <div class="matrix-heading">
                <h3>Sample Map</h3>
                <span class="matrix-control"><label for="sampleMapType">Map type</label>
                <select id="sampleMapType">
                    <option value="pca">PCA</option>
                    <option value="tsne">t-SNE</option>
                </select></span>
                <span class="matrix-control"><label for="sampleMapColor">Color by</label>
                <select id="sampleMapColor">
                    <option value="">No color</option>
                    ${options}
                </select></span>
                <span class="matrix-control hidden" id="sampleMapPerplexityControl"><label for="sampleMapPerplexity">Perplexity</label>
                <input type="number" id="sampleMapPerplexity" min="1" step="any" placeholder="30"></span>
                <span class="matrix-control hidden" id="sampleMapSeedControl"><label for="sampleMapSeed">Seed</label>
                <input type="number" id="sampleMapSeed" min="0" step="1" placeholder="none"></span>
            </div>
            <div id="sampleMapError" class="hidden"></div>
            <p id="sampleMapStatus" class="field-note" role="status" aria-live="polite"></p>
            <div class="sample-map-body">
                <img id="sampleMapImage" class="hidden" alt="">
                <div class="sample-map-notes">
                    <p id="sampleMapSummary" class="sample-map-summary"></p>
                    <div id="sampleMapDownloads" class="corr-downloads"></div>
                    <details id="sampleMapMore" class="app-details hidden">
                        <summary>More about this map</summary>
                        <ul id="sampleMapText" class="sample-map-text"></ul>
                        <div id="sampleMapWeights"></div>
                    </details>
                </div>
            </div>
        </div>
    `;
}

function sampleMapWeightsTable(pca) {
    const box = document.getElementById('sampleMapWeights');
    if (!box) return;
    box.innerHTML = '';
    if (!pca || !Array.isArray(pca.weights) || !pca.weights.length) return;
    const wrapper = document.createElement('div');
    wrapper.className = 'model-stats-table-wrapper';
    const table = document.createElement('table');
    table.className = 'stats-table model-stats-table sample-map-weights';
    const caption = document.createElement('caption');
    caption.textContent = pca.weights_total > pca.weights.length
        ? `Column weights on PC1 and PC2: the ${pca.weights.length} largest of ${pca.weights_total}`
        : 'Column weights on PC1 and PC2';
    table.appendChild(caption);
    const head = document.createElement('tr');
    ['column', 'PC1', 'PC2'].forEach((label) => {
        const th = document.createElement('th');
        th.textContent = label;
        th.scope = 'col';
        head.appendChild(th);
    });
    const thead = document.createElement('thead');
    thead.appendChild(head);
    table.appendChild(thead);
    const body = document.createElement('tbody');
    pca.weights.forEach((row) => {
        const tr = document.createElement('tr');
        [String(row.column), Number(row.pc1).toFixed(3), Number(row.pc2).toFixed(3)].forEach((value) => {
            const td = document.createElement('td');
            td.textContent = value;
            tr.appendChild(td);
        });
        body.appendChild(tr);
    });
    table.appendChild(body);
    wrapper.appendChild(table);
    box.appendChild(wrapper);
}

function sampleMapDownloadLink(file, downloadName, label) {
    const link = document.createElement('a');
    link.href = `${withApiRoot('/download/' + file)}?download_name=${encodeURIComponent(downloadName)}${fileQuery(file)}`;
    link.addEventListener('click', (event) => {
        if (!downloadFile(file, downloadName)) event.preventDefault();
    });
    link.className = 'export-button';
    link.textContent = label;
    return link;
}

/* The request of the last Evaluate click (columns, blanks, zeros) is the base of each map request. */
/* eslint-disable-next-line no-unused-vars */
function initSampleMap(baseRequest) {
    const typeSelect = document.getElementById('sampleMapType');
    const colorSelect = document.getElementById('sampleMapColor');
    const perplexityInput = document.getElementById('sampleMapPerplexity');
    const seedInput = document.getElementById('sampleMapSeed');
    const image = document.getElementById('sampleMapImage');
    const errorBox = document.getElementById('sampleMapError');
    const status = document.getElementById('sampleMapStatus');
    const textList = document.getElementById('sampleMapText');
    const downloads = document.getElementById('sampleMapDownloads');
    if (!typeSelect || !colorSelect || !image) return;

    if (typeof window.attachParameterHelp === 'function') {
        Object.keys(SAMPLE_MAP_HELP).forEach((id) => {
            const control = document.getElementById(id);
            const label = document.querySelector(`label[for="${id}"]`);
            if (control && label) window.attachParameterHelp(label, `sample_map_${id}`, control, SAMPLE_MAP_HELP[id]);
        });
    }

    let serial = 0;
    const draw = async () => {
        const request = serial + 1;
        serial = request;
        const tsne = typeSelect.value === 'tsne';
        document.getElementById('sampleMapPerplexityControl').classList.toggle('hidden', !tsne);
        document.getElementById('sampleMapSeedControl').classList.toggle('hidden', !tsne);
        errorBox.innerHTML = '';
        hideElement(errorBox);
        status.textContent = tsne ? 'Computing the t-SNE map, and a large table takes up to a few minutes.' : 'Computing the PCA map.';
        image.style.opacity = '0.6';
        try {
            const response = await fetch('/sample-map', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    ...baseRequest,
                    method: typeSelect.value,
                    colorBy: colorSelect.value,
                    perplexity: tsne ? perplexityInput.value : '',
                    seed: tsne ? seedInput.value : '',
                }),
            });
            const data = await response.json().catch(() => ({}));
            // A later request replaced this one, so its answer is not drawn.
            if (request !== serial) return;
            status.textContent = '';
            image.style.opacity = '1';
            if (!response.ok) {
                showError(errorBox, data.error || `The map request failed (${response.status}).`);
                return;
            }
            keepFileMarks(data);
            image.src = `${data.image}${data.image.includes('?') ? '&' : '?'}t=${Date.now()}${fileQuery(data.image_file)}`;
            image.alt = (data.text && data.text[0]) || 'Sample map';
            image.classList.remove('hidden');
            document.getElementById('sampleMapSummary').innerHTML = columnNamesHtml(data.summary || '');
            document.getElementById('sampleMapMore').classList.remove('hidden');
            textList.innerHTML = '';
            (data.text || []).forEach((sentence) => {
                const item = document.createElement('li');
                item.innerHTML = columnNamesHtml(sentence);
                textList.appendChild(item);
            });
            sampleMapWeightsTable(data.pca);
            downloads.innerHTML = '';
            const stamp = formatDateTimeForFilename();
            downloads.appendChild(sampleMapDownloadLink(data.image_file, `dataexploration_sample_map_${data.method}_${stamp}.png`, 'Map PNG'));
            downloads.appendChild(sampleMapDownloadLink(data.coordinates_file, `dataexploration_sample_map_${data.method}_coordinates_${stamp}.csv`, 'Coordinates CSV'));
            if (data.pca && data.pca.weights_file) {
                downloads.appendChild(sampleMapDownloadLink(data.pca.weights_file, `dataexploration_sample_map_pca_weights_${stamp}.csv`, 'Weights CSV'));
            }
        } catch (error) {
            if (request !== serial) return;
            status.textContent = '';
            image.style.opacity = '1';
            showError(errorBox, `The map request failed: ${error.message || 'request error'}`);
        }
    };

    typeSelect.addEventListener('change', draw);
    colorSelect.addEventListener('change', draw);
    perplexityInput.addEventListener('change', draw);
    seedInput.addEventListener('change', draw);
    draw();
}


// === join.js ===
// --- Join a second file ----------------------------------------------------------
// A card on Data Exploration. The user selects a second file and the matching
// columns. The server counts the rows that match (/join/check), and the page shows
// the counts before the join. Join the Files sends the same file and columns to
// /join/apply, and the joined table then is the table of the session.

const JOIN_ACCEPTED = ['.csv', '.tsv', '.txt', '.xlsx', '.xlsm', '.parquet'];
const JOIN_MAX_PAIRS = 5;
let joinColumns = { first: [], second: [] };
let joinLastCheck = null;
let joinRequest = 0;

function joinEl(id) { return document.getElementById(id); }

function joinFile() {
    const input = joinEl('joinFile');
    return input && input.files && input.files.length ? input.files[0] : null;
}

function joinShowError(message) {
    const box = joinEl('joinError');
    if (!box) return;
    box.textContent = message || '';
    box.classList.toggle('hidden', !message);
}

function joinOption(select, value, label) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = label;
    select.appendChild(option);
}

function joinPairRow(first, second) {
    const row = document.createElement('div');
    row.className = 'join-pair';
    const number = joinEl('joinPairs').children.length + 1;
    [['first', joinColumns.first, first, 'first file'], ['second', joinColumns.second, second, 'second file']]
        .forEach(([side, names, chosen, words], index) => {
            const select = document.createElement('select');
            select.className = `join-column join-column-${side}`;
            select.setAttribute('aria-label', `Matching column ${number} of the ${words}`);
            joinOption(select, '', `-- Column of the ${words} --`);
            names.forEach((name) => joinOption(select, name, name));
            select.value = names.includes(chosen) ? chosen : '';
            select.addEventListener('change', joinRunCheck);
            row.appendChild(select);
            if (index === 0) {
                const equals = document.createElement('span');
                equals.className = 'join-equals';
                equals.textContent = '=';
                row.appendChild(equals);
            }
        });
    if (number > 1) {
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'join-remove';
        remove.textContent = 'Remove';
        remove.setAttribute('aria-label', `Remove matching column ${number}`);
        remove.addEventListener('click', () => { row.remove(); joinRunCheck(); });
        row.appendChild(remove);
    }
    joinEl('joinPairs').appendChild(row);
}

/** The selected pairs. null when a row has one column selected and the other empty. */
function joinSelectedPairs() {
    const first = [];
    const second = [];
    let complete = true;
    joinEl('joinPairs').querySelectorAll('.join-pair').forEach((row) => {
        const a = row.querySelector('.join-column-first').value;
        const b = row.querySelector('.join-column-second').value;
        if (!a && !b) return;
        if (!a || !b) { complete = false; return; }
        first.push(a);
        second.push(b);
    });
    return complete && first.length ? { first, second } : null;
}

function joinFormData(pairs) {
    const form = new FormData();
    form.append('file', joinFile());
    if (pairs) {
        form.append('firstColumns', JSON.stringify(pairs.first));
        form.append('secondColumns', JSON.stringify(pairs.second));
    }
    if (joinEl('joinIgnoreCase').checked) form.append('ignoreCase', 'true');
    return form;
}

async function joinPost(route, form) {
    const response = await fetch(withApiRoot(route), { method: 'POST', body: form });
    let data = null;
    try { data = await response.json(); } catch (error) { data = null; }
    if (!response.ok) {
        throw new Error((data && data.error) || `The server returned ${response.status}.`);
    }
    return data;
}

/** Rows of the joined table for the selected settings. */
function joinRowCount(check) {
    const keep = joinEl('joinKeep').value;
    const every = check.rows_multiply && joinEl('joinRepeated').value === 'all';
    return (every ? check.rows_if_all_repeats : check.rows_if_one_row_per_value)[keep];
}

function joinRenderCheck() {
    const box = joinEl('joinCheck');
    const check = joinLastCheck;
    const repeatedDiv = joinEl('joinRepeatedDiv');
    const apply = joinEl('joinApply');
    box.innerHTML = '';
    if (!check) {
        repeatedDiv.classList.add('hidden');
        apply.disabled = true;
        return;
    }
    repeatedDiv.classList.toggle('hidden', !check.rows_multiply);
    const ruleMissing = check.rows_multiply && !joinEl('joinRepeated').value;
    const number = (value) => Number(value).toLocaleString();
    const rows = [
        ['First file rows with a match', `${number(check.first_rows_matched)} of ${number(check.first_rows)}`],
        ['Second file rows with a match', `${number(check.second_rows - check.second_rows_unmatched - check.second_rows_blank)} of ${number(check.second_rows)}`],
        ['Columns added', number(check.added_columns.length)],
        ['Rows of the joined table', ruleMissing ? 'Select a rule for repeated values' : number(joinRowCount(check))],
    ];
    if (check.rows_multiply) rows.splice(2, 0, ['Values repeated in the second file', number(check.multiplying_values)]);
    const table = document.createElement('table');
    table.className = 'column-summary-table join-check-table';
    const body = document.createElement('tbody');
    rows.forEach(([label, value]) => {
        const tr = document.createElement('tr');
        const th = document.createElement('th');
        th.scope = 'row';
        th.textContent = label;
        const td = document.createElement('td');
        td.textContent = value;
        tr.appendChild(th);
        tr.appendChild(td);
        body.appendChild(tr);
    });
    table.appendChild(body);
    box.appendChild(table);
    // The first sentence repeats the second row of the table.
    const sentences = joinEl('joinKeep').value === 'matching' ? check.messages_matching : check.messages;
    const notes = (sentences || []).slice(1).filter((text) => String(text || '').trim());
    const renamed = Object.entries(check.renamed_columns || {});
    if (renamed.length) {
        const shown = renamed.slice(0, 5).map(([from, to]) => `${from} is added as ${to}`).join(', ');
        notes.push(`Column names in both files: ${shown}${renamed.length > 5 ? ', and more' : ''}.`);
    }
    if (notes.length) {
        const list = document.createElement('ul');
        list.className = 'join-notes';
        notes.forEach((text) => {
            const item = document.createElement('li');
            item.textContent = text;
            list.appendChild(item);
        });
        // The table has the counts. The sentences name example values and renamed columns, in a
        // region that is open only when no row matches.
        const details = document.createElement('details');
        details.className = 'app-details join-match-details';
        details.open = !check.first_rows_matched;
        const summary = document.createElement('summary');
        summary.textContent = 'Details of the match';
        details.appendChild(summary);
        details.appendChild(list);
        box.appendChild(details);
    }
    apply.disabled = !check.first_rows_matched || ruleMissing;
}

async function joinRunCheck() {
    joinShowError('');
    const file = joinFile();
    if (!file) return;
    const pairs = joinSelectedPairs();
    const settings = joinEl('joinSettings');
    const known = !settings.classList.contains('hidden');
    if (known && !pairs) {
        joinLastCheck = null;
        joinRenderCheck();
        return;
    }
    const request = ++joinRequest;
    try {
        const data = await joinPost('/join/check', joinFormData(known ? pairs : null));
        if (request !== joinRequest) return;
        if (!known) {
            joinColumns = { first: data.first_columns || [], second: data.second_columns || [] };
            joinEl('joinPairs').innerHTML = '';
            const suggested = data.suggested || [];
            joinPairRow(suggested[0] || '', suggested[1] || '');
            joinEl('joinRepeated').value = '';
            settings.classList.remove('hidden');
        }
        joinLastCheck = data.check || null;
        joinRenderCheck();
    } catch (error) {
        if (request !== joinRequest) return;
        joinLastCheck = null;
        joinRenderCheck();
        joinShowError(error.message || 'The check of the join failed.');
    }
}

function joinResetForm() {
    joinRequest += 1;
    joinLastCheck = null;
    const input = joinEl('joinFile');
    if (input) input.value = '';
    joinEl('joinSettings').classList.add('hidden');
    joinEl('joinPairs').innerHTML = '';
    joinEl('joinIgnoreCase').checked = false;
    joinEl('joinKeep').value = 'all';
    joinEl('joinRepeated').value = '';
    joinEl('joinCheck').innerHTML = '';
    joinShowError('');
}

async function joinApply() {
    const pairs = joinSelectedPairs();
    if (!joinFile() || !pairs) return;
    const apply = joinEl('joinApply');
    const form = joinFormData(pairs);
    form.append('keep', joinEl('joinKeep').value);
    form.append('repeated', joinEl('joinRepeated').value || 'stop');
    apply.disabled = true;
    joinShowError('');
    try {
        const data = await joinPost('/join/apply', form);
        uploadedJoinedFiles.push(data.second_filename || 'second file');
        joinResetForm();
        applyUploadedTable(data, uploadedFileName);
        if (data.past_values_removed && typeof resetPastValues === 'function') {
            // The join removed the past-value columns, so the page state of those columns ends.
            resetPastValues();
            const pastResult = document.getElementById('pastValuesResult');
            if (pastResult) pastResult.textContent = data.past_values_removed_note || '';
        }
        const done = joinEl('joinDone');
        // The notes on the cells of the second file follow the sentence of the join.
        done.textContent = [data.join_note || 'The files are joined.', ...(data.warnings || [])].join(' ');
        done.classList.remove('hidden');
        joinEl('advancedToolsDetails').open = true;
        keepFileMarks(data);
        joinShowDownload(data.table_file);
    } catch (error) {
        joinShowError(error.message || 'The join failed.');
        joinRenderCheck();
    }
}

/** The button that saves the joined table. No file name, no button. */
function joinShowDownload(fileName) {
    const box = joinEl('joinDownload');
    box.innerHTML = '';
    box.classList.toggle('hidden', !fileName);
    if (!fileName) return;
    const downloadName = `joined_table_${formatDateTimeForFilename()}.csv`;
    const link = document.createElement('a');
    link.href = `${withApiRoot('/download/' + fileName)}?download_name=${encodeURIComponent(downloadName)}${fileQuery(fileName)}`;
    link.addEventListener('click', (event) => {
        if (!downloadFile(fileName, downloadName)) event.preventDefault();
    });
    link.className = 'export-button';
    link.textContent = 'Joined Table CSV';
    box.appendChild(link);
}

function joinWire() {
    const input = joinEl('joinFile');
    if (!input) return;
    input.addEventListener('change', () => {
        joinRequest += 1;
        joinLastCheck = null;
        joinEl('joinSettings').classList.add('hidden');
        joinEl('joinCheck').innerHTML = '';
        joinShowError('');
        const file = joinFile();
        if (!file) return;
        if (!JOIN_ACCEPTED.some((ext) => file.name.toLowerCase().endsWith(ext))) {
            joinShowError('Accepted file types are .csv, .tsv, .txt, .xlsx, .xlsm, and .parquet.');
            return;
        }
        joinRunCheck();
    });
    joinEl('joinAddPair').addEventListener('click', () => {
        if (joinEl('joinPairs').children.length < JOIN_MAX_PAIRS) joinPairRow('', '');
    });
    joinEl('joinIgnoreCase').addEventListener('change', joinRunCheck);
    joinEl('joinKeep').addEventListener('change', joinRenderCheck);
    joinEl('joinRepeated').addEventListener('change', joinRenderCheck);
    joinEl('joinApply').addEventListener('click', joinApply);
    // A new upload starts with no join.
    document.addEventListener('digiterra:upload-complete', (event) => {
        if (event.detail && (event.detail.joined || event.detail.ok === false)) return;
        joinResetForm();
        const done = joinEl('joinDone');
        done.textContent = '';
        done.classList.add('hidden');
        joinShowDownload(null);
        const details = joinEl('joinDetails');
        if (details) details.open = false;
        joinEl('advancedToolsDetails').open = false;
    });
}

joinWire();


// === preprocess.js ===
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
            showError(stratErrorDiv, 'Stratifying by the target column leaks target information into the train/test split. Select a different column to stratify by.', false);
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
        return name ? `The training and test sets have about the same proportions of column ${name}.` : 'The split is stratified. Choose the column.';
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
        const seedText = seed && seed.value ? `Seed ${seed.value}.` : 'The run uses a random seed because none is set.';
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
        refusals.add(answer.error || 'DiGiTerra cannot check the selected columns for blanks, zeros, and text.');
        return null;
    }).catch(() => {
        refusals.add('DiGiTerra gives no answer. The selected columns are not checked for blanks, zeros, and text.');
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


// === modeling.js ===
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


// === model_card.js ===
// The Model Card in the desktop application, for the classic page and the guided page.
//
// In a browser the link opens a tab of its own. The desktop window gives such a link to the
// default browser, which has no session of the application, so the card was not found there.
// The desktop application shows the card in a dialog of its window.
(function () {
    'use strict';

    const CARD = /\/user-visualizations\/model_card\.html$/;
    let dialog = null;

    function part(tag, style, text) {
        const element = document.createElement(tag);
        element.style.cssText = style;
        if (text) element.textContent = text;
        return element;
    }

    function build() {
        dialog = part('dialog', 'width: min(960px, 94vw); height: 90vh; max-width: none; max-height: none; padding: 0; border: 1px solid #8a8a80; border-radius: 6px; background: #ffffff; overflow: hidden;');
        dialog.id = 'modelCardDialog';
        dialog.setAttribute('aria-label', 'Model card');
        const bar = part('div', 'display: flex; align-items: center; gap: 8px; height: 48px; box-sizing: border-box; padding: 8px 12px; border-bottom: 1px solid #cfcfc6;');
        const note = part('p', 'flex: 1; margin: 0; font-size: 0.9rem; color: #1c1c1a; overflow-wrap: anywhere;');
        note.setAttribute('role', 'status');
        const save = part('button', 'padding: 4px 12px;', 'Save');
        const close = part('button', 'padding: 4px 12px;', 'Close');
        save.type = close.type = 'button';
        const frame = part('iframe', 'display: block; width: 100%; height: calc(100% - 48px); border: 0;');
        frame.title = 'Model card';
        bar.append(note, save, close);
        dialog.append(bar, frame);
        document.body.appendChild(dialog);
        close.addEventListener('click', () => dialog.close());
        dialog.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });
        dialog.addEventListener('close', () => { frame.src = 'about:blank'; });
        save.addEventListener('click', async () => {
            note.textContent = '';
            const answer = await window.pywebview.api.save_file('model_card.html', 'model_card.html', { run: dialog.dataset.run })
                .catch(() => ({ message: 'DiGiTerra could not save the file. Select another folder and save again.' }));
            if (answer && answer.message) note.textContent = answer.message;
            else if (answer && answer.saved) note.textContent = `Saved ${answer.path || 'model_card.html'}`;
        });
        dialog.parts = { note, save, frame };
    }

    async function show(url) {
        if (!dialog) build();
        const { note, save, frame } = dialog.parts;
        dialog.dataset.run = url.searchParams.get('run') || '';
        note.textContent = '';
        save.disabled = true;
        if (!dialog.open) dialog.showModal();
        // The server refuses the card of a model that another tab replaced, and says so.
        const response = await fetch(url.href, { credentials: 'same-origin' }).catch(() => null);
        if (!response || !response.ok) {
            const body = response ? await response.json().catch(() => ({})) : {};
            note.textContent = body.error || 'DiGiTerra could not open the model card.';
            return;
        }
        frame.src = url.href;
        save.disabled = false;
    }

    document.addEventListener('click', (event) => {
        if (!window.pywebview || !window.pywebview.api || !event.target.closest) return;
        const link = event.target.closest('a[href]');
        if (!link) return;
        const url = new URL(link.href, window.location.origin);
        if (url.origin !== window.location.origin || !CARD.test(url.pathname)) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        show(url);
    }, true);
})();


// === cite.js ===
// The Cite dialog and the copy button of a citation, for the classic page and the guided page.
(function () {
    'use strict';

    const LABEL = 'Copy citation';

    function copied(button, ok) {
        if (!ok) {
            const text = button.parentElement.querySelector('.cite-text');
            if (text) window.getSelection().selectAllChildren(text);
        }
        button.textContent = ok ? 'Copied' : 'Citation selected: press Ctrl+C or Cmd+C';
        window.setTimeout(() => { button.textContent = LABEL; }, ok ? 2500 : 8000);
    }

    // For a page without the clipboard of the browser, such as a page served over http.
    function copyWithSelection(button) {
        const area = document.createElement('textarea');
        area.value = button.dataset.citation;
        area.setAttribute('readonly', '');
        area.style.cssText = 'position: fixed; opacity: 0;';
        // Inside the dialog, because the rest of the page takes no focus while the dialog is open.
        button.parentElement.appendChild(area);
        area.select();
        let ok = false;
        try { ok = document.execCommand('copy'); } catch (error) { ok = false; }
        area.remove();
        button.focus();
        copied(button, ok);
    }

    function copy(button) {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(button.dataset.citation)
                .then(() => copied(button, true), () => copyWithSelection(button));
            return;
        }
        copyWithSelection(button);
    }

    document.addEventListener('click', (event) => {
        if (!event.target.closest) return;
        const dialog = document.getElementById('citeDialog');
        const button = event.target.closest('.cite-copy');
        if (button) copy(button);
        else if (event.target.closest('#citeButton')) {
            dialog.showModal();
            dialog.querySelector('.cite-copy').focus();
        }
        else if (event.target.closest('.cite-close') || event.target === dialog) dialog.close();
    });
})();


// === keep_together.js ===
// Keeps a short parenthesis at the end of a label or a heading on one line, as in
// "Validation R² (mean of 5 folds)". The line can break before the parenthesis, not in it.
// A short heading of a table column, such as "Lowest fold", also stays on one line.
(function () {
    'use strict';

    const NAMES = 'label, th, dt, summary, legend, h2, h3, h4, h5, .narrative-label';
    const LONGEST = 32;
    const LONGEST_HEADING = 20;

    function kept(text) {
        const span = document.createElement('span');
        span.className = 'keep-together';
        span.textContent = text;
        return span;
    }

    function keep(text) {
        const element = text.parentElement;
        if (!element || !element.matches(NAMES)) return;
        const parts = text.data.match(/^([\s\S]*?)(\([^()]+\))([\s:*]*)$/);
        const words = parts ? parts[1] : text.data;
        const nodes = [];
        if (element.matches('th') && words.trim().includes(' ') && words.trim().length <= LONGEST_HEADING) {
            nodes.push(kept(words.trim()));
            if (parts) nodes.push(document.createTextNode(' '));
        } else if (parts && parts[2].length <= LONGEST) {
            nodes.push(document.createTextNode(words));
        }
        if (nodes.length === 0) return;
        if (parts) nodes.push(parts[2].length <= LONGEST ? kept(parts[2]) : document.createTextNode(parts[2]), document.createTextNode(parts[3]));
        text.replaceWith(...nodes);
    }

    function keepIn(root) {
        if (root.nodeType === Node.TEXT_NODE) { keep(root); return; }
        if (root.nodeType !== Node.ELEMENT_NODE) return;
        const found = [...root.querySelectorAll(NAMES)];
        if (root.matches(NAMES)) found.push(root);
        found.forEach((element) => [...element.childNodes]
            .filter((node) => node.nodeType === Node.TEXT_NODE && node.data.trim())
            .forEach(keep));
    }

    function start() {
        keepIn(document.body);
        new MutationObserver((changes) => changes.forEach((change) => change.addedNodes.forEach(keepIn)))
            .observe(document.body, { childList: true, subtree: true });
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();


// === show_when.js ===
// A setting that matters only for one choice is on the page only for that choice.
// data-show-when="splitMethod:time group" names the control, by id or by the name of its
// radio buttons, and the values with which the element is shown. A semicolon joins conditions
// that all have to be true.
(function () {
    'use strict';

    function valueOf(name) {
        const control = document.getElementById(name);
        if (control) return control.value;
        const chosen = document.querySelector(`input[name="${name}"]:checked`);
        return chosen ? chosen.value : '';
    }

    function sync() {
        document.querySelectorAll('[data-show-when]').forEach((element) => {
            const shown = element.dataset.showWhen.split(';').every((condition) => {
                const [name, values] = condition.split(':');
                return values.split(' ').includes(valueOf(name));
            });
            if (!shown) {
                // The browser refuses a form for a value that nobody can see, so a value it refuses goes back to the default.
                element.querySelectorAll('input').forEach((input) => {
                    if (!input.checkValidity()) input.value = input.defaultValue;
                });
            }
            element.classList.toggle('hidden', !shown);
        });
    }

    function start() {
        sync();
        ['change', 'click', 'reset'].forEach((kind) => document.addEventListener(kind, () => window.setTimeout(sync, 0)));
    }
    window.syncShownSettings = sync;
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();


// === narrative.js ===
/**
 * The application as a narrative: one rail down the left carrying navigation, the
 * loaded data and the choices for the run, with the views to its right.
 *
 * The rail is a sibling of the views, built once on DOMContentLoaded, so it is
 * there from a cold load rather than appearing after an upload. Its navigation is
 * the old top tab bar: the same button nodes are moved into it, so every id, every
 * listener and setActiveTab's NodeList keep working. Entries after Upload are
 * disabled until a file is loaded, and say why in their title.
 *
 * The five-step strip is not navigation. It stays inside the Modeling view and
 * reports where a run has got to.
 *
 * The rail reuses existing navigation and control nodes. The mode sections keep
 * their markup, element ids, and listeners, and nodes are moved rather than
 * rebuilt, so code that reads a control by id is not affected. The chosen model is read
 * from the model <select> elements rather than from a second list, so it cannot
 * drift from the registry. Depends on core.js.
 */

/* eslint-disable no-unused-vars */

// The five steps of a run, in order. Step labels match the page navigation.
const RUN_STEPS = [
    { key: 'upload', label: 'Data' },
    { key: 'preprocess', label: 'Preprocessing' },
    { key: 'setup', label: 'Model setup' },
    { key: 'run', label: 'Run' },
    { key: 'results', label: 'Results' },
];

// The views the rail navigates, in the order a run visits them. These are the
// buttons the header used to carry; the nodes are moved, not recreated, so the
// data-tab values and the handlers core.js bound to them are untouched.
const RAIL_VIEWS = ['upload', 'processing', 'model-preprocessing', 'modeling', 'historic'];

// Everything after Upload needs a file. The reason is what the entry says when a
// person hovers a disabled one, so the rail explains itself rather than going dead.
const RAIL_NEEDS_DATA = 'Upload a file first.';

// The model select of each mode, by task. switchModelingMode shows one mode at a
// time; the choices list reads whichever select belongs to the visible mode.
const MODEL_SELECTS = {
    simple: { regression: 'simpleNModels', classification: 'simpleClassModels', cluster: 'simpleClModels' },
    advanced: { regression: 'advancedNModels', classification: 'advancedClassModels', cluster: 'advancedClModels' },
    automl: { regression: 'automlNModels', classification: 'automlClassModels', cluster: 'automlClModels' },
};

function narrativeCurrentMode() {
    for (const mode of ['automl', 'simple', 'advanced']) {
        const radio = document.getElementById(mode + 'Mode');
        if (radio && radio.checked) return mode;
    }
    return 'simple';
}

/** The visible model select for the current mode, whatever the task type. */
/** The task the run is for, from the choice the app recorded. */
function narrativeTaskKey() {
    const el = document.getElementById('outputType1');
    const value = el && el.value ? el.value : '';
    if (value === 'Classifier') return 'classification';
    if (value === 'Cluster') return 'cluster';
    if (value === 'Numeric') return 'regression';
    return '';
}

/**
 * The model select the choices list reads.
 *
 * The task is read from outputType1. Visibility does not reliably identify the
 * task, because the visible select depends on the page that is open.
 */
function narrativeActiveSelect() {
    const byTask = MODEL_SELECTS[narrativeCurrentMode()] || {};
    const task = narrativeTaskKey();
    if (task && byTask[task]) {
        const el = document.getElementById(byTask[task]);
        if (el) return el;
    }
    // No task chosen yet. The regression select is the empty state the rail shows.
    for (const id of Object.values(byTask)) {
        const el = document.getElementById(id);
        if (el && el.offsetParent !== null) return el;
    }
    for (const id of Object.values(byTask)) {
        const el = document.getElementById(id);
        if (el) return el;
    }
    return null;
}

/** Two initials for the tile of an app, as KBase draws them. */
function narrativeInitials(label) {
    const words = String(label).replace(/[()]/g, '').split(/[\s_-]+/).filter(Boolean);
    if (!words.length) return '??';
    if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
    return (words[0][0] + words[1][0]).toUpperCase();
}

/** Whether the app has a loaded file, by the same test the views use. */
function narrativeHasData() {
    try {
        if (typeof checkHasDataForExploration === 'function') return Boolean(checkHasDataForExploration());
    } catch (err) {
        console.error('Data check failed:', err);
    }
    return Boolean(typeof uploadedFileName === 'string' && uploadedFileName);
}

/** Whether a task type has been chosen, which is what gives the model line a value. */
function narrativeTaskChosen() {
    const el = document.getElementById('outputType1');
    return Boolean(el && el.value);
}

/**
 * Put the page into a rail and a view column, once, on load.
 *
 * main's children are moved into the view column rather than re-created, so the
 * views keep their ids and their listeners. The rail becomes their sibling, which
 * is what lets it exist before any of them has anything in it.
 */
function narrativeBuildShell() {
    const main = document.getElementById('main-content');
    if (!main || document.getElementById('narrativePage')) return false;

    const page = document.createElement('div');
    page.id = 'narrativePage';
    page.className = 'narrative-page is-single';

    const rail = document.createElement('aside');
    rail.id = 'narrativeRail';
    rail.className = 'narrative-rail';
    rail.setAttribute('aria-label', 'Navigation and data');
    rail.innerHTML = `
        <nav class="narrative-nav" id="narrativeNav" aria-label="Main navigation"></nav>
        <section class="rail-results hidden" id="railResults">
            <button type="button" class="export-button" id="railResultsButton">Download Latest Results (.zip)</button>
            <p>Includes the most recent settings and results, not everything explored.</p>
        </section>
        <section class="narrative-panel" id="narrativeDataPanel">
            <h2 class="narrative-rail-title">Selections</h2>
            <div class="narrative-panel-head">
                <h3>Data</h3>
                <span class="narrative-count" id="narrativeDataCount">0</span>
            </div>
            <div class="narrative-panel-body" id="narrativeDataBody">
                <p class="narrative-empty">No data loaded.</p>
            </div>
        </section>
        <div class="narrative-rail-foot">
            <button type="button" class="rail-foot-button" id="railRestartButton">Restart</button>
            <a class="rail-foot-button" id="railReportBug" href="${BUG_REPORT_URL}" target="_blank" rel="noopener">Report a bug</a>
        </div>
    `;
    rail.querySelector('#railRestartButton').addEventListener('click', () => {
        if (typeof openResetPopup === 'function') openResetPopup();
    });
    prefillBugReport(rail.querySelector('#railReportBug'));
    rail.querySelector('#railResultsButton').addEventListener('click', downloadResultsSoFar);

    const views = document.createElement('div');
    views.id = 'narrativeViews';
    views.className = 'narrative-views';
    while (main.firstChild) views.appendChild(main.firstChild);

    // Shown by CSS only when the window is narrower than the layout was designed for.
    const note = document.createElement('div');
    note.id = 'narrowWindowNote';
    note.className = 'narrow-window-note';
    note.setAttribute('role', 'note');
    note.innerHTML = `
        <p>DiGiTerra is laid out for windows at least 900 pixels wide. At this width the page list moves to the top and some tables and plots are cramped. A wider window or a lower browser zoom restores the side rail.</p>
        <button type="button" class="narrow-window-close" aria-label="Hide this note">Hide</button>
    `;
    try {
        if (window.sessionStorage.getItem('digiterra-narrow-note') === 'hidden') note.hidden = true;
    } catch (e) { /* storage blocked */ }
    note.querySelector('button').addEventListener('click', () => {
        note.hidden = true;
        try { window.sessionStorage.setItem('digiterra-narrow-note', 'hidden'); } catch (e) { /* storage blocked */ }
    });
    views.insertBefore(note, views.firstChild);

    page.appendChild(rail);
    page.appendChild(views);
    main.appendChild(page);
    return true;
}

/** The zip with the report and the files of every step. The link names the run of the page,
    so the server refuses the zip after another tab trained a model. `results=1` says that the
    page shows the results of the run, and the zip then has them also after another tab has
    opened a new file. */
function downloadResultsSoFar() {
    const run = runsOfPage.results || runsOfPage.model;
    const link = document.createElement('a');
    link.href = withApiRoot('/download/results.zip') + (run ? `?run=${encodeURIComponent(run)}` : '')
        + (runsOfPage.results ? '&results=1' : '');
    link.hidden = true;
    document.body.appendChild(link);
    link.click();
    link.remove();
}

/**
 * Move the tab bar into the rail and retire the bar itself.
 *
 * The buttons are moved, not rebuilt: core.js captured them in a NodeList at load
 * and bound a click handler to each, and setActiveTab still writes to those same
 * nodes. Documentation goes last, in its own group.
 */
/* Report a bug opens the repository's bug form with the version and system
   filled in. Nothing from the uploaded data goes into the link. */
const BUG_REPORT_URL = 'https://github.com/rowanterra/DiGiTerra/issues/new?template=bug_report.yml';
function prefillBugReport(link) {
    if (!link || typeof fetch !== 'function') return;
    fetch(withApiRoot('/system-check'))
        .then((r) => (r.ok ? r.json() : null))
        .then((info) => {
            if (!info) return;
            const params = new URLSearchParams();
            if (info.version) params.set('version', info.version);
            const platform = [info.system, info.machine, info.python ? `Python ${info.python}` : '']
                .filter(Boolean).join(', ');
            if (platform) params.set('platform', platform);
            const extra = params.toString();
            if (extra) link.href = `${BUG_REPORT_URL}&${extra}`;
        })
        .catch(() => {});
}

function narrativeMoveNav() {
    const nav = document.getElementById('narrativeNav');
    if (!nav || nav.childElementCount) return;
    const bar = document.getElementById('appTabs');
    if (!bar) return;

    RAIL_VIEWS.forEach((tab) => {
        const btn = bar.querySelector(`.tab-button[data-tab="${tab}"]`);
        if (btn) nav.appendChild(btn);
    });
    const rest = Array.from(bar.querySelectorAll('.tab-button[data-tab]')).filter(
        (b) => b.dataset.tab !== 'documentation'
    );
    rest.forEach((b) => nav.appendChild(b));

    // Documentation sits in the header's right-hand group rather than in the bar,
    // so it is found on the page rather than inside it.
    // Documentation and Tutorial stay in the banner. They have to work with no data
    // loaded, and with no data there is no rail to put them in.
    // The bar keeps its node so core.js can still address it; empty, it draws nothing.
    bar.classList.add('is-retired');

    // The forward step lives at the foot of the rail, under the entry it leaves.
    const next = document.createElement('button');
    next.type = 'button';
    next.id = 'narrativeNext';
    next.className = 'success-button narrative-next hidden';
    next.addEventListener('click', () => {
        const source = narrativeNextSource();
        if (source && !source.disabled) source.click();
    });
    nav.appendChild(next);

    // The reason for a refused step goes under the button that was clicked. The settings
    // panel that had this message is closed when the page opens.
    const refusal = document.getElementById('stratErrorDiv');
    if (refusal) nav.appendChild(refusal);
}

// The in-page button that carries each view forward. The rail's forward button is
// a proxy for it: same label, same enabled state, same click. The page keeps its
// own button as the thing that holds the behaviour; the rail only repeats it.
const NEXT_SOURCE = {
    upload: 'continueToExplorationButton',
    processing: 'continueToPreprocessButton',
    'model-preprocessing': 'continueToModelingButton',
    modeling: 'continueToInferenceButton',
};

// The type shown on the file tile: the extension of the uploaded file, in capitals.
function narrativeFileType(name) {
    const match = /\.([A-Za-z0-9]{2,7})\s*(\.\.\.)?$/.exec(String(name || ''));
    return match ? match[1].toUpperCase() : 'FILE';
}

function narrativeNextSource() {
    const active = document.querySelector('#narrativeNav .tab-button.active');
    const id = active ? NEXT_SOURCE[active.dataset.tab] : null;
    const source = id ? document.getElementById(id) : null;
    // A source inside a hidden panel is not on offer, so neither is the proxy.
    return source && !source.closest('.hidden') ? source : null;
}

/** Repeat the current view's forward button in the rail, or hide the proxy. */
function narrativeRefreshNext() {
    const next = document.getElementById('narrativeNext');
    if (!next) return;
    const source = narrativeNextSource();
    const refusal = document.getElementById('stratErrorDiv');
    if (refusal && refusal.firstChild && (!source || source.id !== NEXT_SOURCE['model-preprocessing'])) {
        refusal.innerHTML = '';
    }
    const show = Boolean(source);
    if (next.classList.contains('hidden') === show) next.classList.toggle('hidden', !show);
    if (!source) return;
    const label = source.textContent.trim();
    if (next.textContent !== label) next.textContent = label;
    if (next.disabled !== source.disabled) next.disabled = source.disabled;
    const title = source.getAttribute('title') || '';
    if ((next.getAttribute('title') || '') !== title) {
        if (title) next.setAttribute('title', title);
        else next.removeAttribute('title');
    }
}

/**
 * Disable what the app would refuse.
 *
 * Everything past Upload needs a file. A disabled button does not fire its click,
 * so the rail cannot reach a view the app would turn away, and the title says why.
 */
function narrativeGateNav() {
    const nav = document.getElementById('narrativeNav');
    if (!nav) return;
    const ready = narrativeHasData();
    document.getElementById('railResults')?.classList.toggle('hidden', !ready && !narrativeLoadedModel());
    nav.querySelectorAll('.tab-button[data-tab]').forEach((btn) => {
        const tab = btn.dataset.tab;
        // A model opened from a file needs no table, so Inference stays open for it.
        const gated = tab !== 'upload' && tab !== 'documentation' && !ready
            && !(tab === 'historic' && narrativeLoadedModel());
        btn.disabled = gated;
        btn.classList.toggle('is-gated', gated);
        if (gated) {
            btn.setAttribute('title', RAIL_NEEDS_DATA);
            btn.setAttribute('aria-disabled', 'true');
        } else {
            btn.removeAttribute('title');
            btn.removeAttribute('aria-disabled');
        }
    });
}

/**
 * The run strip, inside the Modeling view.
 *
 * This is progress, not navigation: it says where a run has got to. It also takes
 * the page header, so Modeling carries one band rather than three.
 */
function narrativeBuildFlow() {
    const host = document.getElementById('columnSelection');
    if (!host || document.getElementById('narrativeFlow')) return false;

    const flow = document.createElement('nav');
    flow.id = 'narrativeFlow';
    flow.className = 'narrative-flow';
    flow.setAttribute('aria-label', 'Modeling and run progress');
    flow.innerHTML = `<ol>${RUN_STEPS.map(
        (s, i) =>
            `<li class="narrative-step" data-step="${s.key}"><span class="narrative-step-num">${i + 1}</span><span class="narrative-step-label">${s.label}</span></li>`
    ).join('')}</ol>`;

    host.insertBefore(flow, host.firstChild);
    // The page header is gone: the rail is the navigation and its active entry is the
    // title. The strip stays as one slim line of run progress at the top of the view.
    return true;
}

/** Mark the step the run has reached. Steps before it read as done. */
function narrativeSetStep(key) {
    const flow = document.getElementById('narrativeFlow');
    if (!flow) return;
    const order = RUN_STEPS.map((s) => s.key);
    const at = order.indexOf(key);
    flow.querySelectorAll('.narrative-step').forEach((li) => {
        const i = order.indexOf(li.dataset.step);
        li.classList.toggle('is-done', at > -1 && i < at);
        li.classList.toggle('is-current', i === at);
    });
    // Before a run the strip repeats the rail, so it is drawn only from the moment
    // a run starts: then it is progress the rail does not show.
    if (key === 'run' || key === 'results') flow.classList.add('is-live');
    if (key === 'upload' || key === 'preprocess' || key === 'setup') flow.classList.remove('is-live');
}

/** Draw the stages the server reports underneath the run strip.
 *
 * The five steps say where the run is; these say what it is doing inside the Run
 * step. The stage names and their state come from the same progress message the
 * loading area reads, so the two cannot disagree.
 */
function narrativeSetStages(progress) {
    const flow = document.getElementById('narrativeFlow');
    if (!flow) return;
    let host = document.getElementById('narrativeStages');
    if (!host) {
        host = document.createElement('div');
        host.id = 'narrativeStages';
        host.className = 'narrative-stages';
        flow.appendChild(host);
    }
    const stages = (progress && progress.stages) || {};
    const chips = Object.entries(stages)
        .filter(([, stage]) => stage.status !== 'skipped')
        .map(([name, stage]) => {
            const state = stage.status === 'running' ? 'running' : stage.status === 'completed' ? 'done' : 'waiting';
            const label = name.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
            const pct = state === 'running' ? ` ${Math.round(stage.progress || 0)}%` : '';
            return `<span class="narrative-stage is-${state}">${escapeHtml(label)}${pct}</span>`;
        });
    // The chips report a run in progress. Once every stage is done the strip's
    // Results step says the same thing, so the row goes away.
    const allDone = chips.length > 0 && Object.values(stages)
        .filter((stage) => stage.status !== 'skipped')
        .every((stage) => stage.status === 'completed');
    host.innerHTML = chips.length && !allDone ? chips.join('') : '';
    host.hidden = !chips.length || allDone;
}

/** Fill the data panel from what the page already knows about the upload. */
/** The letters a person typed, as a column range, and the name behind the first. */
function narrativeColumnLine() {
    const target = (document.getElementById('predictors') || {}).value || '';
    const indicators = (document.getElementById('indicators') || {}).value || '';
    if (!target && !indicators) return '';
    const named = (letters) => {
        const first = String(letters).trim().toUpperCase().match(/^[A-Z]+/);
        if (!first || typeof columnToIndex !== 'function') return '';
        const list = window.uploadedColumnNames;
        if (!Array.isArray(list)) return '';
        const name = list[columnToIndex(first[0])];
        return name ? ` (${name})` : '';
    };
    const parts = [];
    if (target) parts.push(`Target ${target.trim().toUpperCase()}${named(target)}`);
    if (indicators) parts.push(`features ${columnLettersFromIndices(featureIndices(indicators)) || 'none'}`);
    // A short part such as "features A-J" stays on one line.
    return parts.map((part) => (part.length <= 24 ? `<span class="keep-together">${escapeHtml(part)}</span>` : escapeHtml(part))).join(', ');
}

/** The record of a model opened from a file, or null. inference.js sets it. */
function narrativeLoadedModel() {
    const summary = window.loadedSharedModel;
    return summary && typeof summary === 'object' ? summary : null;
}

/** The rail entry of a model opened from a file. Every value from the file is escaped. */
function narrativeModelItemHtml(summary, withTable) {
    const name = String(summary.estimator || summary.name || 'Model');
    const targets = (summary.targets || []).join(', ');
    const predicts = summary.problem_type === 'cluster' ? 'Assigns a cluster number' : `Predicts ${targets || 'the target'}`;
    const count = (summary.inputs || []).length;
    return `
        <div class="narrative-item narrative-item-data narrative-item-model">
            <span class="narrative-tile">ZIP</span>
            <div>
                <strong>${escapeHtml(name)}</strong>
                <p>Model from a file. ${escapeHtml(predicts)}${count ? ` from ${count} feature columns` : ''}.</p>
                ${withTable ? '<p class="narrative-selection">Inference on New Data uses this model until a new run ends.</p>' : ''}
            </div>
        </div>`;
}

function narrativeRefreshData() {
    const body = document.getElementById('narrativeDataBody');
    const count = document.getElementById('narrativeDataCount');
    if (!body) return;
    const name = typeof uploadedFileName === 'string' && uploadedFileName ? uploadedFileName : '';
    const model = narrativeLoadedModel();
    if (!name) {
        body.innerHTML = model ? narrativeModelItemHtml(model, false) : '<p class="narrative-empty">No data loaded.</p>';
        if (count) count.textContent = model ? '1' : '0';
        return;
    }
    let shape = '';
    if (typeof uploadedShape === 'object' && uploadedShape && uploadedShape.rows) {
        shape = `${Number(uploadedShape.rows).toLocaleString()} \u00d7 ${uploadedShape.columns}`;
    }
    // The sentence the modeling page writes says the same thing at length. The panel
    // states the file, its shape, and which columns the run uses, once they are set.
    const columns = narrativeColumnLine();
    const joined = typeof uploadedJoinedFiles === 'object' && uploadedJoinedFiles.length
        ? `Joined with ${uploadedJoinedFiles.join(', ')}` : '';
    body.innerHTML = `
        <div class="narrative-item narrative-item-data">
            <span class="narrative-tile">${escapeHtml(narrativeFileType(name))}</span>
            <div>
                <strong class="narrative-file-name" title="${escapeHtml(name)}">${escapeHtml(name)}</strong>
                <button type="button" class="narrative-replace" id="narrativeReplaceFile">Replace</button>
                ${shape ? `<p>${escapeHtml(shape)}</p>` : ''}
                ${joined ? `<p class="narrative-selection narrative-file-name" title="${escapeHtml(joined)}">${escapeHtml(joined)}</p>` : ''}
                ${columns ? `<p class="narrative-selection">${columns}</p>` : ''}
            </div>
        </div>
        ${narrativeChoicesHtml()}
        ${model ? narrativeModelItemHtml(model, true) : ''}
    `;
    if (count) count.textContent = model ? '2' : '1';
}

/** The scaler name for the rail, with the target transform of a regression. */
function readScalerSetting() {
    const scaler = document.getElementById('scaler');
    if (!scaler) return '';
    const name = (scaler.options[scaler.selectedIndex] || {}).text || scaler.value;
    const transform = document.getElementById('targetTransform');
    const task = (document.getElementById('outputType1') || {}).value;
    return transform && transform.value === 'log' && task === 'Numeric' ? `${name}, log target` : name;
}

/** The train and test percentages for the rail, with the group column when one is set. */
function readSplitSetting() {
    const train = document.getElementById('trainSize');
    if (!train || !train.value) return '';
    const share = `${Math.round(Number(train.value) * 100)} / ${Math.round((1 - Number(train.value)) * 100)}`;
    const group = ((document.getElementById('groupSplitColumn') || {}).value || '').trim().toUpperCase();
    return group ? `${share}, groups in ${group}` : share;
}

/* The choices the run will use, read from the controls on each page and listed
   under the file. The list is the same whichever page is open, so a person can
   see what Preprocessing decided while on Modeling. "change" opens the page and
   the setting. */
const CHOICE_PAGES = [
    { tab: 'model-preprocessing', label: 'Preprocessing', items: [
        { name: 'Blanks', read: () => {
            const drop = document.getElementById('dropMissing');
            const impute = document.getElementById('imputeStrategy');
            if (!drop) return '';
            const scope = { indicatorAndTarget: 'features and target', indicator: 'features', target: 'target', all: 'all columns' }[drop.value];
            if (!scope) return 'kept';
            const fill = impute && impute.value && impute.value !== 'none' ? (/^[0-9.]+$/.test(impute.value) ? `filled with ${impute.value}` : `filled with the ${impute.value}`) : 'rows removed';
            return `${fill} (${scope})`;
        }, ids: ['dataCleaningMissingWrapper', 'imputeDiv'] },
        { name: 'Category columns', read: () => {
            const use = document.getElementById('useTransformer');
            const cols = document.getElementById('transformerColumn');
            if (!use) return '';
            if (use.value !== 'Yes' && use.value !== 'yes') return 'none';
            return cols && cols.value ? `one-hot: ${cols.value}` : 'one-hot encoded';
        }, ids: ['transformerOptionWrapper', 'transformerYes'] },
        { name: 'Stratify', read: () => {
            const yn = document.getElementById('scalingYesNo');
            const col = document.getElementById('specificVariableSelect');
            if (!yn) return '';
            return (yn.value === 'Yes' || yn.value === 'yes') ? (col && col.value ? `by ${(col.options && col.options[col.selectedIndex]) ? col.options[col.selectedIndex].text : col.value}` : 'yes') : 'no';
        }, ids: ['scalingQuestion', 'scalingYes'] },
        { name: 'Scaler', read: readScalerSetting, ids: ['preprocessScaler'] },
        { name: 'Split', read: readSplitSetting, ids: ['preprocessSplit'] },
        { name: 'Seed', read: () => { const e = document.getElementById('seedValue'); return e && e.value ? String(e.value) : ''; }, ids: ['preprocessSeed'] },
    ] },
    // The model is chosen on Modeling, so its lines appear from Modeling onward.
    { tab: 'modeling', label: 'Modeling', views: ['modeling', 'historic'], items: [
        { name: 'Mode', read: () => ({ automl: 'AutoML', simple: 'Simple', advanced: 'Advanced' }[narrativeCurrentMode()] || ''), ids: ['modelingModeCard'] },
        { name: 'Model', read: () => {
            if (!narrativeTaskChosen()) return '';
            const sel = narrativeActiveSelect();
            if (!sel) return '';
            const opt = sel.value ? sel.options[sel.selectedIndex] : null;
            if (opt) return opt.textContent.trim();
            return narrativeCurrentMode() === 'automl' ? 'best of the compared candidates' : 'not chosen';
        }, ids: () => { const sel = narrativeActiveSelect(); return sel ? [sel.id] : []; } },
        { name: 'Search', read: () => {
            if (narrativeCurrentMode() !== 'advanced') return '';
            const e = document.getElementById('hyperparameterSearch');
            return e && e.value && e.value !== 'none' ? (e.options[e.selectedIndex] || {}).text || e.value : '';
        }, ids: ['hyperparameterSearch'] },
    ] },
];

const CHOICE_VIEWS = new Set(['model-preprocessing', 'modeling', 'historic']);

function narrativeChoicesHtml() {
    if (typeof preprocessColumnsChosen === 'function' && !preprocessColumnsChosen()) return '';
    // Upload and Data Exploration come before the choices are made; listing
    // them there confuses a first run, so the list starts at Model Preprocessing.
    const active = document.querySelector('#narrativeNav .tab-button.active');
    if (!active || !CHOICE_VIEWS.has(active.dataset.tab)) return '';
    let html = '';
    CHOICE_PAGES.forEach((page) => {
        if (page.views && !page.views.includes(active.dataset.tab)) return;
        const rows = page.items.map((it) => ({ it, value: it.read() })).filter((r) => r.value);
        if (!rows.length) return;
        html += `<li class="narrative-choice-page">${escapeHtml(page.label)}</li>`;
        rows.forEach(({ it, value }) => {
            html += `<li><strong>${escapeHtml(it.name)}</strong> ${escapeHtml(value)}<button type="button" class="narrative-choice-change" aria-label="edit ${escapeHtml(it.name)}" data-tab="${page.tab}" data-ids="${(typeof it.ids === 'function' ? it.ids() : it.ids).join(',')}">edit</button></li>`;
        });
    });
    return html ? `<ul class="narrative-choices" aria-label="Choices for this run">${html}</ul>` : '';
}

document.addEventListener('click', (e) => {
    const btn = e.target.closest('.narrative-choice-change');
    if (!btn) return;
    const entry = document.querySelector(`#narrativeNav .tab-button[data-tab="${btn.dataset.tab}"]`);
    if (entry && !entry.disabled) entry.click();
    const ids = (btn.dataset.ids || '').split(',').filter(Boolean);
    if (typeof revealPreprocessBlocks === 'function') revealPreprocessBlocks(ids);
    const first = ids.map((id) => document.getElementById(id)).find((el) => el);
    if (first) {
        first.scrollIntoView({ block: 'center', behavior: 'smooth' });
        const fields = first.matches('select, input, textarea') ? [first] : [...first.querySelectorAll('select, input:not([type=hidden]), textarea')];
        // Some lists of columns keep a hidden select beside the picker, which takes no focus.
        const ctl = fields.find((el) => !el.disabled && el.tabIndex >= 0 && !el.closest('[aria-hidden="true"]') && el.getClientRects().length);
        if (ctl) ctl.focus({ preventScroll: true });
    }
});

// The list follows the controls: any change on the preprocessing form redraws it.
document.addEventListener('change', (e) => {
    if (e.target.closest && e.target.closest('#preprocessform')) narrativeRefreshData();
});
document.addEventListener('input', (e) => {
    if (e.target.closest && e.target.closest('#preprocessform') && (e.target.id === 'trainSize' || e.target.id === 'seedValue')) narrativeRefreshData();
});
document.addEventListener('click', (e) => {
    if (e.target.closest && e.target.closest('#narrativeNav .tab-button, .narrative-next, #continueToPreprocessButton, #continueToModelingButton, #continueToInferenceButton')) {
        window.setTimeout(narrativeRefreshData, 80);
    }
});

/**
 * Show the rail once a file is loaded, and keep it from then on.
 *
 * With no data the rail would carry an empty data panel and five
 * entries that all refuse, so the welcome and upload screens take the whole page
 * instead. The shell is the same one either way: a class collapses the grid to one
 * column rather than a second layout being built.
 */
function narrativeApplyLayout() {
    const page = document.getElementById('narrativePage');
    if (!page) return;
    // narrativeGateNav reads the same answer, so the rail appears exactly when its
    // entries stop refusing.
    const shown = narrativeHasData() || Boolean(narrativeLoadedModel());
    if (shown) page.classList.remove('is-single');
    else if (!page.dataset.railShown) page.classList.add('is-single');
    if (shown) page.dataset.railShown = 'true';
}

/** Bring the rail's parts up to date with whatever the app now knows. */
function narrativeSync() {
    narrativeApplyLayout();
    narrativeGateNav();
    narrativeRefreshNext();
    narrativeRefreshData();
}

function narrativeWire() {
    // The Data panel is redrawn, so the click is caught on the panel rather than
    // bound to a button that will not be the same node next time.
    const dataBody = document.getElementById('narrativeDataBody');
    if (dataBody) {
        dataBody.addEventListener('click', (e) => {
            if (!e.target.closest('#narrativeReplaceFile')) return;
            if (typeof openResetPopup === 'function') openResetPopup(true);
        });
    }

    ['indicators', 'predictors'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', narrativeRefreshData);
    });

    ['automlMode', 'simpleMode', 'advancedMode'].forEach((id) => {
        const radio = document.getElementById(id);
        if (radio) {
            radio.addEventListener('change', () => {
                narrativeRefreshData();
            });
        }
    });
    Object.values(MODEL_SELECTS).forEach((byTask) => {
        Object.values(byTask).forEach((id) => {
            const el = document.getElementById(id);
            if (el) el.addEventListener('change', narrativeRefreshData);
        });
    });
}

/** Build the shell once, then keep it in step with the app. */
function narrativeInit() {
    try {
        if (!narrativeBuildShell()) return;
        narrativeMoveNav();
        narrativeWire();
        narrativeSync();
    } catch (err) {
        // A rail that fails to build must not take the application with it.
        console.error('Narrative shell not built:', err);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    narrativeInit();

    // setActiveTab writes the active class on these same nodes, on every
    // navigation and once when an upload succeeds, so watching them is how the
    // rail learns that a file has arrived without anything having to call it.
    const nav = document.getElementById('narrativeNav');
    if (nav) {
        const watch = new MutationObserver(narrativeSync);
        nav.querySelectorAll('.tab-button[data-tab]').forEach((btn) =>
            watch.observe(btn, { attributes: true, attributeFilter: ['class'] })
        );
    }

    // The forward buttons change without navigation: Continue to Modeling is
    // enabled once a task type is chosen, and Continue to Inference is created when
    // a run finishes. Watching the views for those changes keeps the proxy honest.
    const views = document.getElementById('narrativeViews');
    if (views) {
        new MutationObserver(narrativeRefreshNext).observe(views, {
            subtree: true,
            childList: true,
            attributes: true,
            attributeFilter: ['disabled', 'class'],
        });
    }

    // The Modeling view is revealed by a class change rather than by navigation.
    // The run strip is built the first time it is shown and stays with it.
    const host = document.getElementById('columnSelection');
    if (!host) return;
    const build = () => {
        if (host.classList.contains('hidden')) return;
        narrativeBuildFlow();
        narrativeSetStep('setup');
        narrativeSync();
    };
    build();
    new MutationObserver(build).observe(host, { attributes: true, attributeFilter: ['class'] });
});


/* Documentation is reading, not the run, so it takes the whole page whether or
   not data is loaded. The section's own hidden class is the signal: the layout
   follows it, so every route into the documentation behaves the same. */
(function narrativeDocumentationLayout() {
    const start = () => {
        const doc = document.getElementById('documentation');
        const page = document.getElementById('narrativePage');
        if (!doc || !page) return false;
        const apply = () => page.classList.toggle('is-doc', !doc.classList.contains('hidden'));
        new MutationObserver(apply).observe(doc, { attributes: true, attributeFilter: ['class'] });
        apply();
        return true;
    };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => { if (!start()) setTimeout(start, 0); });
    else if (!start()) setTimeout(start, 0);
})();


// === inference.js ===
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


// === run_code.js ===
// --- Code of the run ---------------------------------------------------------
// A region at the end of the results that the user opens to read the Python code
// of the run. The server writes the code from the settings of the run (/run-code).
// When a setting of the run has no code, the region lists the setting instead.

const RUN_CODE_FILE = 'run_code.py';
const COPY_CODE_LABEL = 'Copy All Code';

function runCodeCopy(text, button) {
    const done = (ok) => {
        button.focus();
        button.textContent = ok ? 'Copied' : 'Code selected: press Ctrl+C or Cmd+C';
        announceToScreenReader(ok ? 'The code is copied.' : 'The code is selected. Press Control C or Command C.');
        // The page could not write to the clipboard, so the code is selected for the copy keys.
        if (!ok) runCodeSelect(button);
        window.setTimeout(() => { button.textContent = COPY_CODE_LABEL; }, ok ? 2500 : 8000);
    };
    const fallback = () => {
        const area = document.createElement('textarea');
        area.value = text;
        area.setAttribute('readonly', '');
        area.style.position = 'fixed';
        area.style.opacity = '0';
        document.body.appendChild(area);
        area.select();
        let ok = false;
        try { ok = document.execCommand('copy'); } catch (error) { ok = false; }
        area.remove();
        done(ok);
    };
    try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(text).then(() => done(true), fallback);
            return;
        }
    } catch (error) { /* the fallback below copies the text */ }
    fallback();
}

function runCodeSelect(button) {
    const holder = button.closest('.run-code-holder');
    const code = holder && holder.querySelector('.run-code-text');
    if (!code) return;
    holder.querySelector('.run-code-region').open = true;
    window.getSelection().selectAllChildren(code);
}

function runCodeRegion(data) {
    const region = document.createElement('details');
    region.className = 'run-code-region';
    const summary = document.createElement('summary');
    summary.textContent = 'Code for this run';
    region.appendChild(summary);
    const body = document.createElement('div');
    body.className = 'run-code-body';
    region.appendChild(body);

    const source = document.createElement('a');
    source.href = data.source_url;
    source.target = '_blank';
    source.rel = 'noopener';
    source.className = 'run-code-source';
    source.textContent = 'DiGiTerra source for these steps on GitHub';

    if (!data.available) {
        const note = document.createElement('div');
        note.className = 'run-code-none';
        const lead = document.createElement('strong');
        lead.textContent = 'No code is shown for this run.';
        note.appendChild(lead);
        note.appendChild(document.createTextNode((data.reasons || []).length > 1 ? ' Reasons:' : ' Reason:'));
        const list = document.createElement('ul');
        (data.reasons || []).forEach((reason) => {
            const item = document.createElement('li');
            item.textContent = reason;
            list.appendChild(item);
        });
        note.appendChild(list);
        body.appendChild(note);
        const where = document.createElement('p');
        where.textContent = 'The Model Card lists the settings of the run.';
        body.appendChild(where);
        body.appendChild(source);
        return region;
    }

    const intro = document.createElement('p');
    intro.textContent = 'Python code for this run, with pandas and scikit-learn. With the same file and package versions, the code reproduces the test scores above.';
    body.appendChild(intro);

    const actions = document.createElement('div');
    actions.className = 'run-code-actions';
    const downloadName = `run_code_${formatDateTimeForFilename()}.py`;
    const link = document.createElement('a');
    link.href = `${withApiRoot('/download/' + RUN_CODE_FILE)}?download_name=${encodeURIComponent(downloadName)}${resultQuery()}`;
    link.addEventListener('click', (event) => {
        if (!downloadFile(RUN_CODE_FILE, downloadName)) event.preventDefault();
    });
    link.className = 'export-button';
    link.textContent = 'Download Code (.py)';
    actions.appendChild(link);
    actions.appendChild(source);
    body.appendChild(actions);

    const pre = document.createElement('pre');
    pre.className = 'run-code-text';
    pre.tabIndex = 0;
    pre.setAttribute('aria-label', 'Python code of the run');
    const code = document.createElement('code');
    data.code.replace(/\n$/, '').split('\n').forEach((text) => {
        const line = document.createElement('span');
        line.className = text.startsWith('#') ? 'run-code-line run-code-comment' : 'run-code-line';
        line.textContent = text + '\n';
        code.appendChild(line);
    });
    pre.appendChild(code);
    body.appendChild(pre);

    const scope = document.createElement('dl');
    scope.className = 'run-code-scope';
    [['In the code', data.included], ['Not in the code', data.not_included]].forEach(([term, text]) => {
        const dt = document.createElement('dt');
        dt.textContent = term;
        const dd = document.createElement('dd');
        dd.textContent = text;
        scope.appendChild(dt);
        scope.appendChild(dd);
    });
    body.appendChild(scope);
    return region;
}

/* The button is on the title line of the region, so the code can be copied while the region is closed. */
function runCodeCopyButton(text) {
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'export-button run-code-copy';
    copy.textContent = COPY_CODE_LABEL;
    copy.addEventListener('click', () => runCodeCopy(text, copy));
    return copy;
}

/* eslint-disable-next-line no-unused-vars */
function showRunCode() {
    const panels = ['', 'Advanced', 'AutoML'].flatMap(
        (mode) => ['NumericResultDiv', 'ClusterResultDiv', 'ClassifierResultDiv'].map((name) => mode + name));
    const panel = panels.map((id) => document.getElementById(id))
        .find((el) => el && !el.classList.contains('hidden') && el.innerHTML.trim());
    document.querySelectorAll('.run-code-holder').forEach((old) => old.remove());
    if (!panel) return;
    // The closed region is on the page as soon as the results are, so the text of the results
    // does not change when the code arrives.
    const holder = document.createElement('div');
    holder.className = 'run-code-holder';
    const shell = document.createElement('details');
    shell.className = 'run-code-region';
    const title = document.createElement('summary');
    title.textContent = 'Code for this run';
    shell.appendChild(title);
    holder.appendChild(shell);
    // The button that leads to Inference stays the last item of the results.
    const forward = panel.querySelector('.results-forward');
    if (forward) panel.insertBefore(holder, forward);
    else panel.appendChild(holder);
    fetch(withApiRoot('/run-code'), { credentials: 'same-origin', headers: runHeader(runsOfPage.results) })
        .then((response) => (response.ok ? response.json() : null))
        .then((data) => {
            if (!document.body.contains(shell)) return;
            if (!data) { holder.remove(); return; }
            const region = runCodeRegion(data);
            region.open = shell.open;
            shell.replaceWith(region);
            if (data.available) holder.prepend(runCodeCopyButton(data.code));
        })
        .catch((error) => {
            holder.remove();
            console.error('Run code not loaded:', error);
        });
}


// === what_if.js ===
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
    if (size >= 1e7 || size < 1e-4) return minusSign(number.toExponential(3));
    return minusSign(Number(number.toPrecision(5)));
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
                resultHost.appendChild(whatIfElement('p', 'what-if-detail', `90% interval: ${whatIfNumber(entry.lower)} to ${whatIfNumber(entry.upper)}${units}`));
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
            cautions.push(`Outside the range of the model development file: ${data.outside.join(', ')}. The prediction is an extrapolation.`);
        }
        if ((data.unseen_categories || []).length) {
            cautions.push(`Category not in the training rows: ${data.unseen_categories.join(', ')}. The model reads the value as none of its categories.`);
        }
        (data.outside_target || []).forEach((t) => {
            cautions.push(`The prediction of ${t.name} is outside the range of the model development file (${whatIfNumber(t.min)} to ${whatIfNumber(t.max)}).`);
        });
        if (data.novel_row) cautions.push('The novelty detector marks this row as unlike the training rows.');
        if ((data.capped_columns || []).length) {
            cautions.push(`Outlier capping limited the value of: ${data.capped_columns.join(', ')}. The model uses the limit in place of the typed value.`);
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
                caption = `Predicted ${entry.name} across ${curve.column}, with the other columns unchanged.${entry.lower ? ' The band is the 90% interval.' : ''}`;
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
                showError('The prediction updates in a few seconds because the server limits the requests of one minute.');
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
                showError(`File row ${number} has a blank in: ${data.row.blank_columns.join(', ')}. These columns keep the start value.`);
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


// === system_check.js ===
/* Computer check. At launch, one line on the Upload page states the RAM, CPU
   cores, free disk and system, and marks the computer as pass, warn or fail.
   On the Modeling page, when the planned run looks slow or too large for this
   computer, one line under the run button of the shown mode states the
   estimated memory and number of fits and names a lighter setting. */
(function () {
    const STATUS_CLASS = { pass: 'check-pass', warn: 'run-note-warn check-warn', fail: 'run-note-warn check-fail' };

    function paint(el, data) {
        if (!el) return;
        el.classList.remove('hidden', 'check-pass', 'check-warn', 'check-fail', 'run-note-warn');
        if (!data || !data.line) {
            el.classList.add('hidden');
            el.textContent = '';
            return;
        }
        (STATUS_CLASS[data.status] || 'check-pass').split(' ').forEach((c) => el.classList.add(c));
        const warn = data.status === 'warn' || data.status === 'fail';
        el.textContent = warn && !/^warning/i.test(data.line) ? `Warning: ${data.line}` : data.line;
    }

    function loadComputerLine() {
        const el = document.getElementById('computerCheckLine');
        if (!el) return;
        fetch(withApiRoot('/system-check'))
            .then((r) => (r.ok ? r.json() : null))
            .then((data) => paint(el, data))
            .catch(() => paint(el, null));
    }

    function visibleValue(ids) {
        for (const id of ids) {
            const el = document.getElementById(id);
            if (el && el.offsetParent !== null && el.value) return el.value;
        }
        return '';
    }

    function currentMode() {
        return document.querySelector('input[name="modelingMode"]:checked')?.value || 'simple';
    }

    function planForMode(mode) {
        if (mode === 'automl') {
            return {
                mode,
                model: visibleValue(['automlNModels', 'automlClassModels', 'automlClModels']) || 'auto',
                intensity: document.getElementById('automlIntensity')?.value || 'medium',
            };
        }
        if (mode === 'advanced') {
            return {
                mode,
                model: visibleValue(['advancedNModels', 'advancedClassModels', 'advancedClModels']),
                search: document.getElementById('hyperparameterSearch')?.value || 'none',
                iterations: document.getElementById('searchNIter')?.value,
                search_folds: document.getElementById('searchCVFolds')?.value,
                cv_folds: document.getElementById('advancedCrossValidationType')?.value === 'none'
                    ? 0 : document.getElementById('advancedCrossValidationFolds')?.value,
            };
        }
        return {
            mode: 'simple',
            model: visibleValue(['simpleNModels', 'simpleClassModels', 'simpleClModels', 'headerNModels', 'headerClassModels', 'headerClModels']),
        };
    }

    let timer = null;
    let requestNo = 0;
    function refreshRunEstimate() {
        clearTimeout(timer);
        timer = setTimeout(() => {
            const mode = currentMode();
            const el = document.getElementById(`${mode}RunEstimate`);
            ['simpleRunEstimate', 'advancedRunEstimate', 'automlRunEstimate'].forEach((id) => {
                if (id !== `${mode}RunEstimate`) paint(document.getElementById(id), null);
            });
            if (!el) return;
            const plan = planForMode(mode);
            if (mode !== 'automl' && !plan.model) {
                paint(el, null);
                return;
            }
            const mine = ++requestNo;
            fetch(withApiRoot('/system-check/run'), {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(plan),
            })
                .then((r) => (r.ok ? r.json() : null))
                // A run that fits this computer adds no line; the estimate is drawn
                // only when the run looks slow or too large.
                .then((data) => { if (mine === requestNo) paint(el, data && data.status !== 'pass' ? data : null); })
                .catch(() => paint(el, null));
        }, 250);
    }

    const WATCH = new Set([
        'simpleNModels', 'simpleClassModels', 'simpleClModels', 'headerNModels', 'headerClassModels', 'headerClModels',
        'advancedNModels', 'advancedClassModels', 'advancedClModels',
        'automlNModels', 'automlClassModels', 'automlClModels', 'automlIntensity',
        'hyperparameterSearch', 'searchNIter', 'searchCVFolds',
        'advancedCrossValidationType', 'advancedCrossValidationFolds',
    ]);
    document.addEventListener('change', (e) => {
        const t = e.target;
        if (!t) return;
        if (WATCH.has(t.id) || t.name === 'modelingMode') refreshRunEstimate();
    });
    document.addEventListener('input', (e) => {
        if (e.target && WATCH.has(e.target.id)) refreshRunEstimate();
    });
    // The Modeling view becomes visible after preprocessing; the estimate is
    // drawn when it appears.
    const modelingView = document.getElementById('modelingModeCard');
    if (modelingView && 'IntersectionObserver' in window) {
        new IntersectionObserver((entries) => {
            if (entries.some((en) => en.isIntersecting)) refreshRunEstimate();
        }).observe(modelingView);
    }
    window.refreshRunEstimate = refreshRunEstimate;

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', loadComputerLine);
    } else {
        loadComputerLine();
    }
})();


// === app.js ===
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
